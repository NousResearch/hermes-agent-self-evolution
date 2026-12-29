"""Read-only monitor for the skill library and evolution run outputs.

Two inspections, neither of which ever edits a skill, dataset or run:

* ``skills`` inventories every ``SKILL.md`` under the same roots ``find_skill``
  searches, reports which file wins each lookup, flags exact and near
  duplicates (issue #29), checks golden-dataset readiness, and optionally
  compares against / writes a JSON snapshot (an explicit path outside every
  skill root).
* ``runs`` / ``show`` read the run directories ``evolve_skill`` writes
  (``<output>/<slug>/<timestamp>/metrics.json`` plus artifacts), verify the
  recorded hashes against the saved artifacts, and report whether the live
  skill still matches the baseline, already carries the evolved text, or has
  drifted. Run state comes from ``metrics.json``; no separate progress DB.

Symlinks are never followed out of a root: symlinked directories are not
descended, and a symlinked ``SKILL.md`` is read only when it resolves inside
its own root. Anything skipped is reported, never silently dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

from evolution.skills.skill_module import (
    EXCLUDED_SKILL_DIRS, parse_frontmatter, skill_search_dirs, split_frontmatter)

SNAPSHOT_SCHEMA = "skill-library-snapshot-v1"
MAX_SKILL_BYTES = 1_000_000
MAX_METRICS_BYTES = 5_000_000
RUN_ARTIFACTS = ("baseline_skill.md", "evolved_skill.md", "skill.diff")
# Mirrors evolve_skill's thresholds (asserted equal in tests).
MIN_TRAIN_EXAMPLES = 2
MIN_HOLDOUT_EXAMPLES = 1
_WORD = re.compile(r"[a-z0-9_]+")


def body_sha256(raw: str) -> str:
    """Hash of the stripped body — the value ``metrics.json`` records."""
    _, body = split_frontmatter(raw)
    return hashlib.sha256(body.strip().encode("utf-8")).hexdigest()


def slug(text: str) -> str:
    """Same slug ``evolve_skill`` uses for run and dataset directory names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "skill"


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _read_capped(path: Path, cap: int) -> str:
    with path.open("rb") as fh:
        data = fh.read(cap + 1)
    if len(data) > cap:
        raise ValueError(f"larger than {cap} bytes")
    return data.decode("utf-8")


# ── Skill library inventory ──────────────────────────────────────────────

def iter_skill_files(root: Path, *, visible_only=False) -> tuple[list[tuple[Path, bool]], list[dict]]:
    """List ``SKILL.md`` files under ``root`` without leaving it.

    Returns ``([(path, is_symlink)], skipped)`` sorted by path.
    """
    found: list[tuple[Path, bool]] = []
    skipped: list[dict] = []
    real_root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        for d in list(dirnames):
            if visible_only and (d.startswith(".") or d in EXCLUDED_SKILL_DIRS):
                dirnames.remove(d)
                continue
            if (here / d).is_symlink():
                dirnames.remove(d)
                skipped.append({"path": str(here / d), "reason": "symlinked_directory_not_followed"})
        if "SKILL.md" not in filenames:
            continue
        path = here / "SKILL.md"
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError):
                skipped.append({"path": str(path), "reason": "broken_symlink"})
                continue
            if not _within(target, real_root):
                skipped.append({"path": str(path), "reason": "symlink_escapes_root"})
                continue
            if not target.is_file():
                skipped.append({"path": str(path), "reason": "not_a_regular_file"})
                continue
            found.append((path, True))
        elif path.is_file():
            found.append((path, False))
        else:
            skipped.append({"path": str(path), "reason": "not_a_regular_file"})
    found.sort(key=lambda item: item[0])
    return found, skipped


def _dataset_status(datasets_root: Optional[Path], key: str) -> dict:
    """Readiness the way ``GoldenDatasetLoader`` would see ``<root>/<slug>``."""
    if datasets_root is None:
        return {"checked": False}
    ddir = datasets_root / slug(key)
    if ddir.is_symlink() or not ddir.is_dir():
        return {"checked": True, "ready": False, "reason": "no dataset directory"}
    from evolution.core.dataset_builder import GoldenDatasetLoader
    from evolution.skills.evolve_skill import EvolutionError, _holdout_units

    try:
        for split in ("train", "val", "holdout", "golden"):
            path = ddir / f"{split}.jsonl"
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_size > 50_000_000)):
                raise ValueError("unsafe dataset file")
        data = GoldenDatasetLoader.load(ddir)
        _holdout_units(data)
        if any(getattr(row, "skill", None) not in (None, "", key) for row in data.all_examples):
            raise ValueError("wrong skill")
    except (OSError, ValueError, TypeError, AttributeError, KeyError, EvolutionError):
        return {"checked": True, "ready": False, "reason": "invalid or unavailable dataset"}
    counts = {name: len(getattr(data, name)) for name in ("train", "val", "holdout")}
    ready = counts["train"] >= MIN_TRAIN_EXAMPLES and counts["holdout"] >= MIN_HOLDOUT_EXAMPLES
    reason = None if ready else "too few train or holdout examples after splitting"
    out = {"checked": True, "ready": ready, "counts": counts, "path": str(ddir)}
    if reason:
        out["reason"] = reason
    return out


def inventory(roots: Iterable[Path], datasets_root: Optional[Path] = None, *, visible_only=False) -> dict:
    """Inventory every skill under ``roots`` (searched in the given order)."""
    skills: list[dict] = []
    skipped: list[dict] = []
    root_list = [Path(r) for r in roots]
    for order, root in enumerate(root_list):
        # A symlinked root is searched (find_skill would too); walking never
        # leaves its resolved tree.
        if not root.is_dir():
            continue
        files, skip = iter_skill_files(root, visible_only=visible_only)
        skipped.extend(skip)
        for path, is_link in files:
            entry = {
                "root": str(root),
                "root_order": order,
                "rel_path": str(path.relative_to(root)),
                "path": str(path),
                "dir_name": path.parent.name,
                "symlink": is_link,
                "issues": [],
            }
            try:
                raw = _read_capped(path, MAX_SKILL_BYTES)
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                skipped.append({"path": str(path), "reason": f"unreadable: {exc}"})
                continue
            fm, body = split_frontmatter(raw)
            meta = parse_frontmatter(fm)
            if not fm:
                entry["issues"].append("missing_frontmatter")
            elif not meta:
                entry["issues"].append("invalid_frontmatter_yaml")
            name = str(meta.get("name") or "")
            if fm and meta and not name:
                entry["issues"].append("missing_name")
            if not body.strip():
                entry["issues"].append("empty_body")
            entry.update(
                name=name,
                description=" ".join(str(meta.get("description") or "").split()),
                size=len(raw),
                sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                body_sha256=hashlib.sha256(body.strip().encode("utf-8")).hexdigest(),
                dataset=_dataset_status(datasets_root, name or path.parent.name),
            )
            entry["_body"] = body
            skills.append(entry)
    return {"schema": SNAPSHOT_SCHEMA, "roots": [str(r) for r in root_list], "skills": skills, "skipped": skipped}


def resolution_report(skills: list[dict]) -> list[dict]:
    """Which file ``find_skill`` returns for each lookup key, and who it shadows.

    find_skill tries every root (in order, sorted paths) for a directory-name
    match first, then for a frontmatter-name match. So a frontmatter name can be
    hijacked by an unrelated skill whose *directory* has that name.
    Files in ``EXCLUDED_SKILL_DIRS`` stay in the inventory but answer no lookup.
    """
    # Compare paths like find_skill does: as strings, "a-b/x" sorts before "a/x".
    ordered = sorted(skills, key=lambda s: (s["root_order"], Path(s["path"])))
    by_dir: dict[str, list[dict]] = defaultdict(list)
    by_name: dict[str, list[dict]] = defaultdict(list)
    for s in ordered:
        if not EXCLUDED_SKILL_DIRS.isdisjoint(Path(s["rel_path"]).parts):
            continue
        by_dir[s["dir_name"]].append(s)
        if s["name"]:
            by_name[s["name"]].append(s)
    out = []
    for key in sorted(set(by_dir) | set(by_name)):
        winner = by_dir[key][0] if key in by_dir else by_name[key][0]
        claimants = {s["path"] for s in by_dir.get(key, []) + by_name.get(key, [])}
        if len(claimants) > 1:
            out.append({
                "key": key,
                "resolves_to": winner["path"],
                "shadowed": sorted(claimants - {winner["path"]}),
                "via": "directory" if key in by_dir else "frontmatter_name",
            })
    return out


def _shingles(text: str, k: int = 5) -> set[int]:
    words = _WORD.findall(text.lower())
    if len(words) < k:
        return {hash(" ".join(words))} if words else set()
    return {hash(" ".join(words[i:i + k])) for i in range(len(words) - k + 1)}


def duplicate_report(skills: list[dict], threshold: float = 0.6, max_df: int = 25) -> dict:
    """Exact and near duplicates across the library (report only, issue #29).

    Near duplicates use 5-word shingle Jaccard on bodies. Candidate pairs come
    from an inverted index restricted to shingles shared by at most ``max_df``
    skills, so boilerplate common to many skills cannot make this quadratic.
    """
    exact: dict[str, list[str]] = defaultdict(list)
    names: dict[str, list[str]] = defaultdict(list)
    for s in skills:
        exact[s["body_sha256"]].append(s["path"])
        if s["name"]:
            names[s["name"].casefold()].append(s["path"])
    # Shingle each distinct body once; exact copies are already reported above
    # and are represented by their first path, which keeps memory bounded by
    # the number of *unique* skills rather than the number of files.
    reps: list[dict] = []
    seen_bodies: set[str] = set()
    for s in skills:
        if s["body_sha256"] not in seen_bodies:
            seen_bodies.add(s["body_sha256"])
            reps.append(s)
    sets = [_shingles(s.get("_body", "")) for s in reps]
    index: dict[int, list[int]] = defaultdict(list)
    for i, sh in enumerate(sets):
        for h in sh:
            index[h].append(i)
    pairs: set[tuple[int, int]] = set()
    for members in index.values():
        if 1 < len(members) <= max_df:
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    pairs.add((members[a], members[b]))
    del index
    near = []
    for i, j in sorted(pairs):
        inter = len(sets[i] & sets[j])
        union = len(sets[i]) + len(sets[j]) - inter
        score = inter / union if union else 0.0
        if score >= threshold:
            near.append({"a": reps[i]["path"], "b": reps[j]["path"], "jaccard": round(score, 3)})
    near.sort(key=lambda r: (-r["jaccard"], r["a"], r["b"]))
    return {
        "exact_body": [sorted(p) for p in exact.values() if len(p) > 1],
        "same_name": [{"name": n, "paths": sorted(p)} for n, p in sorted(names.items()) if len(p) > 1],
        "near_body": near,
        "candidate_pairs": len(pairs),
    }


def _snapshot_view(inv: dict) -> dict:
    return {
        "schema": SNAPSHOT_SCHEMA,
        "roots": inv["roots"],
        "skills": [{k: v for k, v in s.items() if not k.startswith("_")} for s in inv["skills"]],
    }


def compare_snapshot(current: dict, previous: dict) -> dict:
    """Diff keyed by (root, rel_path), so duplicate names never collapse."""
    if previous.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError(f"unsupported snapshot schema: {previous.get('schema')!r}")

    def keyed(snap):
        return {(s["root"], s["rel_path"]): s for s in snap.get("skills", [])}

    cur, prev = keyed(current), keyed(previous)
    added = sorted(set(cur) - set(prev))
    removed = sorted(set(prev) - set(cur))
    changed = sorted(k for k in set(cur) & set(prev) if cur[k]["sha256"] != prev[k]["sha256"])
    removed_hashes = {prev[k]["body_sha256"]: k for k in removed}
    moved = [
        {"from": "/".join(removed_hashes[cur[k]["body_sha256"]]), "to": "/".join(k)}
        for k in added if cur[k]["body_sha256"] in removed_hashes
    ]
    readiness_lost = sorted(
        "/".join(k) for k in set(cur) & set(prev)
        if prev[k].get("dataset", {}).get("ready") is True
        and cur[k].get("dataset", {}).get("ready") is False
    )
    return {
        "added": ["/".join(k) for k in added],
        "removed": ["/".join(k) for k in removed],
        "changed": ["/".join(k) for k in changed],
        "moved": moved,
        "dataset_readiness_lost": readiness_lost,
    }


def write_snapshot(path: Path, snapshot: dict, roots: Iterable[Path]) -> None:
    """Atomically write ``snapshot``; refuses any path inside a skill root."""
    target = path.expanduser().resolve()
    for root in roots:
        root = Path(root)
        if root.exists() and _within(target, root.resolve()):
            raise ValueError(f"refusing to write a snapshot inside skill root {root}")
    if path.is_symlink():
        raise ValueError("refusing to write through a symlinked snapshot path")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".snapshot-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(snapshot, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ── Evolution run inspection ─────────────────────────────────────────────

def _artifact_body_sha(path: Path) -> Optional[str]:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        return body_sha256(_read_capped(path, MAX_SKILL_BYTES))
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def inspect_run(run_dir: Path, check_live: bool = False) -> dict:
    """Summarize one ``evolve_skill`` run directory without modifying it."""
    run_dir = Path(run_dir)
    info: dict = {"run_dir": str(run_dir), "skill_slug": run_dir.parent.name, "timestamp": run_dir.name,
                  "findings": []}
    present = {a: (run_dir / a).is_file() and not (run_dir / a).is_symlink() for a in RUN_ARTIFACTS}
    info["artifacts"] = present
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_symlink() or not metrics_path.is_file():
        info["status"] = "incomplete"
        info["findings"].append("no metrics.json (run crashed, was interrupted, or is still running)")
        return info
    try:
        metrics = json.loads(_read_capped(metrics_path, MAX_METRICS_BYTES))
        if not isinstance(metrics, dict):
            raise ValueError("not an object")
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        info["status"] = "invalid_metrics"
        info["findings"].append(f"metrics.json unreadable: {exc}")
        return info
    for key in ("status", "skill_name", "skill_path", "optimizer", "fitness", "baseline_score",
                "evolved_score", "improvement", "p_value", "holdout_units", "holdout_examples",
                "constraints_passed", "baseline_size", "evolved_size", "elapsed_seconds",
                "optimization_seconds"):
        if key in metrics:
            info[key] = metrics[key]
    info.setdefault("status", "unknown")
    failed = [c.get("name") for c in metrics.get("constraints") or [] if isinstance(c, dict) and not c.get("passed")]
    if failed:
        info["failed_constraints"] = failed
    # Budget/optimization-failure runs keep the baseline in evolved_skill.md and the hashed
    # candidate in evolved_candidate.md; an early budget stop writes only the baseline.
    placeholder = metrics.get("candidate_preserved") is True or metrics.get("failure_stage") == "optimization"
    early = metrics.get("candidate_preserved") is False and "evolved_sha256" not in metrics
    hashes = {"baseline_skill.md": "baseline_sha256"}
    if not early:
        hashes["evolved_skill.md"] = "baseline_sha256" if placeholder else "evolved_sha256"
        if placeholder:
            candidate = run_dir / "evolved_candidate.md"
            present[candidate.name] = candidate.is_file() and not candidate.is_symlink()
            hashes[candidate.name] = "evolved_sha256"
        if not present["skill.diff"]:
            info["findings"].append("missing artifact skill.diff")
    elif (run_dir / "evolved_skill.md").exists():
        info["findings"].append("unexpected evolved_skill.md in a baseline-only budget stop")
    for name, key in hashes.items():
        if not present[name]:
            info["findings"].append(f"missing artifact {name}")
            continue
        digest = _artifact_body_sha(run_dir / name)
        if digest is None:
            info["findings"].append(f"unreadable artifact {name}")
        elif metrics.get(key) and digest != metrics[key]:
            info["findings"].append(f"{name} does not match recorded {key}")
    if check_live and metrics.get("skill_path"):
        # Only judge runs allow --apply. Older metrics omitted fitness.
        approved = info["status"] == "improved" and metrics.get("fitness", "judge") == "judge"
        info["live"] = _live_state(Path(str(metrics["skill_path"])), metrics, approved)
    return info


def _live_state(path: Path, metrics: dict, approved: bool = True) -> str:
    if path.name != "SKILL.md" or not path.is_file():
        return "missing"
    try:
        live = body_sha256(_read_capped(path, MAX_SKILL_BYTES))
    except (OSError, ValueError, UnicodeDecodeError):
        return "unreadable"
    if not metrics.get("baseline_sha256"):
        return "unrecorded"  # early budget stop records no hashes
    if live == metrics.get("evolved_sha256") and live != metrics.get("baseline_sha256"):
        return "evolved_applied" if approved else "unapproved_candidate_applied"
    if live == metrics.get("baseline_sha256"):
        return "baseline"
    return "drifted"


def list_runs(output_dir: Path, skill: Optional[str] = None, status: Optional[str] = None,
              check_live: bool = False) -> list[dict]:
    output_dir = Path(output_dir)
    runs: list[dict] = []
    if not output_dir.is_dir():
        return runs
    for skill_dir in sorted(output_dir.iterdir()):
        if skill_dir.is_symlink() or not skill_dir.is_dir():
            continue
        if skill and skill_dir.name != slug(skill):
            continue
        for run_dir in sorted(skill_dir.iterdir()):
            if run_dir.is_symlink() or not run_dir.is_dir():
                continue
            info = inspect_run(run_dir, check_live=check_live)
            if status and info.get("status") != status:
                continue
            runs.append(info)
    return runs


# ── CLI ──────────────────────────────────────────────────────────────────

def _fmt(v, spec=".3f"):
    return format(v, spec) if isinstance(v, (int, float)) and not isinstance(v, bool) else "-"


def _cmd_skills(args) -> int:
    t0 = time.perf_counter()
    roots = [Path(r).expanduser() for r in args.root] if args.root else skill_search_dirs(
        Path(args.hermes_repo).expanduser() if args.hermes_repo else None)
    datasets = Path(args.datasets_root).expanduser() if args.datasets_root else None
    inv = inventory(roots, datasets)
    t_inv = time.perf_counter()
    shadows = resolution_report(inv["skills"])
    dups = duplicate_report(inv["skills"], threshold=args.near_threshold)
    t_dup = time.perf_counter()
    snap = _snapshot_view(inv)
    diff = None
    if args.snapshot:
        prev = json.loads(Path(args.snapshot).expanduser().read_text(encoding="utf-8"))
        diff = compare_snapshot(snap, prev)
    if args.write_snapshot:
        write_snapshot(Path(args.write_snapshot), snap, roots)
    issues = [s for s in inv["skills"] if s["issues"]]
    report = {
        "skill_count": len(inv["skills"]),
        "roots": inv["roots"],
        "skipped": inv["skipped"],
        "issues": [{"path": s["path"], "issues": s["issues"]} for s in issues],
        "shadowed_lookups": shadows,
        "duplicates": dups,
        "snapshot_diff": diff,
        "timings_seconds": {"inventory": round(t_inv - t0, 4), "dedup": round(t_dup - t_inv, 4)},
    }
    if datasets is not None:
        report["dataset_ready"] = sorted(s["path"] for s in inv["skills"] if s["dataset"].get("ready"))
    findings = bool(issues or shadows or dups["exact_body"] or dups["same_name"] or dups["near_body"]
                    or inv["skipped"] or (diff and any(diff.values())))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Skills: {report['skill_count']} across {len(roots)} root(s) "
              f"(inventory {report['timings_seconds']['inventory']}s, dedup {report['timings_seconds']['dedup']}s)")
        for s in inv["skipped"]:
            print(f"  skipped {s['path']}: {s['reason']}")
        for s in report["issues"]:
            print(f"  issue {s['path']}: {', '.join(s['issues'])}")
        for r in shadows:
            print(f"  lookup '{r['key']}' -> {r['resolves_to']} (shadows {len(r['shadowed'])}: {', '.join(r['shadowed'])})")
        for group in dups["exact_body"]:
            print(f"  identical body: {', '.join(group)}")
        for g in dups["same_name"]:
            print(f"  same name '{g['name']}': {', '.join(g['paths'])}")
        for n in dups["near_body"]:
            print(f"  near duplicate ({n['jaccard']}): {n['a']} ~ {n['b']}")
        if datasets is not None:
            print(f"  dataset-ready skills: {len(report['dataset_ready'])}")
        if diff:
            for k, v in diff.items():
                if v:
                    print(f"  snapshot {k}: {len(v)}")
            if not any(diff.values()):
                print("  snapshot: unchanged")
        if args.write_snapshot:
            print(f"  snapshot written to {args.write_snapshot}")
        print("No changes made." if not findings else "Findings above are report-only; no changes made.")
    return 1 if (findings and args.fail_on_findings) else 0


def _cmd_runs(args) -> int:
    runs = list_runs(Path(args.output_dir).expanduser(), args.skill, args.status, check_live=args.live)
    if args.json:
        print(json.dumps(runs, indent=2))
    else:
        if not runs:
            print(f"No runs under {args.output_dir}")
        for r in runs:
            line = (f"{r['skill_slug']}/{r['timestamp']}  {r['status']:<18} "
                    f"base={_fmt(r.get('baseline_score'))} evolved={_fmt(r.get('evolved_score'))} "
                    f"Δ={_fmt(r.get('improvement'), '+.3f')} p={_fmt(r.get('p_value'))}")
            if "live" in r:
                line += f" live={r['live']}"
            print(line)
            for f in r["findings"]:
                print(f"    ! {f}")
    flagged = any(r["findings"] for r in runs)
    return 1 if (flagged and args.fail_on_findings) else 0


def _cmd_show(args) -> int:
    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        print(f"Not a run directory: {run_dir}", file=sys.stderr)
        return 2
    info = inspect_run(run_dir, check_live=args.live)
    print(json.dumps(info, indent=2))
    diff = run_dir / "skill.diff"
    if args.diff and diff.is_file() and not diff.is_symlink():
        lines = _read_capped(diff, MAX_SKILL_BYTES * 2).splitlines()
        print("\n".join(lines[: args.max_lines]))
        if len(lines) > args.max_lines:
            print(f"... ({len(lines) - args.max_lines} more lines)")
    return 0


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in usage file")
    return result


def _cmd_pick(args) -> int:
    """Recommend reviews, never changes. No session DB fallback or implicit profile."""
    usage_path = args.root / '.usage.json'
    if args.count < 1 or not args.output_dir.is_dir():
        raise ValueError('positive count and existing run directory required')
    if usage_path.is_symlink() or not usage_path.is_file():
        raise ValueError('expected a regular .usage.json under the selected root')
    usage = json.loads(_read_capped(usage_path, MAX_METRICS_BYTES).removeprefix('\ufeff'),
                       object_pairs_hook=_unique_object)
    if not isinstance(usage, dict):
        raise ValueError('invalid usage map')
    for rec in usage.values():
        if (not isinstance(rec, dict) or type(rec.get('use_count', 0)) is not int
                or rec.get('use_count', 0) < 0
                or any(type(rec.get(k, False)) is not bool for k in ('locked', 'pinned'))):
            raise ValueError('invalid usage record')
    inv = inventory([args.root], visible_only=True)
    skills = inv['skills']
    disputed = {row['key'] for row in resolution_report(skills)}
    latest = {}
    # The directory is created before metrics exist. Include ongoing/crashed
    # runs without reading artifact bodies or paths from untrusted metrics.
    for folder in args.output_dir.iterdir():
        key = folder.name
        if folder.is_symlink():
            disputed.add(key)
            continue
        if not folder.is_dir() or key not in usage:
            continue
        for run in folder.iterdir():
            if run.is_symlink():
                disputed.add(key)
                continue
            if not run.is_dir():
                continue
            try:
                stamp = datetime.strptime(run.name, '%Y%m%d_%H%M%S_%f')
            except ValueError:
                disputed.add(key)
                continue
            if key not in latest or stamp > latest[key]:
                latest[key] = stamp
    now = datetime.now()
    picks: list[dict] = []
    for skill in skills:
        name = skill['name']
        rec = usage.get(name, {})
        if (skill['issues'] or skill['symlink'] or name in disputed or name != slug(name) or name.startswith('.')
                or rec.get('state') != 'active' or not rec.get('use_count')
                or rec.get('locked') or rec.get('pinned')):
            continue
        last = latest.get(name)
        if last and now - last < timedelta(days=1):
            continue
        picks.append(dict(name=name, uses=rec['use_count'], last_run=last.isoformat() if last else None))
    picks.sort(key=lambda x: (x['last_run'] is not None, -x['uses'], x['last_run'] or '', x['name']))
    print(json.dumps(dict(picks=picks[:args.count], eligible=len(picks), skipped_paths=len(inv['skipped']))))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m evolution.monitor.library",
                                description="Read-only skill library and evolution run monitor.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pick = sub.add_parser('pick', help='Rank skills for manual review from local usage')
    pick.add_argument('--root', type=Path, required=True)
    pick.add_argument('--output-dir', type=Path, required=True)
    pick.add_argument('-n', '--count', type=int, default=1)
    pick.set_defaults(func=_cmd_pick)
    s = sub.add_parser("skills", help="Inventory, dedup and snapshot-diff the skill library")
    s.add_argument("--root", action="append", help="Skill root (repeatable, searched in order); "
                   "default: the roots find_skill searches")
    s.add_argument("--hermes-repo", help="hermes-agent checkout providing skills/ and optional-skills/")
    s.add_argument("--datasets-root", help="Directory of <skill-slug>/ golden datasets, e.g. datasets/skills")
    s.add_argument("--near-threshold", type=float, default=0.6)
    s.add_argument("--snapshot", help="Compare against this snapshot JSON")
    s.add_argument("--write-snapshot", help="Write the current snapshot here (never inside a skill root)")
    s.add_argument("--json", action="store_true")
    s.add_argument("--fail-on-findings", action="store_true", help="Exit 1 when anything is flagged")
    s.set_defaults(func=_cmd_skills)
    r = sub.add_parser("runs", help="List evolve_skill run directories")
    r.add_argument("--output-dir", default="output")
    r.add_argument("--skill")
    r.add_argument("--status")
    r.add_argument("--live", action="store_true", help="Trust and read skill paths from local run metadata")
    r.add_argument("--json", action="store_true")
    r.add_argument("--fail-on-findings", action="store_true")
    r.set_defaults(func=_cmd_runs)
    sh = sub.add_parser("show", help="Show one run directory")
    sh.add_argument("run_dir")
    sh.add_argument("--diff", action="store_true", help="Also print skill.diff")
    sh.add_argument("--max-lines", type=int, default=200)
    sh.add_argument("--live", action="store_true")
    sh.set_defaults(func=_cmd_show)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
