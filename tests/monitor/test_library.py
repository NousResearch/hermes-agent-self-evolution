"""Tests for the read-only skill library / run monitor."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from evolution.monitor import library as lib
from evolution.skills import evolve_skill
from evolution.skills.skill_module import find_skill


def _skill(root: Path, rel: str, name: str, body: str, desc: str = "d") -> Path:
    p = root / rel / "SKILL.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\nname: {name}\ndescription: {desc}\n---\n\n{body}\n", encoding="utf-8")
    return p


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        h.update(str(p).encode())
        if p.is_file() and not p.is_symlink():
            h.update(p.read_bytes())
    return h.hexdigest()


BODY_A = " ".join(f"step{i} run the command carefully and check output" for i in range(30))


def test_constants_and_slug_match_evolve_skill():
    assert lib.MIN_TRAIN_EXAMPLES == evolve_skill.MIN_TRAIN_EXAMPLES
    assert lib.MIN_HOLDOUT_EXAMPLES == evolve_skill.MIN_HOLDOUT_EXAMPLES
    for s in ["github", "a b/c", "", "x.y_z-1"]:
        assert lib.slug(s) == evolve_skill._slug(s)


def test_inventory_multiline_yaml_and_bad_frontmatter(tmp_path):
    root = tmp_path / "skills"
    p = root / "cat" / "multi" / "SKILL.md"
    p.parent.mkdir(parents=True)
    p.write_text("---\nname: multi\ndescription: >\n  folded\n  text\n---\nbody\n", encoding="utf-8")
    (root / "bad").mkdir()
    (root / "bad" / "SKILL.md").write_text("---\nname: [unclosed\n---\nbody\n", encoding="utf-8")
    (root / "nofm").mkdir()
    (root / "nofm" / "SKILL.md").write_text("just body\n", encoding="utf-8")
    inv = lib.inventory([root])
    by_dir = {s["dir_name"]: s for s in inv["skills"]}
    assert by_dir["multi"]["description"] == "folded text" and by_dir["multi"]["issues"] == []
    assert by_dir["bad"]["issues"] == ["invalid_frontmatter_yaml"]
    assert by_dir["nofm"]["issues"] == ["missing_frontmatter"]


def test_resolution_matches_find_skill(tmp_path):
    r1, r2 = tmp_path / "bundled", tmp_path / "home"
    _skill(r1, "a/github", "github", "one")
    _skill(r2, "b/github", "github", "two")          # shadowed by r1 (directory match)
    _skill(r1, "c/helper", "deploy", "three")        # name 'deploy'...
    _skill(r2, "d/deploy", "other", "four")          # ...hijacked by dir 'deploy' in a later root
    inv = lib.inventory([r1, r2])
    report = {r["key"]: r for r in lib.resolution_report(inv["skills"])}
    for key in ("github", "deploy"):
        assert report[key]["resolves_to"] == str(find_skill(key, search_dirs=[r1, r2]))
    assert report["deploy"]["shadowed"] == [str(r1 / "c/helper/SKILL.md")]
    assert "other" not in report and "helper" not in report


def test_resolution_order_matches_find_skill_for_prefixed_folders(tmp_path):
    # As plain strings, "research-tools/" sorts before "research/".
    first = _skill(tmp_path, "research/summarize", "summarize", "one")
    other = _skill(tmp_path, "research-tools/summarize", "summarize", "two")
    assert find_skill("summarize", search_dirs=[tmp_path]) == first
    [row] = lib.resolution_report(lib.inventory([tmp_path])["skills"])
    assert row["resolves_to"] == str(first) and row["shadowed"] == [str(other)]


def test_duplicates_exact_name_and_near(tmp_path):
    root = tmp_path / "s"
    _skill(root, "x/one", "one", BODY_A)
    _skill(root, "y/one-copy", "One", BODY_A)  # exact body + same name (case-insensitive)
    _skill(root, "z/near", "near", BODY_A + " plus one extra trailing sentence here")
    _skill(root, "w/unrelated", "unrelated", "completely different words about cooking pasta tonight")
    d = lib.duplicate_report(lib.inventory([root])["skills"])
    assert len(d["exact_body"]) == 1 and len(d["exact_body"][0]) == 2
    assert d["same_name"][0]["name"] == "one"
    near_paths = {(n["a"], n["b"]) for n in d["near_body"]}
    assert all("unrelated" not in a + b for a, b in near_paths)
    assert any("near" in a + b for a, b in near_paths)


def test_resolution_ignores_archived_copies_like_find_skill(tmp_path):
    root = tmp_path / "skills"
    _skill(root, ".archive/demo", "demo", "old")
    _skill(root, "a/demo", "demo", "one")
    _skill(root, "b/demo", "demo", "two")
    _skill(root, ".archive/solo", "solo", "old")
    _skill(root, "a/solo", "solo", "new")
    skills = lib.inventory([root])["skills"]
    assert len(skills) == 5  # archived files are still inventoried
    report = {r["key"]: r for r in lib.resolution_report(skills)}
    assert set(report) == {"demo"}
    assert report["demo"]["resolves_to"] == str(find_skill("demo", search_dirs=[root]))
    assert report["demo"]["shadowed"] == [str(root / "b/demo/SKILL.md")]


def test_boilerplate_shingles_do_not_make_pairs_quadratic(tmp_path):
    root = tmp_path / "s"
    for i in range(40):
        _skill(root, f"c/s{i}", f"s{i}", f"shared license header text appears everywhere. unique{i} " * 1 + f"tok{i} " * 10)
    d = lib.duplicate_report(lib.inventory([root])["skills"], max_df=25)
    assert d["candidate_pairs"] == 0


def test_symlinks_never_escape_root(tmp_path):
    root = tmp_path / "skills"
    outside = tmp_path / "outside"
    secret = _skill(outside, "secret", "secret", "private body")
    _skill(root, "ok/real", "real", "body")
    (root / "linkdir").symlink_to(outside, target_is_directory=True)
    (root / "esc").mkdir()
    (root / "esc" / "SKILL.md").symlink_to(secret)
    (root / "inside").mkdir()
    (root / "inside" / "SKILL.md").symlink_to(root / "ok/real/SKILL.md")
    (root / "broken").mkdir()
    (root / "broken" / "SKILL.md").symlink_to(tmp_path / "nope")
    (root / "loop").symlink_to(root, target_is_directory=True)
    inv = lib.inventory([root])
    paths = {s["rel_path"] for s in inv["skills"]}
    assert paths == {"ok/real/SKILL.md", "inside/SKILL.md"}
    reasons = {Path(s["path"]).relative_to(root).as_posix(): s["reason"] for s in inv["skipped"]}
    assert reasons["linkdir"] == "symlinked_directory_not_followed"
    assert reasons["loop"] == "symlinked_directory_not_followed"
    assert reasons["esc/SKILL.md"] == "symlink_escapes_root"
    assert reasons["broken/SKILL.md"] == "broken_symlink"
    assert all("private body" not in json.dumps(s) for s in inv["skills"])


def test_dataset_readiness_follows_loader_rules(tmp_path):
    root, ds = tmp_path / "s", tmp_path / "datasets"
    _skill(root, "a/ready", "ready", "b")
    _skill(root, "a/norubric", "norubric", "b")
    _skill(root, "a/small", "small", "b")
    _skill(root, "a/golden", "golden", "b")
    def lines(split, n):
        return "".join(json.dumps({"task_input": f"task {split} {i}", "expected_behavior": "ok"}) + "\n" for i in range(n))
    for name, splits in {"ready": {"train": 2, "val": 0, "holdout": 1},
                         "norubric": {"train": 3, "val": 1, "holdout": 1},
                         "small": {"train": 1, "val": 0, "holdout": 1}}.items():
        (ds / name).mkdir(parents=True)
        for s, n in splits.items():
            (ds / name / f"{s}.jsonl").write_text(lines(s, n))
    (ds / "golden").mkdir()
    (ds / "golden" / "golden.jsonl").write_text(lines("golden", 5))
    st = {s["name"]: s["dataset"] for s in lib.inventory([root], ds)["skills"]}
    assert st["ready"]["ready"] and st["norubric"]["ready"] and st["golden"]["ready"]
    assert not st["small"]["ready"]
    (ds / "ready" / "train.jsonl").write_text("{}\n{}\n")
    assert not lib._dataset_status(ds, "ready")["ready"]


def test_snapshot_roundtrip_keys_by_path_not_name(tmp_path):
    root = tmp_path / "s"
    _skill(root, "a/x", "dup", "one")
    _skill(root, "b/x", "dup", "two")
    snap1 = lib._snapshot_view(lib.inventory([root]))
    assert len(snap1["skills"]) == 2  # duplicate names do not collapse
    (root / "b/x/SKILL.md").write_text("---\nname: dup\n---\nchanged\n")
    (root / "a/x").rename(root / "a/moved")
    diff = lib.compare_snapshot(lib._snapshot_view(lib.inventory([root])), snap1)
    assert diff["changed"] == [f"{root}/b/x/SKILL.md"]
    assert diff["moved"] == [{"from": f"{root}/a/x/SKILL.md", "to": f"{root}/a/moved/SKILL.md"}]
    with pytest.raises(ValueError):
        lib.compare_snapshot(snap1, {"schema": "other"})


def test_snapshot_readiness_loss_requires_a_new_dataset_check(tmp_path, capsys):
    root, datasets = tmp_path / "skills", tmp_path / "datasets"
    skill = _skill(root, "demo", "demo", "instructions")
    data = datasets / "demo"
    data.mkdir(parents=True)
    for split, count in (("train", 2), ("holdout", 1)):
        (data / f"{split}.jsonl").write_text("".join(
            json.dumps({"task_input": f"{split} {i}", "expected_behavior": "ok"}) + "\n"
            for i in range(count)
        ), encoding="utf-8")
    snapshot = tmp_path / "before.json"
    args = ["skills", "--root", str(root), "--json", "--fail-on-findings"]
    check = ["--datasets-root", str(datasets)]
    assert lib.main(args + check + ["--write-snapshot", str(snapshot)]) == 0
    assert json.loads(capsys.readouterr().out)["dataset_ready"] == [str(skill)]

    compare = args + ["--snapshot", str(snapshot)]
    assert lib.main(compare) == 0
    assert json.loads(capsys.readouterr().out)["snapshot_diff"]["dataset_readiness_lost"] == []

    (data / "holdout.jsonl").unlink()
    assert lib.main(compare + check) == 1
    assert json.loads(capsys.readouterr().out)["snapshot_diff"]["dataset_readiness_lost"] == [str(skill)]


def test_write_snapshot_refuses_skill_root_and_symlink(tmp_path):
    root = tmp_path / "s"
    _skill(root, "a", "a", "b")
    with pytest.raises(ValueError):
        lib.write_snapshot(root / "snap.json", {}, [root])
    link = tmp_path / "link.json"
    link.symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(ValueError):
        lib.write_snapshot(link, {}, [root])
    assert not (tmp_path / "elsewhere.json").exists()


def test_skills_cli_is_read_only(tmp_path, capsys):
    root = tmp_path / "s"
    _skill(root, "a/one", "one", BODY_A)
    _skill(root, "b/two", "two", BODY_A)
    before = _tree_digest(root)
    snap = tmp_path / "out" / "snap.json"
    assert lib.main(["skills", "--root", str(root), "--write-snapshot", str(snap)]) == 0
    assert lib.main(["skills", "--root", str(root), "--snapshot", str(snap), "--fail-on-findings"]) == 1
    assert lib.main(["skills", "--root", str(root), "--write-snapshot", str(root / "x.json")]) == 2
    out = capsys.readouterr().out
    assert "identical body" in out and "no changes made" in out
    assert _tree_digest(root) == before
    assert json.loads(snap.read_text())["schema"] == lib.SNAPSHOT_SCHEMA


# ── runs ────────────────────────────────────────────────────────────────

def _run(out: Path, skill_md: Path, status: str, evolved_body: str = "evolved body", ts="20260101_000000_000001",
         write_metrics=True) -> Path:
    raw = skill_md.read_text()
    fm, body = lib.split_frontmatter(raw)
    evolved_full = f"---\n{fm}\n---\n\n{evolved_body}\n"
    d = out / "one" / ts
    d.mkdir(parents=True)
    (d / "baseline_skill.md").write_text(raw)
    (d / "evolved_skill.md").write_text(evolved_full)
    (d / "skill.diff").write_text("--- a\n+++ b\n")
    if write_metrics:
        (d / "metrics.json").write_text(json.dumps({
            "skill_name": "one", "skill_path": str(skill_md), "status": status,
            "baseline_sha256": hashlib.sha256(body.strip().encode()).hexdigest(),
            "evolved_sha256": hashlib.sha256(evolved_body.encode()).hexdigest(),
            "baseline_score": 0.5, "evolved_score": 0.7, "improvement": 0.2, "p_value": 0.03,
            "constraints": [{"name": "size_limit", "passed": True, "message": "ok"}],
        }))
    return d


def test_runs_live_state_and_integrity(tmp_path, capsys):
    skill = _skill(tmp_path / "skills", "c/one", "one", "baseline body")
    out = tmp_path / "output"
    d1 = _run(out, skill, "improved")
    assert lib.inspect_run(d1, check_live=True)["live"] == "baseline"
    assert lib.inspect_run(d1)["findings"] == []
    skill.write_text((d1 / "evolved_skill.md").read_text())
    assert lib.inspect_run(d1, check_live=True)["live"] == "evolved_applied"
    skill.write_text("---\nname: one\n---\nhand edited\n")
    assert lib.inspect_run(d1, check_live=True)["live"] == "drifted"
    (d1 / "evolved_skill.md").write_text("tampered")
    assert any("evolved_sha256" in f for f in lib.inspect_run(d1)["findings"])
    _run(out, skill, "x", ts="20260102_000000_000001", write_metrics=False)
    bad = _run(out, skill, "x", ts="20260103_000000_000001", write_metrics=False)
    (bad / "metrics.json").write_text("{not json")
    statuses = [r["status"] for r in lib.list_runs(out)]
    assert statuses == ["improved", "incomplete", "invalid_metrics"]
    assert [r["status"] for r in lib.list_runs(out, status="incomplete")] == ["incomplete"]
    assert lib.list_runs(out, skill="other") == []
    assert lib.main(["runs", "--output-dir", str(out), "--fail-on-findings"]) == 1
    assert lib.main(["show", str(d1), "--diff"]) == 0
    assert "+++ b" in capsys.readouterr().out
    assert lib.main(["show", str(tmp_path / "missing")]) == 2


def test_runs_do_not_follow_symlinked_run_dirs(tmp_path):
    skill = _skill(tmp_path / "skills", "c/one", "one", "b")
    real = _run(tmp_path / "elsewhere", skill, "improved")
    out = tmp_path / "output"
    (out / "one").mkdir(parents=True)
    (out / "one" / "linked").symlink_to(real, target_is_directory=True)
    (out / "linkedskill").symlink_to(real.parent, target_is_directory=True)
    assert lib.list_runs(out) == []


def test_live_state_ignores_non_skill_paths(tmp_path):
    skill = _skill(tmp_path / "skills", "c/one", "one", "b")
    d = _run(tmp_path / "out", skill, "improved")
    m = json.loads((d / "metrics.json").read_text())
    m["skill_path"] = str(tmp_path / "secret.txt")
    (tmp_path / "secret.txt").write_text("x")
    (d / "metrics.json").write_text(json.dumps(m))
    assert lib.inspect_run(d, check_live=True)["live"] == "missing"
    assert lib.inspect_run(d, check_live=False).get("live") is None


@pytest.mark.skipif(not (Path(__file__).resolve().parents[3] / "hermes" / "skills").is_dir(),
                    reason="bundled hermes checkout not present")
def test_real_bundled_library_matches_find_skill():
    hermes = Path(__file__).resolve().parents[3] / "hermes"
    roots = [hermes / "skills", hermes / "optional-skills"]
    inv = lib.inventory(roots)
    assert len(inv["skills"]) > 100
    for s in inv["skills"][:: max(1, len(inv["skills"]) // 25)]:
        assert find_skill(s["dir_name"], search_dirs=roots) == Path(s["path"])

def test_pick_real_usage_shape_without_double_counting(tmp_path, capsys):
    root, runs = tmp_path / 'skills', tmp_path / 'runs'
    runs.mkdir()
    names = ['first', 'second', 'locked', 'pinned', 'stale', 'recent', 'past', 'collision']
    for name in names:
        _skill(root, name, name, BODY_A)
    _skill(root, 'other/collision', 'collision', BODY_A)
    usage = {n: dict(use_count=100, state='active') for n in names}
    usage['first'].update(use_count=3)
    usage['second'].update(use_count=2, view_count=2)
    usage['locked']['locked'] = usage['pinned']['pinned'] = True
    usage['stale']['state'] = 'stale'
    (root / '.usage.json').write_text(json.dumps(usage))
    for n, stamp in [('recent', lib.datetime.now()), ('past', lib.datetime(2020, 1, 1))]:
        d = runs / n / stamp.strftime('%Y%m%d_%H%M%S_%f')
        d.mkdir(parents=True)
        (d / 'metrics.json').write_text(json.dumps(dict(skill_name=n, status='evaluation_failed')))
    before = _tree_digest(tmp_path)
    assert lib.main(['pick', '--root', str(root), '--output-dir', str(runs), '-n', '8']) == 0
    out = json.loads(capsys.readouterr().out)
    assert [x['name'] for x in out['picks']] == ['first', 'second', 'past']
    assert out['picks'][1]['uses'] == 2
    assert _tree_digest(tmp_path) == before


def test_pick_excludes_dependency_copies(tmp_path, capsys):
    runs = tmp_path / "runs"
    runs.mkdir()
    _skill(tmp_path, "node_modules/unused", "unused", BODY_A)
    _skill(tmp_path, "venv/review", "review", BODY_A)
    _skill(tmp_path, "active/review", "review", BODY_A)
    usage = {name: dict(use_count=10, state="active") for name in ("unused", "review")}
    (tmp_path / ".usage.json").write_text(json.dumps(usage), encoding="utf-8")
    assert find_skill("unused", search_dirs=[tmp_path]) is None
    assert lib.main(["pick", "--root", str(tmp_path), "--output-dir", str(runs), "-n", "3"]) == 0
    assert [row["name"] for row in json.loads(capsys.readouterr().out)["picks"]] == ["review"]


def test_pick_refuses_unknown_lock_state(tmp_path, capsys):
    _skill(tmp_path, 'demo', 'demo', BODY_A)
    for text in ('[]', '{', '{"demo":{"locked":"false"}}', '{"demo":{"use_count":true}}',
                 '{"demo":{"locked":true},"demo":{"use_count":2}}'):
        (tmp_path / '.usage.json').write_text(text)
        assert lib.main(['pick', '--root', str(tmp_path), '--output-dir', str(tmp_path)]) == 2
        assert not capsys.readouterr().out


def _placeholder(d: Path, stage_key: str):
    m = json.loads((d / "metrics.json").read_text())
    m.update({"status": "budget_exhausted", "candidate_preserved": True} if stage_key == "budget"
             else {"status": "evaluation_failed", "failure_stage": "optimization"})
    (d / "metrics.json").write_text(json.dumps(m))
    (d / "evolved_candidate.md").write_text((d / "evolved_skill.md").read_text())
    (d / "evolved_skill.md").write_text((d / "baseline_skill.md").read_text())


@pytest.mark.parametrize("stage_key", ["budget", "optimization"])
def test_placeholder_runs_valid_clean_and_tamper_flagged(tmp_path, stage_key):
    skill = _skill(tmp_path / "skills", "c/one", "one", "baseline body")
    d = _run(tmp_path / "output", skill, "x")
    _placeholder(d, stage_key)
    assert lib.inspect_run(d)["findings"] == []
    cand = (d / "evolved_candidate.md").read_text()
    (d / "evolved_candidate.md").write_text(cand + "\nedited\n")
    assert any("evolved_candidate.md" in f for f in lib.inspect_run(d)["findings"])
    (d / "evolved_candidate.md").write_text(cand)
    (d / "evolved_skill.md").write_text(cand)  # candidate swapped into the placeholder
    assert any("evolved_skill.md" in f for f in lib.inspect_run(d)["findings"])
    (d / "evolved_skill.md").write_text((d / "baseline_skill.md").read_text())
    (d / "evolved_candidate.md").unlink()
    assert "missing artifact evolved_candidate.md" in lib.inspect_run(d)["findings"]


def test_forged_placeholder_in_improved_run_is_flagged(tmp_path):
    skill = _skill(tmp_path / "skills", "c/one", "one", "baseline body")
    d = _run(tmp_path / "output", skill, "improved")
    (d / "evolved_candidate.md").write_text((d / "evolved_skill.md").read_text())
    (d / "evolved_skill.md").write_text((d / "baseline_skill.md").read_text())
    assert any("evolved_skill.md" in f for f in lib.inspect_run(d)["findings"])


def test_early_budget_stop_baseline_only(tmp_path):
    skill = _skill(tmp_path / "skills", "c/one", "one", "baseline body")
    d = tmp_path / "output" / "one" / "20260101_000000_000001"
    d.mkdir(parents=True)
    (d / "baseline_skill.md").write_text(skill.read_text())
    (d / "metrics.json").write_text(json.dumps({"skill_name": "one", "skill_path": str(skill),
                                                "status": "budget_exhausted", "candidate_preserved": False}))
    info = lib.inspect_run(d, check_live=True)
    assert info["findings"] == [] and info["live"] == "unrecorded"
    (d / "evolved_skill.md").write_text("---\nname: one\n---\nplanted\n")
    assert lib.inspect_run(d)["findings"]


@pytest.mark.parametrize("status", ["not_improved", "constraints_failed", "evaluation_failed", "proxy_gain"])
def test_copied_unapproved_candidate_is_not_labelled_applied(tmp_path, status):
    skill = _skill(tmp_path / "skills", "c/one", "one", "baseline body")
    d = _run(tmp_path / "output", skill, status)
    skill.write_text((d / "evolved_skill.md").read_text())
    assert lib.inspect_run(d, check_live=True)["live"] == "unapproved_candidate_applied"


@pytest.mark.parametrize("name", ["baseline_skill.md", "evolved_skill.md", "evolved_candidate.md"])
def test_unreadable_preserved_run_artifact(tmp_path, name):
    skill = _skill(tmp_path / "skills", "c/one", "one", "baseline body")
    d = _run(tmp_path / "output", skill, "x")
    _placeholder(d, "budget")
    (d / name).write_bytes(b"\xff")
    report = lib.inspect_run(d)
    assert report["artifacts"][name]
    assert report["findings"] == [f"unreadable artifact {name}"]


@pytest.mark.parametrize("fitness", ["exact", "heuristic"])
def test_improved_non_judge_run_cannot_authorize_apply(tmp_path, fitness):
    skill = _skill(tmp_path / "skills", "c/one", "one", "baseline body")
    d = _run(tmp_path / "output", skill, "improved")
    path = d / "metrics.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "fitness": fitness}))
    skill.write_text((d / "evolved_skill.md").read_text())
    assert lib.inspect_run(d, check_live=True)["live"] == "unapproved_candidate_applied"
