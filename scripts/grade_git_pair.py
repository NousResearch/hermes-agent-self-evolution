"""Grade a real fix in a git checkout with repair-outcome (one SOURCE, optional --also files).

Runs the checkout's own pytest three times under evidence collection:
  broken   = SOURCE as of --base,
  fixed    = SOURCE as currently checked out,
  control  = the --base bytes plus a trailing comment (must repeat broken's outcomes exactly).
Then grades fixed and control against broken. SOURCE and every --overlay are
restored byte for byte on normal return and handled errors. Use a disposable
checkout: termination can leave the base or control in place (see docs/gates.md).

The child runs with an `env -i`-style environment (PATH, HOME, TERM) plus the
deterministic TZ=UTC, LANG=C.UTF-8, PYTHONHASHSEED=0 that Hermes's
scripts/run_tests.sh sets; `--env K=V` adds or overrides one. Without TZ=UTC,
real Hermes fixes whose tests render local dates fail in the "fixed" run.
Installed pytest plugins autoload, as under the checkout's own runner.
The plugin is copied into <checkout>/.evidence-plugin for the run: suites with a
home I/O guard refuse reads of a plugin that lives inside a guarded home.

This executes the checkout's tests. Use it on code you would run anyway.

  python scripts/grade_git_pair.py --checkout WT --source agent/x.py \
      --base origin/main --python WT_VENV/bin/python tests/agent/test_x.py
Exit: 0 fix credited and control held, 1 otherwise, 2 setup error.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLUGIN = REPO / "evolution/verification/pytest_evidence.py"
CHILD_ENV = ("PATH", "HOME", "TERM")
DETERMINISTIC = dict(TZ="UTC", LANG="C.UTF-8", PYTHONHASHSEED="0")


def _run(checkout, python, source, tests, tag, out, also=(), extra_env=None):
    env = {k: os.environ[k] for k in CHILD_ENV if k in os.environ}
    env.update(DETERMINISTIC, **(extra_env or {}))
    # Installed plugins load as they do in the checkout's own runner: without pytest-asyncio
    # every async test fails. The evidence plugin still refuses retries and odd outcomes.
    # Only clean up reports inside the private directory created by grade().
    plugin_dir = checkout / ".evidence-plugin"
    env.update(PYTHONPATH=str(plugin_dir))
    local = plugin_dir / f"{tag}.json"
    proc = subprocess.run([python, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "pytest_evidence",
                           "--evidence-source", source, "--evidence-out", str(local.relative_to(checkout)),
                           *(f"--evidence-co-source={rel}" for rel in also), *tests],
                          cwd=checkout, env=env, capture_output=True, text=True, timeout=1800)
    try:
        if proc.returncode not in (0, 1) or not local.is_file():
            raise RuntimeError(f"{tag}: pytest exit {proc.returncode}\n{proc.stdout[-1500:]}{proc.stderr[-1500:]}")
        report = json.loads(local.read_text(encoding="utf-8"))
    finally:
        local.unlink(missing_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(report), encoding="utf-8")
    return dict(report=report, stages=[proc.returncode], shell_exit=proc.returncode)


def _grade(broken, candidate, out, name, **policy):
    panel = out / f"{name}-panel.json"
    # Collected, not executed: a run that stops early must not shrink its own contract.
    nodes = candidate["report"]["collection_order"]
    panel.write_text(json.dumps(dict(required=nodes, targets=broken["report"]["failed"],
                                     baseline=broken, candidate=candidate, **policy)), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", "-m", "evolution.verification", "repair-outcome", str(panel)],
                          cwd=REPO, capture_output=True, text=True, timeout=60,
                          env=dict(os.environ, PYTHONPATH=str(REPO)))
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
            decision = parsed.get("decision") if isinstance(parsed, dict) else proc.stdout.strip()[-300:]
        except ValueError:
            decision = proc.stdout.strip()[-300:]
    else:
        decision = proc.stderr.strip()[-300:]
    return dict(exit=proc.returncode, decision=decision)


def _cache_sources(root, rels):
    # Imports through tracked symlinks use the alias basename for their bytecode.
    targets = {(root / rel).resolve() for rel in rels}
    names = set(rels)
    index = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root)
    for entry in index.split(b"\0"):
        if entry.startswith(b"120000 "):
            alias = os.fsdecode(entry.split(b"\t", 1)[1])
            if (root / alias).resolve() in targets:
                names.add(alias)
    return names


def _drop_bytecode(root, rels):
    """Python trusts cached bytecode by size and whole second, or not at all: never keep another run's."""
    for path in (root / rel for rel in rels):
        cache = path.parent / "__pycache__"
        if cache.is_symlink() or not cache.resolve().is_relative_to(root):
            raise RuntimeError(f"cannot clear redirected bytecode directory: {cache}")
        for cached in cache.glob(glob.escape(path.stem) + ".*.pyc"):
            cached.unlink(missing_ok=True)


def grade(checkout, source, tests, base, python, overlays=(), out=None, also=(), extra_env=None,
          require_observed=()):
    checkout = Path(checkout).resolve()
    out = Path(out or tempfile.mkdtemp(prefix="grade-pair-"))
    out.mkdir(parents=True, exist_ok=True)
    old = {rel: subprocess.run(["git", "show", f"{base}:{rel}"], cwd=checkout, capture_output=True, check=True).stdout
           for rel in (source, *also)}
    saved = {rel: (checkout / rel).read_bytes() for rel in [source, *also, *(o[0] for o in overlays)]}
    cache_sources = _cache_sources(checkout, saved)
    plugin_dir = checkout / ".evidence-plugin"
    if plugin_dir.exists():
        raise RuntimeError(f"{plugin_dir} already exists")
    try:
        plugin_dir.mkdir()
        shutil.copy2(PLUGIN, plugin_dir / PLUGIN.name)
        for rel, path in overlays:
            (checkout / rel).write_bytes(Path(path).read_bytes())
        runs = {}
        control = dict(old, **{source: old[source] + b"\n# unchanged behaviour\n"})
        for tag, files in (("broken", old), ("fixed", {rel: saved[rel] for rel in old}), ("control", control)):
            for rel, data in files.items():
                (checkout / rel).write_bytes(data)
            _drop_bytecode(checkout, cache_sources)
            runs[tag] = _run(checkout, python, source, tests, tag, out, also, extra_env)
            # A typo, a deselected test or a module-level skip leaves no node to report as skipped.
            unknown = sorted(set(require_observed) - set(runs[tag]["report"]["collection_order"]))
            if unknown:
                raise RuntimeError(f"{tag}: --require-observed tests not collected: {unknown}")
    finally:
        for rel, data in saved.items():
            (checkout / rel).write_bytes(data)
        shutil.rmtree(plugin_dir, ignore_errors=True)
        _drop_bytecode(checkout, cache_sources)
    if any((checkout / rel).read_bytes() != data for rel, data in saved.items()):
        raise RuntimeError("checkout not restored")
    policy = dict(require_observed=sorted(set(require_observed))) if require_observed else {}
    result = dict(nodes=len(runs["fixed"]["report"]["execution_order"]), failing_before=runs["broken"]["report"]["failed"],
                  exits={t: r["shell_exit"] for t, r in runs.items()},
                  # Counted in nodes, but setup skipped them: they checked nothing.
                  skipped={t: sum(events == [["setup", "skipped"]] for events in r["report"]["nodes"].values())
                           for t, r in runs.items()},
                  fix=_grade(runs["broken"], runs["fixed"], out, "fix", **policy),
                  control=_grade(runs["broken"], runs["control"], out, "control"), evidence=str(out))
    if policy:
        result["unobserved"] = [n for n in policy["require_observed"] if any(
            r["report"]["nodes"].get(n, [["setup", "skipped"]]) == [["setup", "skipped"]] for r in runs.values())]
    # A refused control is not a held one: a skip, error or lost test there can hide a target that flaked green.
    inventory = sorted(runs["broken"]["report"]["collection_order"])
    complete = all(sorted(run["report"][key]) == inventory for run in runs.values()
                   for key in ("collection_order", "execution_order"))
    result["control_reproduced"] = (result["control"] == dict(exit=1, decision="hold")
                                    and runs["control"]["report"]["nodes"] == runs["broken"]["report"]["nodes"])
    result["credited"] = (complete and result["control_reproduced"]
                          and result["fix"] == dict(exit=0, decision="repair_only"))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkout", required=True)
    p.add_argument("--source", required=True, help="a changed file; calls into it or an --also file cover the targets")
    p.add_argument("--env", action="append", default=[], metavar="K=V",
                   help="child environment variable (repeatable); overrides the deterministic defaults")
    p.add_argument("--also", action="append", default=[], metavar="REL",
                   help="another file the fix changes; swapped with SOURCE and bound into its digest")
    p.add_argument("--base", required=True, help="git revision holding the broken SOURCE")
    p.add_argument("--python", required=True, help="interpreter with the checkout's test dependencies")
    p.add_argument("--overlay", action="append", default=[], metavar="REL=FILE",
                   help="temporarily replace REL with FILE for all three runs")
    p.add_argument("--require-observed", action="append", default=[], metavar="NODEID",
                   help="exact pytest node ID that must run, not skip, for credit (repeatable); choose before grading")
    p.add_argument("--out", help="directory for evidence and panels")
    p.add_argument("tests", nargs="+")
    a = p.parse_args(argv)
    try:
        overlays = [tuple(o.split("=", 1)) for o in a.overlay]
        if any(len(o) != 2 for o in overlays):
            raise ValueError("--overlay takes REL=FILE")
        extra_env = dict(item.split("=", 1) for item in a.env if "=" in item)
        if len(extra_env) != len(a.env):
            raise ValueError("--env expects K=V")
        result = grade(a.checkout, a.source, a.tests, a.base, a.python, overlays, a.out, a.also, extra_env,
                       a.require_observed)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"setup error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["credited"] else 1


if __name__ == "__main__":
    sys.exit(main())
