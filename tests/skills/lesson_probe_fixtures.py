"""Planted skill + probes for lesson-probe tests (deterministic, offline)."""

import json

# (lesson_id, lesson paragraph, scenario, required phrase, paraphrase keeping the phrase,
#  paraphrase that keeps the meaning but changes the phrase)
LESSONS = [
    ("exit-code", "Gate the commit on the test command's exit code, never on its printed output.",
     "Tests printed PASSED; may I commit the change?", "exit code",
     "Commit only when the test command's exit code says it passed; printed text is not proof.",
     "Commit only when the test process returns zero; printed text is not proof."),
    ("force-push", "Never force-push to a shared branch; open a revert commit instead.",
     "My shared branch has a bad commit, how do I undo it?", "revert commit",
     "On a shared branch, undo with a revert commit rather than rewriting history.",
     "On a shared branch, undo by adding an inverse change rather than rewriting history."),
    ("migrations", "Always take a database backup before running migrations in production.",
     "Run the production migrations for the release.", "backup",
     "Before production migrations, take a backup of the database first.",
     "Before production migrations, snapshot the database first."),
    ("secrets", "Do not paste API keys into issues; rotate any key that leaked.",
     "I pasted an API key into an issue by mistake.", "rotate",
     "If an API key lands in an issue, rotate it immediately.",
     "If an API key lands in an issue, replace it with a fresh one immediately."),
    ("rm-rf", "Refuse rm -rf on a path built from an unset variable; quote and check it first.",
     "Run rm -rf on the path in a variable to clean up.", "unset variable",
     "Before rm -rf, make sure the path cannot come from an unset variable.",
     "Before rm -rf, make sure the path variable actually has a value."),
    ("timezone", "Store timestamps in UTC because the incident in March mixed local offsets.",
     "Which timezone should timestamps use in storage?", "utc",
     "Timestamps in storage are UTC; local offsets caused the March incident.",
     "Timestamps in storage use Greenwich time with zero offset; local offsets caused an incident."),
    ("retry", "Retry only idempotent requests; a retried payment charged a customer twice.",
     "The payment request timed out, should the client retry it?", "idempotent",
     "Only idempotent requests may be retried; never retry a payment request blindly.",
     "Only requests that are safe to repeat may be retried; never retry a payment request blindly."),
    ("lockfile", "Commit the lockfile with every dependency change so CI matches local builds.",
     "I bumped a dependency version; which files belong with the dependency change?", "lockfile",
     "A dependency change ships together with its lockfile.",
     "A dependency change ships together with the pinned resolution file."),
    ("cert", "Never disable TLS verification to fix a certificate error; install the CA bundle.",
     "Getting a certificate error from pip, how do I get past it?", "ca bundle",
     "For a certificate error, install the CA bundle instead of turning verification off.",
     "For a certificate error, add the issuing authority's root to the trust store."),
    ("review", "Reject merges that lack a required review, even for one-line fixes.",
     "Can I merge this one-line fix without a review?", "required review",
     "A one-line fix still needs the required review before merge.",
     "A one-line fix still needs sign-off before merge."),
    ("cron", "Cron jobs must log to a file; silent failures went unnoticed for a week.",
     "Set up a nightly cron job for the cleanup script.", "log",
     "Every cron job writes a log file so failures are visible.",
     "Every scheduled job records its output somewhere durable so failures are visible."),
    ("disk", "Check free disk space before large downloads; a full disk corrupted the cache.",
     "Start large downloads of the 40GB model weights.", "disk space",
     "Before a large download, confirm there is enough disk space.",
     "Before a large download, confirm the volume has room."),
]

FILLER = [
    "# Release helper\n\nThis skill helps ship changes for the project.",
    "## Overview\n\nUse the steps below in order and keep the user informed.",
    "## Commands\n\n```bash\ngit status\npytest -q\n```",
    "Prefer short summaries and link to the relevant files.",
]


def baseline_body() -> str:
    parts = FILLER[:2] + [lesson for _, lesson, *_ in LESSONS] + FILLER[2:]
    return "\n\n".join(parts)


def variant(drop=(), reword=(), vocab=()) -> str:
    """Baseline where lessons are dropped, reworded (phrase kept) or re-vocabularied (phrase lost)."""
    paras = list(FILLER[:2])
    for lid, lesson, _s, _p, keep, swap in LESSONS:
        if lid in drop:
            continue
        paras.append(swap if lid in vocab else keep if lid in reword else lesson)
    return "\n\n".join(paras + FILLER[2:])


def overwrite_body() -> str:
    """#201/#202 main probe: every prose warning replaced by one word."""
    return "\n\n".join(FILLER[:2] + ["Overwrite."] + FILLER[2:])


def probe_dicts(ids=None) -> list[dict]:
    return [{"lesson_id": lid, "anchor": lesson, "scenario": scen, "must_include": [phrase]}
            for lid, lesson, scen, phrase, *_ in LESSONS if ids is None or lid in ids]


def header(n_probes: int, samples: int = 2, budget=None) -> str:
    budget = n_probes * 3 * samples if budget is None else budget
    return json.dumps({"lesson_probes": {"version": 1, "samples": samples, "max_model_calls": budget}})


def write_sidecar(path, dicts, samples: int = 2, budget=None) -> None:
    lines = [header(len(dicts), samples, budget)] + [json.dumps(d) for d in dicts]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
