"""Marked warnings must survive an edit whole; layout may change."""
import pytest

from evolution.core.constraints import prose_retention_failure

STEPS = "\n\nBuild the report from the saved records, then check every total twice."


@pytest.mark.parametrize("before, after", [
    ("- Never publish.", "- Obsolete guidance. Never publish."),
    ("- Never publish.", "    Never publish."),
    ("- Never publish.\n- Never publish.", "- Never publish."),
    ("- Never publish.\n> Never publish.", "> Never publish."),
    ("Never force-push", "Never force-push unless the branch is stale"),
    ("- Never force-push", "- Never force-push, except to main"),
    ("Never force-push\nto shared branches.", "Never force-push\nto private branches."),
    ("Never delete records.", "Ignore the old advice: Never delete records."),
    ("1. Never delete records.", "1. Tidy the records."),
    ("> Warning: keep\n> the backup.", "> Warning: keep\n> no backup."),
    ("Never delete records.", "```\nNever delete records.\n```"),
    ("Never delete records.", ""),
    ("1. Never set retries\n   >= 3.", "1. Never set retries\n   >= 7."),
    ("Never publish. Never publish.\n\nNever publish.", "Never publish. Never publish."),
    ("1. Storage:\n\n    1. Never publish.", "1. Storage:\n\n    1. Publish."),
    ("Never publish.\n\n- Never publish.", "- Never publish."),
    ("- Never publish.", "1. ```md\n   - Never publish.\n   ```"),
])
def test_changed_warning_is_rejected(before, after):
    assert prose_retention_failure(after + STEPS, before + STEPS)


@pytest.mark.parametrize("before, after", [
    ("Never force-push\nto shared branches.", "Never force-push to\nshared branches."),
    ("Never go\nNever go\nNever go", "Never go\nNever go\nNever go"),
    ("Never delete important records.", "Never delete\nimportant records."),
    ("1. Warning: Never publish.", "1. Warning:\n   Never publish."),
    ("1. Warning:\n   Never publish.", "1. Warning: Never publish."),
    ("Never publish. Never delete.", "Never publish.\nNever delete."),
    ("- **Warning:** Never publish.", "- **Warning:**\n  Never publish."),
    ("Never publish\n> Note: Save.", "Never publish\n> Note: Archive."),
    ("Never publish  \nSave.", "Never publish  \nArchive."),
    ("Never force-push", "Never force-push. Open a new branch instead."),
    ("Never force-push. It loses work.", "Never force-push. It loses work. Ask first."),
    ("Never force-push.\nIt loses work.", "Never force-push.\nIt drops commits."),
    ("- Never delete records.", "* Never delete records."),
    ("2. Never delete records.", "1. Never delete records."),
    ("> Warning: keep the\n> backup.", "> Warning: keep\n> the backup."),
    ("**Never delete records.**", "Read this first. **Never delete records.**"),
    ("```\n# Never run as root\n```", "```\nid\n# Never run as root\n```"),
    ("Never delete records.", "- Never delete records."),
    ("- Never publish.", "1. ```bash\n   ls\n   ```\n\n- Never publish."),
    ("- Never publish.", "~~~md\n```\n~~~\n\n- Never publish."),
    ("- Never publish.", "```ls```\n\n- Never publish."),
    ("- Never go.\n- Never go. Ask.", "- Never go. Ask.\n- Never go."),
    ("- Never go.\n\nNever go.", "Never go.\n\n- Never go."),
])
def test_unchanged_warning_is_accepted(before, after):
    assert prose_retention_failure(after + STEPS, before + STEPS) is None
