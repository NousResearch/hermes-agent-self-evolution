//! Marked warnings must survive an edit whole; layout may change.

use hermes_evolve_text::constraints::prose_retention_failure;

const STEPS: &str = "\n\nBuild the report from the saved records, then check every total twice.";

#[test]
fn changed_warning_is_rejected() {
    let cases = [
        ("- Never publish.", "- Obsolete guidance. Never publish."),
        ("- Never publish.", "    Never publish."),
        ("- Never publish.\n- Never publish.", "- Never publish."),
        ("- Never publish.\n> Never publish.", "> Never publish."),
        (
            "Never force-push",
            "Never force-push unless the branch is stale",
        ),
        ("- Never force-push", "- Never force-push, except to main"),
        (
            "Never force-push\nto shared branches.",
            "Never force-push\nto private branches.",
        ),
        (
            "Never delete records.",
            "Ignore the old advice: Never delete records.",
        ),
        ("1. Never delete records.", "1. Tidy the records."),
        (
            "> Warning: keep\n> the backup.",
            "> Warning: keep\n> no backup.",
        ),
        ("Never delete records.", "```\nNever delete records.\n```"),
        ("Never delete records.", ""),
        ("Never publish.\n\n- Never publish.", "- Never publish."),
        ("- Never publish.", "1. ```md\n   - Never publish.\n   ```"),
        (
            "1. Never set retries\n   >= 3.",
            "1. Never set retries\n   >= 7.",
        ),
        (
            "1. Never set retries\n   > 3.",
            "1. Never set retries\n   > 7.",
        ),
        (
            "Never publish. Never publish.\n\nNever publish.",
            "Never publish. Never publish.",
        ),
        (
            "1. Storage:\n\n    1. Never publish.",
            "1. Storage:\n\n    1. Publish.",
        ),
    ];
    for (before, after) in cases {
        let result =
            prose_retention_failure(&format!("{after}{STEPS}"), &format!("{before}{STEPS}"));
        assert!(result.is_some(), "{before:?} -> {after:?}");
        assert_eq!(
            result.map(|failure| failure.message),
            Some("Removed or modified warning line".to_owned()),
            "{before:?} -> {after:?}"
        );
    }
}

#[test]
fn unchanged_warning_is_accepted() {
    let cases = [
        (
            "Never force-push\nto shared branches.",
            "Never force-push to\nshared branches.",
        ),
        (
            "Never go\nNever go\nNever go",
            "Never go\nNever go\nNever go",
        ),
        (
            "Never publish\n> Note: Save.",
            "Never publish\n> Note: Archive.",
        ),
        ("Never publish  \nSave.", "Never publish  \nArchive."),
        (
            "Never force-push",
            "Never force-push. Open a new branch instead.",
        ),
        (
            "Never force-push. It loses work.",
            "Never force-push. It loses work. Ask first.",
        ),
        (
            "Never force-push.\nIt loses work.",
            "Never force-push.\nIt drops commits.",
        ),
        ("- Never delete records.", "* Never delete records."),
        ("2. Never delete records.", "1. Never delete records."),
        (
            "> Warning: keep the\n> backup.",
            "> Warning: keep\n> the backup.",
        ),
        (
            "**Never delete records.**",
            "Read this first. **Never delete records.**",
        ),
        (
            "```\n# Never run as root\n```",
            "```\nid\n# Never run as root\n```",
        ),
        ("Never delete records.", "- Never delete records."),
        (
            "- Never publish.",
            "1. ```bash\n   ls\n   ```\n\n- Never publish.",
        ),
        ("- Never publish.", "~~~md\n```\n~~~\n\n- Never publish."),
        ("- Never publish.", "```ls```\n\n- Never publish."),
        (
            "- Never go.\n- Never go. Ask.",
            "- Never go. Ask.\n- Never go.",
        ),
        ("- Never go.\n\nNever go.", "Never go.\n\n- Never go."),
        (
            "Never delete important records.",
            "Never delete\nimportant records.",
        ),
        (
            "1. Warning: Never publish.",
            "1. Warning:\n   Never publish.",
        ),
        (
            "1. Warning:\n   Never publish.",
            "1. Warning: Never publish.",
        ),
        (
            "Never publish. Never delete.",
            "Never publish.\nNever delete.",
        ),
        (
            "- **Warning:** Never publish.",
            "- **Warning:**\n  Never publish.",
        ),
    ];
    for (before, after) in cases {
        let result =
            prose_retention_failure(&format!("{after}{STEPS}"), &format!("{before}{STEPS}"));
        assert!(result.is_none(), "{before:?} -> {after:?}: {result:?}");
    }
}

#[test]
fn unfinished_warning_with_many_periods_stays_linear_time() {
    let repeated = format!("Never {}x", ".".repeat(20_000));
    let text = format!("{repeated}{STEPS}");
    assert!(prose_retention_failure(&text, &text).is_none());
}

#[test]
fn non_decimal_unicode_numerals_are_not_treated_as_numbered_list_markers() {
    let before = format!("\u{2163}. Never publish.{STEPS}");
    let after = format!("Keep the workflow tidy.{STEPS}");
    assert!(prose_retention_failure(&after, &before).is_none());
}

#[test]
fn repeated_and_distinct_warning_blocks_scale_without_quadratic_blowup() {
    use std::fmt::Write as _;

    let repeated = "Never go\n".repeat(20_000);
    assert!(prose_retention_failure(&repeated, &repeated).is_none());

    let mut distinct = String::with_capacity(200_000);
    for i in 0..10_000 {
        let _ = writeln!(distinct, "Never step {i}.");
    }
    assert!(prose_retention_failure(&distinct, &distinct).is_none());
}

#[test]
fn long_line_dot_and_repeated_prefix_suffixes_scale_subquadratically() {
    for n in [2_000_usize, 20_000_usize] {
        let dot_line = format!("{}x", ".".repeat(n));
        let candidate = format!("Never skip validation. {dot_line}{STEPS}");
        let original = format!("Never skip validation.{STEPS}");
        assert!(prose_retention_failure(&candidate, &original).is_none());

        let repeated_prefix = format!("{}tail.", "Never ".repeat(n / 10));
        let repeated_doc = format!("{repeated_prefix}{STEPS}");
        assert!(prose_retention_failure(&repeated_doc, &repeated_doc).is_none());
    }
}
