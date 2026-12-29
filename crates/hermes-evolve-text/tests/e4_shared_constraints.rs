//! Shared proposal-time and final-validation constraint helpers.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]

#[test]
fn prose_retention_failure_matches_final_content_validation() {
    let original = "Keep this explanation long enough to catch removal.\nNever delete data.\nRun `alpha one` then `beta two`.";
    let warning_removed =
        "Keep this explanation long enough to catch removal.\nRun `alpha one` then `beta two`.";
    let failure =
        hermes_evolve_text::constraints::prose_retention_failure(warning_removed, original)
            .expect("warning removal must fail proposal validation");
    assert_eq!(failure.message, "Removed or modified warning line");
    let final_result = hermes_evolve_text::constraints::check_content_retention(
        warning_removed,
        original,
        &hermes_evolve_text::constraints::ConstraintLimits::default(),
    );
    assert_eq!(final_result, failure);

    let shortened = "Never delete data.\nRun `alpha one`.";
    let proposal = hermes_evolve_text::constraints::prose_retention_failure(shortened, original)
        .expect("large body removal must fail");
    assert_eq!(proposal.message, "Removed over half of the original body");
    assert!(
        proposal
            .details
            .as_deref()
            .is_some_and(|details| details.contains("beta two"))
    );
    assert!(hermes_evolve_text::constraints::prose_retention_failure(original, original).is_none());
}

#[test]
fn nested_frontmatter_detection_uses_skill_fields_only() {
    assert!(hermes_evolve_text::constraints::has_nested_frontmatter(
        "---\nname: inner\n---\nBody"
    ));
    assert!(hermes_evolve_text::constraints::has_nested_frontmatter(
        "---\ndescription: inner\n---\nBody"
    ));
    assert!(!hermes_evolve_text::constraints::has_nested_frontmatter(
        "---\nmetadata: inner\n---\nBody"
    ));
    assert!(!hermes_evolve_text::constraints::has_nested_frontmatter(
        "Body only"
    ));
}
