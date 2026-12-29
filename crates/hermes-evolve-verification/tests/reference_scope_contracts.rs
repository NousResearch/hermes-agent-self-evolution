//! Contracts for reference changes outside a declared edit boundary.

use hermes_evolve_verification::reference_scope::audit;
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn error(
    before: &Value,
    reference: &Value,
    candidate: &Value,
    editable: &[&str],
) -> TestResult<String> {
    match audit(before, reference, candidate, editable) {
        Ok(result) => Err(format!("invalid scope was accepted: {result}").into()),
        Err(error) => Ok(error.to_string()),
    }
}

#[test]
fn a_correct_edit_can_disagree_with_an_out_of_scope_reference() -> TestResult {
    let before = json!({"label": "bin-7", "stock": 2});
    let mut expected = json!({"label": "7", "stock": 3});
    let repaired = json!({"label": "7", "stock": 2});
    assert_eq!(
        audit(&before, &expected, &repaired, &["label"])?,
        json!({
            "decision": "hold",
            "reference_outside": 1,
            "candidate_outside": 0,
            "target_mismatches": 0,
        })
    );
    assert_eq!(
        audit(&before, &expected, &expected, &["label"])?["decision"],
        json!("hold")
    );
    expected["stock"] = json!(2);
    assert_eq!(
        audit(&before, &expected, &expected, &["label"])?["decision"],
        json!("match")
    );
    assert_eq!(
        audit(&before, &expected, &before, &["label"])?["decision"],
        json!("different")
    );
    Ok(())
}

#[test]
fn missing_evidence_is_not_a_blank_field_and_bool_is_not_one() -> TestResult {
    let before = json!({"edit": null, "protected": 1});
    for bad in [
        json!({"edit": null}),
        json!({"edit": null, "protected": 1, "extra": 0}),
        json!({"edit": null, "other": 1}),
    ] {
        let message = error(&before, &bad, &before, &["edit"])?;
        assert!(message.contains("identical nonempty"), "{message}");
    }
    for mask in [vec![], vec!["typo"], vec!["edit", "edit"]] {
        let message = error(&before, &before, &before, &mask)?;
        assert!(message.contains("nonempty list"), "{message}");
    }
    let candidate = json!({"edit": null, "protected": true});
    let result = audit(&before, &before, &candidate, &["edit"])?;
    assert_eq!(result["candidate_outside"], json!(1));
    assert_eq!(result["decision"], json!("different"));
    assert_eq!(result["reference_outside"], json!(0));
    Ok(())
}

#[test]
fn invalid_inventories_scalars_and_edit_masks_are_refused() -> TestResult {
    let valid = json!({"edit": null, "protected": 1});
    for bad in [Value::Null, json!([]), json!({})] {
        assert!(error(&bad, &valid, &valid, &["edit"])?.contains("identical nonempty"));
        assert!(error(&valid, &bad, &valid, &["edit"])?.contains("identical nonempty"));
        assert!(error(&valid, &valid, &bad, &["edit"])?.contains("identical nonempty"));
    }
    for bad in [
        json!({"edit": [], "protected": 1}),
        json!({"edit": {}, "protected": 1}),
    ] {
        assert!(error(&valid, &bad, &valid, &["edit"])?.contains("finite scalar"));
    }
    let blank_key = json!({"edit": null, " ": 1});
    let message = error(&blank_key, &blank_key, &blank_key, &["edit"])?;
    assert!(message.contains("named fields"), "{message}");
    let empty_string_mask: &[&str] = &[""];
    assert!(error(&valid, &valid, &valid, empty_string_mask)?.contains("nonempty list"));
    Ok(())
}

#[test]
fn comparisons_include_numeric_types_without_exposing_field_values() -> TestResult {
    let before = json!({"target": 1, "protected": "secret-before"});
    let reference = json!({"target": 3, "protected": "secret-before"});
    let float = json!({"target": 3.0, "protected": "secret-before"});
    let result = audit(&before, &reference, &float, &["target"])?;
    assert_eq!(result["decision"], json!("different"));
    assert_eq!(result["target_mismatches"], json!(1));
    assert!(!result.to_string().contains("secret-before"));
    assert!(!result.to_string().contains("3.0"));
    Ok(())
}

#[test]
fn target_and_collateral_mistakes_stay_separate() -> TestResult {
    let before = json!({"a": 1, "b": 2, "locked": 3});
    let reference = json!({"a": 4, "b": 5, "locked": 3});
    let candidate = json!({"a": 9, "b": 8, "locked": 7});
    assert_eq!(
        audit(&before, &reference, &candidate, &["a", "b"])?,
        json!({
            "decision": "different",
            "reference_outside": 0,
            "candidate_outside": 1,
            "target_mismatches": 2,
        })
    );
    Ok(())
}
