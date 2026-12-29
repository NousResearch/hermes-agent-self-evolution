import pytest

from evolution.verification.reference_scope import audit


def test_a_correct_edit_can_disagree_with_an_out_of_scope_reference():
    before = {"label": "bin-7", "stock": 2}
    expected = {"label": "7", "stock": 3}
    result = audit(before, expected, {"label": "7", "stock": 2}, editable=["label"])
    assert result == {"decision": "hold", "reference_outside": 1,
                      "candidate_outside": 0, "target_mismatches": 0}
    assert audit(before, expected, expected, editable=["label"])["decision"] == "hold"
    expected["stock"] = 2
    assert audit(before, expected, expected, editable=["label"])["decision"] == "match"
    assert audit(before, expected, before, editable=["label"])["decision"] == "different"


def test_missing_evidence_is_not_a_blank_field_and_bool_is_not_one():
    before = {"edit": None, "protected": 1}
    for bad in ({"edit": None}, dict(before, extra=0), dict(before, edit=float("nan"))):
        with pytest.raises(ValueError):
            audit(before, bad, before, editable=["edit"])
    for mask in ([], ["typo"], ["edit", "edit"], "edit"):
        with pytest.raises(ValueError):
            audit(before, before, before, editable=mask)
    result = audit(before, before, dict(before, protected=True), editable=["edit"])
    assert result["candidate_outside"] == 1
    assert result["decision"] == "different"
