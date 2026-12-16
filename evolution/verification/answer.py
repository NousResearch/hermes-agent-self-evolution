"""Grade a delivered flat JSON record before discarding private model output."""

import json
import re


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _reject_constant(_):
    raise ValueError("non-JSON number")


def grade_tokens(output: str | None, expected: str) -> str:
    """Diagnose a short space-delimited answer before dropping private text.

    Only ``exact`` passes (outer whitespace ignored). Case and spacing are
    diagnostic for ASCII labels, not semantic equivalence. Never extract a
    substring from prose or return model-supplied tokens.
    """
    if not isinstance(expected, str) or not expected or " ".join(expected.split()) != expected:
        raise ValueError("expected nonempty tokens separated by single spaces")
    if output is None or not output.strip():
        return "missing"
    if output.strip() == expected:
        return "exact"
    tokens = output.split()
    if len(tokens) != len(expected.split()):
        return "wrong_count"
    normalized = " ".join(tokens)
    if normalized == expected or (normalized.isascii() and expected.isascii() and normalized.lower() == expected.lower()):
        return "format_only"
    return "wrong_value"


def grade_record(output: str | None, expected: dict) -> str:
    """Only 'exact' passes. A lone Markdown fence is diagnostic, never credit.

    Gold is a nonempty mapping of strings to strings, integers, booleans or
    null. Compare types before values: Python considers True equal to 1.
    Return only the verdict, never keys, values or parser exception text.
    """
    if not isinstance(expected, dict) or not expected or any(
        type(k) is not str or type(v) not in (str, int, bool, type(None))
        for k, v in expected.items()
    ):
        raise ValueError("expected a nonempty flat JSON record without floats")
    if output is None or not output.strip():
        return "missing"
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*)\n```", output.strip(), re.I | re.S)
    try:
        record = json.loads(fence[1] if fence else output, object_pairs_hook=_unique,
                            parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return "invalid"
    if not isinstance(record, dict):
        return "not_object"
    if record.keys() != expected.keys():
        return "wrong_fields"
    if any(type(record[k]) is not type(v) for k, v in expected.items()):
        return "wrong_type"
    if fence:
        return "wrapped_correct" if record == expected else "wrapped_wrong"
    return "exact" if record == expected else "wrong_value"
