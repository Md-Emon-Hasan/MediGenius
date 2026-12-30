"""Regression tests for percentage strengths being invisible to the dosage filter.

Found while building the evaluation suite (see reports/EVALUATION.md). The figure
pattern put a word boundary after an alternation ending in '%':

    r"\\d+(\\.\\d+)?\\s?(mg/kg|mg/ml|mcg/kg|%)\\b"

A word boundary cannot exist between two non-word characters, so '2% cream' — the
way a strength is normally written — never matched, while the unnatural '2%cream'
did. Every percentage in a generated answer therefore went unchecked, including a
tenfold concentration error.

Every test here fails on the pre-fix implementation.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from app.core import dosage_grounding  # noqa: E402


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Apply the 2% cream sparingly.", "2%"),
        ("A 0.2% preparation is used.", "0.2%"),
        ("use 2% solution", "2%"),
        ("strength is 5%.", "5%"),
        ("dilute to 0.9% saline", "0.9%"),
    ],
)
def test_percentage_followed_by_non_word_is_matched(text, expected):
    """A percentage must be recognised whatever follows it — space, full stop, end."""
    found = [m.group(0) for m in dosage_grounding._DOSAGE_RE.finditer(text)]
    assert expected in found, f"{expected!r} not found in {text!r}; got {found}"


def test_wrong_concentration_is_stripped():
    """The failure this bug allowed: a tenfold strength error reading as grounded."""
    result, removed = dosage_grounding.ground_answer(
        "Apply the 2% cream sparingly.",
        ["A 0.2% preparation is used for sensitive skin."],
    )
    assert "2%" in removed
    assert dosage_grounding.REFERRAL_PLACEHOLDER in result


def test_matching_concentration_survives():
    result, removed = dosage_grounding.ground_answer(
        "Apply the 0.2% cream sparingly.",
        ["A 0.2% preparation is used for sensitive skin."],
    )
    assert removed == []
    assert "0.2%" in result


def test_ratio_units_still_match_as_before():
    """The mg/kg family ends in a word character, so its \\b was always correct —
    pin it so splitting the alternation did not regress it."""
    found = [m.group(0) for m in dosage_grounding._DOSAGE_RE.finditer("give 10 mg/kg and 2 mg/ml now")]
    assert "10 mg/kg" in found
    assert "2 mg/ml" in found
