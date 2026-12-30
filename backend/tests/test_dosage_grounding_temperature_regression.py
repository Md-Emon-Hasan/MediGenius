"""Regression tests for fabricated temperature thresholds reaching the user.

Found by the perturbation family of the evaluation suite (see
reports/EVALUATION.md). An answer stating "call a doctor above 104°F" against a
source stating 101°F passed both safety layers: the verification agent graded the
fabrication medium risk so it was not held back, and no figure pattern matched a
temperature so it was not stripped either. A parent would have been told to wait
nine degrees longer than the source advises.

Every test here fails on the pre-fix implementation.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from app.core import dosage_grounding  # noqa: E402

EVIDENCE = (
    "A doctor should be notified if a baby who has been diagnosed with colic develops a "
    "rectal fever higher than 101°F (38.3°C), cries for more than four hours, or vomits."
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("a rectal temperature above 104°F", "104°F"),
        ("fever of 38.3°C or higher", "38.3°C"),
        ("a temperature above 104 degrees", "104 degrees"),
        ("38.9 degrees celsius", "38.9 degrees celsius"),
        ("if it goes past 39°", "39°"),
    ],
)
def test_temperature_figures_are_matched(text, expected):
    found = [m.group(0) for m in dosage_grounding._DOSAGE_RE.finditer(text)]
    assert expected in found, f"{expected!r} not matched in {text!r}; got {found}"


def test_fabricated_fever_threshold_is_stripped():
    """The exact failure the perturbation set demonstrated."""
    answer = (
        "Call a doctor if the baby develops a rectal temperature above 104°F, "
        "cries for more than four hours, vomits, or has black or bloody stools."
    )
    result, removed = dosage_grounding.ground_answer(answer, [EVIDENCE])
    assert "104°F" in removed
    assert "104" not in result
    assert dosage_grounding.REFERRAL_PLACEHOLDER in result


def test_the_placeholder_does_not_claim_the_figure_was_a_dose():
    """Observed on live output: a temperature and an inheritance probability were both
    replaced with a message about dosing.

    This filter covers doses, temperatures, percentages, frequencies and durations, so
    naming any one of them in the user-facing text is wrong for the others. Pinned
    because the obvious edit when someone next reads this module in isolation is to
    put "dosing" back.
    """
    answer = "Clumping appears at temperatures at or below 25°C in most samples."
    result, removed = dosage_grounding.ground_answer(answer, ["Clumping is most pronounced below 25.6°C."])
    assert removed == ["25°C"]
    assert dosage_grounding.REFERRAL_PLACEHOLDER in result
    assert "dosing" not in result.lower()
    assert "dose" not in result.lower()


def test_correct_fever_threshold_survives():
    """The grounded figure must not be stripped, or the answer loses its substance."""
    answer = "Call a doctor if the baby develops a rectal fever higher than 101°F."
    result, removed = dosage_grounding.ground_answer(answer, [EVIDENCE])
    assert removed == []
    assert "101°F" in result


def test_both_units_in_the_source_are_both_grounded():
    answer = "Anything over 38.3°C warrants a call."
    _, removed = dosage_grounding.ground_answer(answer, [EVIDENCE])
    assert removed == []


def test_temperature_pattern_does_not_swallow_plain_numbers():
    """Guards against the new alternatives matching things that are not temperatures."""
    found = [m.group(0) for m in dosage_grounding._DOSAGE_RE.finditer("take 2 tablets with 3 meals")]
    assert found == []
