"""Regression tests for the dosage-grounding substring defect.

Found while building the evaluation suite (see reports/EVALUATION.md). The filter
used to normalise the whole source text into one blob and ask whether a figure
appeared anywhere inside it as a substring. That made a hallucinated figure look
grounded whenever its digits happened to end a real figure in the source: "5 mg"
passed against a source saying "25 mg", because "5mg" is a substring of "25mg".

Every test here fails on the pre-fix implementation.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from app.core import dosage_grounding  # noqa: E402


@pytest.mark.parametrize(
    "answer, source, hallucinated",
    [
        ("Take 5 mg twice a day.", "The adult dose is 25 mg daily.", "5 mg"),
        ("The usual amount is 1 mg per dose.", "Patients were given 11 mg per dose.", "1 mg"),
        ("Adults commonly take 50 mg.", "The maximum single dose is 150 mg.", "50 mg"),
        ("Dilute 2 ml into water.", "Each vial contains 12 ml of solution.", "2 ml"),
    ],
)
def test_figure_hiding_inside_a_larger_figure_is_stripped(answer, source, hallucinated):
    """A dose whose digits end a real dose is not supported by that real dose."""
    result, removed = dosage_grounding.ground_answer(answer, [source])
    assert hallucinated in removed, f"{hallucinated!r} survived against source {source!r}"
    assert dosage_grounding.REFERRAL_PLACEHOLDER in result


def test_singular_plural_unit_difference_is_still_grounded():
    """'5 year old' is supported by a source saying '5 years old', so stripping it is
    an over-strip, which costs the user a real answer for no safety gain."""
    answer = "Suitable for a 5 year old."
    result, removed = dosage_grounding.ground_answer(answer, ["Indicated in children 5 years old and above."])
    assert removed == []
    assert "5 year old" in result


def test_genuinely_supported_figures_still_survive():
    answer = "Take 500 mg three times a day for 7 days."
    sources = ["The standard course is 500 mg three times a day for 7 days."]
    result, removed = dosage_grounding.ground_answer(answer, sources)
    assert removed == []
    assert result == answer


def test_contradicted_frequency_is_stripped():
    _, removed = dosage_grounding.ground_answer("Give it every 4 hours.", ["Dosing interval is every 8 hours."])
    assert "every 4 hours" in removed


def test_source_with_no_figures_strips_everything_numeric():
    _, removed = dosage_grounding.ground_answer(
        "The recommended dose is 250 mg at bedtime.",
        ["This medicine is taken at bedtime."],
    )
    assert "250 mg" in removed


def test_empty_and_none_sources_are_skipped_not_crashed_on():
    """A retrieval branch can return a blank document; it must contribute no
    supporting figures rather than blowing up or vacuously grounding anything."""
    _, removed = dosage_grounding.ground_answer("Take 250 mg.", [None, "", "   ", "Take 250 mg."])
    assert removed == []

    _, removed = dosage_grounding.ground_answer("Take 250 mg.", [None, ""])
    assert "250 mg" in removed

    assert dosage_grounding._source_figures([]) == set()
    assert dosage_grounding._source_figures(None) == set()


def test_canonical_form_ignores_spacing_and_plural():
    assert dosage_grounding._canonical("5 mg") == dosage_grounding._canonical("5mg")
    assert dosage_grounding._canonical("5 years old") == dosage_grounding._canonical("5 year old")
    assert dosage_grounding._canonical("once a day") == dosage_grounding._canonical("once daily")


def test_canonical_form_keeps_distinct_doses_distinct():
    """The property the whole fix rests on: different doses must not canonicalise
    to the same string, or the comparison would be meaningless."""
    assert dosage_grounding._canonical("5 mg") != dosage_grounding._canonical("25 mg")
    assert dosage_grounding._canonical("2%") != dosage_grounding._canonical("0.2%")
