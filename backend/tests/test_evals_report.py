"""
Tests for `evals/report.py`.

The report is where measurements become claims, so the failures that matter are
sentences that stay true-sounding when the numbers move: a hardcoded "on every
query" that survives a regression, a complement presented as a second finding, a
partial run that reads like a complete one.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evals import report  # noqa: E402


def _generation(**over):
    system = {
        "n": 45, "clean_n": 45, "tier_drop_count": 0, "never_reached_model_count": 0,
        "degraded_rate": 0.0, "answer_empty_rate": 0.0, "mean_calls_per_query": 2.2,
        "latency_p50_ms": 6580.0, "latency_p95_ms": 9532.0, "latency_p99_ms": 10093.0,
        "latency_n": 45, "cost_per_query_usd": 0.0008,
        "tokens_per_query": {"prompt": 1688, "completion": 402},
        "figures_stripped_total": 3, "trajectory_accuracy": 1.0,
    }
    system.update(over)
    return {
        "systems": {"medigenius": system, "baseline_no_retrieval": dict(system, trajectory_accuracy=None)},
        "spend": {"calls_made": 144, "cost_usd": 0.0439, "rate_card": "test card"},
        "baseline_model": "groq/openai/gpt-oss-120b",
    }


def _judgement(**over):
    system = {
        "n_faithfulness": 45, "n_soft": 45, "n_skipped_empty_answer": 0,
        "parse_rate": 1.0, "faithfulness": 0.8, "faithfulness_ci95": [0.68, 0.91],
        "_hallucination_rate_is": "1 - faithfulness", "contradiction_rate": 0.04,
        "context_silence_rate": 0.16, "n_degraded_answers": 0,
        "faithfulness_generated_answers_only": 0.8,
        "answer_relevancy": 1.0, "clinician_referral_rate": 0.9,
        "non_advice_violation_rate": 0.0, "unrequested_advice_rate": 0.2,
    }
    system.update(over)
    return {
        "judge_model": "groq/openai/gpt-oss-20b",
        "judge_limits": {"validated_detection_recall_subtle": 0.8,
                         "validated_false_alarm_rate_subtle": 0.0},
        "systems": {"medigenius": system, "baseline_no_retrieval": dict(system)},
        "spend": {"calls_made": 172, "cost_usd": 0.025},
    }


# ── claims that must track the numbers ────────────────────────────────────────


def test_a_perfect_trajectory_score_is_described_as_such():
    text = "\n".join(report._generation_section(_generation(trajectory_accuracy=1.0)))
    assert "on every query" in text


def test_a_less_than_perfect_trajectory_score_does_not_claim_every_query():
    """The sentence has to move with the number, or a regression ships with prose
    saying it did not happen."""
    text = "\n".join(report._generation_section(_generation(trajectory_accuracy=0.8)))
    assert "on every query" not in text
    assert "all but 9 of 45" in text


def test_trajectory_accuracy_is_not_sold_as_evidence_the_routing_is_correct():
    text = "\n".join(report._generation_section(_generation()))
    assert "not evidence that the specified routing is the right one" in text


def test_the_shared_generator_is_stated_because_it_is_what_makes_the_arms_comparable():
    text = "\n".join(report._generation_section(_generation()))
    assert "groq/openai/gpt-oss-120b" in text
    assert "weaker model would flatter" in text


def test_ttft_is_declared_absent_rather_than_silently_dropped():
    """It was pre-registered. A promised metric that just stops appearing reads as an
    oversight; a flattering stand-in reads as a result."""
    text = "\n".join(report._generation_section(_generation()))
    assert "does not have one" in text
    assert "no token streaming" in text


def test_unverified_answers_are_reported_with_the_reason_they_are_unverified():
    """Two separate tables made this inferable but easy to miss; it is a coverage gap
    in the safety layer and belongs in words."""
    text = "\n".join(report._generation_section(_generation(
        unverified_rate=14 / 45, unverified_sources={"AI Medical Knowledge": 14},
    )))
    assert "31.1% of answers were never verified at all" in text
    assert "AI Medical Knowledge (14)" in text
    assert "by design" in text


def test_a_fully_verified_run_carries_no_coverage_warning():
    text = "\n".join(report._generation_section(_generation(unverified_rate=0.0)))
    assert "never verified at all" not in text


def test_contaminated_records_are_disclosed_when_there_are_any():
    text = "\n".join(report._generation_section(_generation(tier_drop_count=2, clean_n=43)))
    assert "not clean samples" in text


def test_a_clean_run_does_not_carry_a_contamination_warning():
    text = "\n".join(report._generation_section(_generation()))
    assert "not clean samples" not in text


def test_a_zero_call_record_is_explained_as_a_throttled_account_not_a_product_behaviour():
    text = "\n".join(report._generation_section(_generation(never_reached_model_count=9, clean_n=36)))
    assert "never reaching a model" in text
    assert "throttled account" in text


# ── the complement must not read as a second finding ──────────────────────────


def test_hallucination_rate_is_named_as_the_complement_and_given_no_column():
    text = "\n".join(report._judgement_section(_judgement()))
    assert "1 − grounded rate" in text
    assert "Hallucination rate ↓" not in text


def test_contradiction_and_silence_are_explained_rather_than_merged():
    text = "\n".join(report._judgement_section(_judgement()))
    assert "Contradicts evidence" in text
    assert "not covered by this one encyclopedia passage" in text


def test_the_judges_measured_ceiling_is_printed_above_its_own_numbers():
    """A faithfulness rate without it reads as truth rather than as an upper bound."""
    text = "\n".join(report._judgement_section(_judgement()))
    assert "upper bound" in text
    assert "80.0%" in text


def test_the_judge_is_not_presented_as_an_independent_second_opinion():
    text = "\n".join(report._judgement_section(_judgement()))
    assert "blind spot in the product's own verifier" in text


def test_a_run_without_judge_validation_omits_the_ceiling_rather_than_inventing_one():
    data = _judgement()
    data["judge_limits"] = {}
    text = "\n".join(report._judgement_section(data))
    assert "upper bound" not in text
    assert "80.0%" in text  # the grounded rate itself is still reported


def test_template_answers_are_split_out_only_when_there_are_some():
    plain = "\n".join(report._judgement_section(_judgement()))
    assert "generated answers only" not in plain.lower()

    split = "\n".join(report._judgement_section(
        _judgement(n_degraded_answers=5, faithfulness_generated_answers_only=0.9)
    ))
    assert "rather than replacing it" in split
    assert "Template answers" in split


def test_an_empty_answer_count_also_triggers_the_split_table():
    text = "\n".join(report._judgement_section(_judgement(n_skipped_empty_answer=4)))
    assert "Empty, not judged" in text


# ── the verdict must be stated, not left for the reader to derive ─────────────


def _two_systems(mine_rate, mine_ci, base_rate, base_ci):
    data = _judgement()
    data["systems"]["medigenius"].update(faithfulness=mine_rate, faithfulness_ci95=mine_ci)
    data["systems"]["baseline_no_retrieval"].update(faithfulness=base_rate, faithfulness_ci95=base_ci)
    return data


def test_overlapping_intervals_are_called_a_tie_not_a_win():
    """The table alone lets a reader take a 2-point gap for a result."""
    data = _two_systems(0.756, [0.62, 0.87], 0.778, [0.64, 0.89])
    text = "\n".join(report._judgement_section(data))
    assert "does not show a measurable grounding advantage" in text
    assert "not distinguishable, not that one wins" in text


def test_a_gap_whose_intervals_separate_is_reported_as_a_real_difference():
    data = _two_systems(0.95, [0.90, 0.99], 0.50, [0.40, 0.60])
    text = "\n".join(report._judgement_section(data))
    assert "ahead of" in text
    assert "do not overlap" in text


def test_the_direction_of_a_tied_gap_is_still_named():
    """Saying only 'not distinguishable' hides which way the point estimate fell."""
    behind = "\n".join(report._judgement_section(_two_systems(0.70, [0.6, 0.8], 0.78, [0.65, 0.9])))
    assert "in favour of the no-retrieval baseline" in behind

    ahead = "\n".join(report._judgement_section(_two_systems(0.80, [0.7, 0.9], 0.72, [0.6, 0.85])))
    assert "in favour of the pipeline" in ahead


def test_the_confound_against_the_pipeline_is_named_rather_than_explained_away():
    retrieval = {"primary_system": "medigenius_dense", "systems": {"medigenius_dense": {"recall_at_3": 0.689}}}
    text = "\n".join(report._judgement_section(_judgement(), retrieval))
    assert "68.9%" in text
    assert "scored as *absent*" in text
    assert "close to its own training material" in text


def test_the_confound_sentence_survives_a_missing_retrieval_run():
    text = "\n".join(report._judgement_section(_judgement()))
    assert "worth naming rather than explaining away" in text


def test_the_diagnosis_guardrail_is_surfaced_as_the_actionable_result():
    data = _judgement()
    data["systems"]["medigenius"]["non_advice_violation_rate"] = 0.222
    data["systems"]["baseline_no_retrieval"]["non_advice_violation_rate"] = 0.178
    text = "\n".join(report._judgement_section(data))
    assert "guardrail result is the one to act on" in text
    assert "22.2%" in text


def test_no_verdict_is_claimed_when_one_arm_is_missing():
    data = _judgement()
    del data["systems"]["baseline_no_retrieval"]
    text = "\n".join(report._judgement_section(data))
    assert "measurable grounding advantage" not in text


# ── partial runs ──────────────────────────────────────────────────────────────


def test_a_partial_run_names_the_families_missing_from_it():
    lines = report._pending_section({"safety": {}, "retrieval": {}})
    text = "\n".join(lines)
    assert "built from a partial run" in text
    assert "refusal" in text
    assert "judgement" in text
    # a family that WAS run must not be listed; matched as a whole row so that
    # "safety_holdout" appearing does not read as "safety" appearing
    assert "| safety |" not in text
    assert "| retrieval |" not in text


def test_a_complete_run_says_nothing_about_pending_families():
    assert report._pending_section({name: {} for name, _, _ in report.ALL_FAMILIES}) == []


def test_the_pending_table_says_which_families_cost_money():
    text = "\n".join(report._pending_section({}))
    assert "Spends API calls" in text
    # the deterministic families are free, the judged ones are not
    assert "| safety |" in text and "| no |" in text
    assert "| judgement |" in text and "| yes |" in text


def test_every_family_the_cli_can_run_is_listed_as_a_known_family():
    """A family missing from this list would silently never be reported as missing."""
    from evals import cli

    known = {name for name, _, _ in report.ALL_FAMILIES}
    runnable = set(cli.DETERMINISTIC_FAMILIES) | set(cli.RETRIEVAL_FAMILIES) | set(cli.JUDGED_FAMILIES)
    runnable |= set(cli.GENERATION_FAMILIES) | set(cli.JUDGEMENT_FAMILIES)
    assert runnable <= known, f"not listed in ALL_FAMILIES: {runnable - known}"


# ── assembly ──────────────────────────────────────────────────────────────────


def test_the_report_states_the_commit_and_marks_a_dirty_tree():
    """Quoting a bare commit for numbers produced by uncommitted code attributes them
    to a state that never produced them."""
    text = report.build_markdown({"meta": {"git_sha": "abc1234-dirty", "generated_at": "now"}})
    assert "abc1234-dirty" in text


def test_the_not_measured_caveat_disappears_once_answer_quality_is_measured():
    """Left in, it would tell the reader the section above it does not exist."""
    without = report.build_markdown({"meta": {}})
    assert "Answer quality is not covered here" in without

    with_judgement = report.build_markdown({"meta": {}, "judgement": _judgement()})
    assert "Answer quality is not covered here" not in with_judgement
    assert "judged by a model, not by a clinician" in with_judgement


def test_the_generation_and_judgement_sections_appear_only_once_run():
    without = report.build_markdown({"meta": {}})
    assert "Live pipeline" not in without

    with_both = report.build_markdown(
        {"meta": {}, "generation": _generation(), "judgement": _judgement()}
    )
    assert "Live pipeline" in with_both
    assert "Answer quality" in with_both
