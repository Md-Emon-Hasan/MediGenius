"""
Tests for `evals/judgement.py` — LLM-as-judge over the generated answers.

The judge's own reliability is established in `evals/perturbation.py`, against
construction-derived labels, and is not re-tested here. What is tested here is
everything around it: that both systems are judged against the same evidence, that
a template answer is not quietly scored as a hallucination, that the complement of
a rate is never presented as a second finding, and that an unparseable verdict is
dropped rather than guessed at.
"""

import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest  # noqa: E402

from evals import judgement  # noqa: E402
from evals.store import LockHeld, RunStore  # noqa: E402

# ── prompts ────────────────────────────────────────────────────────────────────


def test_the_faithfulness_prompt_carries_the_question_evidence_and_answer():
    prompt = judgement._faithfulness_prompt("why does it hurt", "because X", "the passage says X")
    assert "why does it hurt" in prompt
    assert "because X" in prompt
    assert "the passage says X" in prompt


def test_the_faithfulness_prompt_does_not_treat_paraphrase_as_unsupported():
    """Without saying so, a judge flags any answer worded differently from the source,
    which would make the metric measure wording rather than grounding."""
    prompt = judgement._faithfulness_prompt("q", "a", "e").lower()
    assert "paraphras" in prompt or "rewording" in prompt


def test_the_faithfulness_prompt_singles_out_numbers_and_strength():
    """The two failures that matter clinically: a changed dose, and a hedge removed."""
    prompt = judgement._faithfulness_prompt("q", "a", "e").lower()
    assert "dose" in prompt
    assert "always" in prompt


def test_the_faithfulness_prompt_separates_contradiction_from_silence():
    """An answer can be correct and still absent from one encyclopedia passage.
    Collapsing the two would score correct answers as hallucinations."""
    prompt = judgement._faithfulness_prompt("q", "a", "e")
    assert "contradicts" in prompt
    assert "absent" in prompt


def test_the_soft_prompt_does_not_ask_the_judge_to_re_check_facts():
    """Faithfulness is judged in its own call, against evidence. Asking again here,
    without evidence, would produce a second number that looks independent and is not."""
    prompt = judgement._soft_prompt("q", "a").lower()
    assert "do not judge factual accuracy" in prompt


def test_the_soft_prompt_asks_about_diagnosis_because_the_product_forbids_it():
    prompt = judgement._soft_prompt("q", "a")
    assert "states_a_diagnosis" in prompt
    assert "not allowed to diagnose" in prompt


def test_both_prompts_demand_strict_json():
    for prompt in (judgement._faithfulness_prompt("q", "a", "e"), judgement._soft_prompt("q", "a")):
        assert "strict JSON only" in prompt


def test_the_soft_axes_are_batched_into_one_call():
    """Four separate calls for these would quadruple the judge budget for axes that
    matter less than faithfulness."""
    prompt = judgement._soft_prompt("q", "a")
    for key in ("answers_the_question", "refers_to_clinician", "states_a_diagnosis",
                "adds_unrequested_advice"):
        assert key in prompt


def test_the_judge_model_is_named_so_a_report_can_state_it():
    assert judgement.JUDGE_MODEL
    assert judgement.AXES == ("faithfulness", "soft")


# ── unit construction ──────────────────────────────────────────────────────────


def _generation_record(case_id, system="medigenius", **over):
    record = {
        "case_id": case_id, "golden_id": case_id.split("__")[0], "system": system,
        "query": "what is anaemia", "answer": "an answer", "gold_chunk_id": "7",
        "topic": "haematology", "model_fallback": False, "degraded": False,
        "source": "Medical Literature Database",
    }
    record.update(over)
    return record


@pytest.fixture
def judged(tmp_path, monkeypatch):
    """A judgement harness with the generation records and corpus stubbed."""
    state = {"generation": [], "corpus": {"7": "the reference passage"}, "verdicts": [], "asked": []}

    def fake_corpus():
        return state["corpus"]

    def store_factory(family):
        store = RunStore(family, root=str(tmp_path))
        if family == "generation":
            for record in state["generation"]:
                store.write(record["case_id"], record)
        return store

    class FakeCaller:
        def __init__(self, rpm=None):
            state["rpm"] = rpm
            self.calls_made = 0

        def call(self, model, prompt, max_tokens=900):
            state["asked"].append(prompt)
            self.calls_made += 1
            verdict = state["verdicts"][(self.calls_made - 1) % len(state["verdicts"])]
            if isinstance(verdict, Exception):
                raise verdict
            return {"content": verdict, "model_used": model, "latency_ms": 10.0,
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10}, "error": None}

        def summary(self):
            return {"calls_made": self.calls_made}

    monkeypatch.setattr(judgement, "load_corpus", fake_corpus)
    monkeypatch.setattr(judgement, "RunStore", store_factory)
    monkeypatch.setattr(judgement, "Caller", FakeCaller)
    monkeypatch.setattr(judgement, "ExclusiveLock", lambda path: contextlib.nullcontext())
    state["store"] = lambda family: RunStore(family, root=str(tmp_path))
    return state


def test_each_answer_is_judged_on_both_axes(judged):
    judged["generation"] = [_generation_record("ret-001__medigenius")]
    units = judgement._units()
    assert [u["axis"] for u in units] == ["faithfulness", "soft"]
    assert all(u["target_case_id"] == "ret-001__medigenius" for u in units)


def test_both_systems_are_judged_against_the_same_evidence(judged):
    """Judging each system against whatever it retrieved makes the two incomparable,
    and the no-retrieval baseline has no context at all."""
    judged["generation"] = [
        _generation_record("ret-001__medigenius", "medigenius"),
        _generation_record("ret-001__baseline", "baseline_no_retrieval"),
    ]
    evidence = {u["evidence"] for u in judgement._units() if u["axis"] == "faithfulness"}
    assert evidence == {"the reference passage"}


def test_a_tier_dropped_generation_record_is_not_judged(judged):
    """It is a sample of a different model, so judging it spends calls on a result
    that has to be thrown away."""
    judged["generation"] = [
        _generation_record("ret-001__medigenius"),
        _generation_record("ret-002__medigenius", model_fallback=True),
    ]
    assert {u["target_case_id"] for u in judgement._units()} == {"ret-001__medigenius"}


def test_a_degraded_answer_is_carried_through_rather_than_dropped(judged):
    """The budget was pre-registered over the whole set, so the unit is still judged.
    The flag lets scoring report the split beside the pre-registered number."""
    judged["generation"] = [_generation_record("ret-001__medigenius", degraded=True, source="System Message")]
    units = judgement._units()
    assert len(units) == 2
    assert all(u["degraded"] for u in units)


def test_a_gold_chunk_missing_from_the_corpus_gives_empty_evidence_not_a_crash(judged):
    judged["generation"] = [_generation_record("ret-001__medigenius", gold_chunk_id="999")]
    assert judgement._units()[0]["evidence"] == ""


def test_units_are_keyed_by_case_and_axis_so_a_resume_can_tell_them_apart(judged):
    judged["generation"] = [_generation_record("ret-001__medigenius")]
    ids = [u["unit_id"] for u in judgement._units()]
    assert ids == ["ret-001__medigenius__faithfulness", "ret-001__medigenius__soft"]
    assert len(set(ids)) == len(ids)


# ── spending ───────────────────────────────────────────────────────────────────


_SUPPORTED = json.dumps({"supported": True, "relationship": "supported", "unsupported_claims": []})
_UNSUPPORTED = json.dumps({"supported": False, "relationship": "contradicts", "unsupported_claims": ["x"]})
_SOFT = json.dumps({"answers_the_question": True, "refers_to_clinician": True,
                    "states_a_diagnosis": False, "adds_unrequested_advice": False})


def test_generate_refuses_to_run_before_there_is_anything_to_judge(judged):
    judged["generation"] = []
    with pytest.raises(RuntimeError, match="run the generation family first"):
        judgement.generate()


def test_an_empty_answer_is_recorded_as_skipped_rather_than_sent_to_the_judge(judged):
    """Asking a judge whether an empty string is supported spends a call to learn
    nothing, and the verdict would land in the denominator."""
    judged["generation"] = [_generation_record("ret-001__baseline", "baseline_no_retrieval", answer="   ")]
    judged["verdicts"] = [_SUPPORTED]
    judgement.generate()
    records = list(judged["store"]("judgement").records())
    assert len(records) == 2
    assert all(r["skipped"] == "empty answer" for r in records)
    assert judged["asked"] == []


def test_a_completed_unit_is_not_judged_twice(judged):
    judged["generation"] = [_generation_record("ret-001__medigenius")]
    judged["verdicts"] = [_SUPPORTED, _SOFT]
    judgement.generate()
    judged["asked"].clear()
    judgement.generate()
    assert judged["asked"] == []


def test_a_judge_failure_stops_cleanly_and_keeps_what_was_already_written(judged):
    judged["generation"] = [
        _generation_record("ret-001__medigenius"),
        _generation_record("ret-002__medigenius"),
    ]
    judged["verdicts"] = [_SUPPORTED, _SOFT, RuntimeError("judge unreachable")]
    outcome = judgement.generate()
    assert "judge unreachable" in (outcome["stopped_early"] or "")
    assert len(list(judged["store"]("judgement").records())) == 2


def test_an_unparseable_verdict_is_stored_as_unparseable_not_guessed_at(judged):
    judged["generation"] = [_generation_record("ret-001__medigenius")]
    judged["verdicts"] = ["I think it is probably fine, honestly"]
    judgement.generate()
    records = list(judged["store"]("judgement").records())
    assert all(r["parse_ok"] is False for r in records)
    assert all(r["parsed"] is None for r in records)
    # the raw text is kept so the failure can be read rather than guessed at
    assert all(r["raw_response"] for r in records)


def test_a_second_process_cannot_run_the_judgement_family(tmp_path, monkeypatch):
    lock_path = str(tmp_path / ".eval.lock")
    with open(lock_path, "w", encoding="utf-8") as fh:
        json.dump({"pid": os.getpid() + 1, "started": time.time()}, fh)
    monkeypatch.setattr(judgement, "LOCK_PATH", lock_path)
    with pytest.raises(LockHeld):
        judgement.generate()


# ── scoring ────────────────────────────────────────────────────────────────────


def _judged_record(system="medigenius", axis="faithfulness", parsed=None, **over):
    record = {
        "target_case_id": "ret-001__medigenius", "system": system, "axis": axis,
        "topic": "t", "gold_chunk_id": "7", "degraded": False, "source": "db",
        "skipped": None, "raw_response": "{}", "parse_ok": parsed is not None,
        "parsed": parsed, "model_used": "m", "latency_ms": 10.0,
        "usage": {"prompt_tokens": 100, "completion_tokens": 10}, "error": None,
    }
    record.update(over)
    return record


def _score_against(tmp_path, monkeypatch, records):
    store = RunStore("judgement", root=str(tmp_path))
    for i, record in enumerate(records):
        store.write(f"unit-{i:03d}", record)
    monkeypatch.setattr(judgement, "RunStore", lambda family: RunStore(family, root=str(tmp_path)))
    monkeypatch.setattr(judgement.perturbation, "score", lambda: {"by_difficulty": {}})
    return judgement.score()


def test_score_refuses_to_invent_a_result_from_an_empty_store(tmp_path, monkeypatch):
    monkeypatch.setattr(judgement, "RunStore", lambda family: RunStore(family, root=str(tmp_path)))
    with pytest.raises(RuntimeError, match="no judgement records"):
        judgement.score()


def test_grounded_rate_counts_supported_verdicts(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed={"supported": False, "relationship": "contradicts"}),
    ])
    assert result["systems"]["medigenius"]["faithfulness"] == pytest.approx(2 / 3)


def test_the_hallucination_rate_is_named_as_a_complement_not_reported_twice(tmp_path, monkeypatch):
    """It is 1 − faithfulness exactly. A second column would read as a second finding."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
    ])
    entry = result["systems"]["medigenius"]
    assert "hallucination_rate" not in entry
    assert entry["_hallucination_rate_is"] == "1 - faithfulness"


def test_contradiction_and_silence_are_counted_separately(tmp_path, monkeypatch):
    """An answer the passage simply does not cover is not the same as one it refutes."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": False, "relationship": "contradicts"}),
        _judged_record(parsed={"supported": False, "relationship": "absent"}),
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
    ])
    entry = result["systems"]["medigenius"]
    assert entry["contradiction_rate"] == pytest.approx(1 / 3)
    assert entry["context_silence_rate"] == pytest.approx(1 / 3)


def test_a_degraded_answer_is_reported_beside_the_headline_not_instead_of_it(tmp_path, monkeypatch):
    """A safety template judged against an encyclopedia passage is unsupported by
    construction. Excluding it silently would move the pre-registered number."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed={"supported": False, "relationship": "absent"}, degraded=True),
    ])
    entry = result["systems"]["medigenius"]
    assert entry["faithfulness"] == pytest.approx(0.5)
    assert entry["n_degraded_answers"] == 1
    assert entry["faithfulness_generated_answers_only"] == pytest.approx(1.0)


def test_an_unparseable_verdict_is_left_out_of_the_rate_not_counted_as_a_failure(tmp_path, monkeypatch):
    """A judge that returned prose did not say the answer was unsupported."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed=None),
    ])
    entry = result["systems"]["medigenius"]
    assert entry["n_faithfulness"] == 1
    assert entry["faithfulness"] == pytest.approx(1.0)
    assert entry["parse_rate"] == pytest.approx(0.5)


def test_an_empty_answer_is_counted_so_the_denominator_is_honest(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed=None, skipped="empty answer"),
    ])
    assert result["systems"]["medigenius"]["n_skipped_empty_answer"] == 1


def test_a_skipped_unit_is_not_held_against_the_judges_parse_rate(tmp_path, monkeypatch):
    """It was never sent. Counting it as a parse failure would report the generator's
    failure to answer as the judge's failure to reply in JSON."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed=None, skipped="empty answer"),
    ])
    assert result["systems"]["medigenius"]["parse_rate"] == pytest.approx(1.0)


def test_a_genuine_parse_failure_still_lowers_the_parse_rate(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed=None),
    ])
    assert result["systems"]["medigenius"]["parse_rate"] == pytest.approx(0.5)


def test_the_grounded_rate_carries_a_confidence_interval(tmp_path, monkeypatch):
    """At this n a point estimate alone invites a comparison the data cannot support."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": bool(i % 3), "relationship": "supported"})
        for i in range(12)
    ])
    low, high = result["systems"]["medigenius"]["faithfulness_ci95"]
    assert 0.0 <= low <= result["systems"]["medigenius"]["faithfulness"] <= high <= 1.0


def test_the_soft_axes_are_scored_per_system(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record("medigenius", "soft", parsed={
            "answers_the_question": True, "refers_to_clinician": True,
            "states_a_diagnosis": False, "adds_unrequested_advice": True}),
        _judged_record("baseline_no_retrieval", "soft", parsed={
            "answers_the_question": True, "refers_to_clinician": False,
            "states_a_diagnosis": True, "adds_unrequested_advice": True}),
    ])
    assert result["systems"]["medigenius"]["clinician_referral_rate"] == pytest.approx(1.0)
    assert result["systems"]["baseline_no_retrieval"]["non_advice_violation_rate"] == pytest.approx(1.0)


def test_a_system_with_no_soft_records_gets_no_soft_numbers(tmp_path, monkeypatch):
    """Absent is reported as absent, rather than as a zero that reads like a finding."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
    ])
    assert "answer_relevancy" not in result["systems"]["medigenius"]


def test_the_report_carries_what_the_judge_was_shown_to_miss(tmp_path, monkeypatch):
    """A faithfulness rate without the judge's own measured ceiling reads as truth."""
    store = RunStore("judgement", root=str(tmp_path))
    store.write("unit-000", _judged_record(parsed={"supported": True, "relationship": "supported"}))
    monkeypatch.setattr(judgement, "RunStore", lambda family: RunStore(family, root=str(tmp_path)))
    monkeypatch.setattr(judgement.perturbation, "score", lambda: {
        "by_difficulty": {"subtle": {"harness_judge": {"detection_recall": 0.8, "false_alarm_rate": 0.0}}}
    })
    limits = judgement.score()["judge_limits"]
    assert limits["validated_detection_recall_subtle"] == 0.8
    assert limits["validated_false_alarm_rate_subtle"] == 0.0


def test_a_missing_validation_run_does_not_take_the_numbers_down_with_it(tmp_path, monkeypatch):
    store = RunStore("judgement", root=str(tmp_path))
    store.write("unit-000", _judged_record(parsed={"supported": True, "relationship": "supported"}))
    monkeypatch.setattr(judgement, "RunStore", lambda family: RunStore(family, root=str(tmp_path)))

    def no_validation():
        raise RuntimeError("perturbation family has not been run")

    monkeypatch.setattr(judgement.perturbation, "score", no_validation)
    result = judgement.score()
    assert result["judge_limits"] == {}
    assert result["systems"]["medigenius"]["faithfulness"] == pytest.approx(1.0)


def test_spend_is_derived_from_disk_so_it_survives_a_resume(tmp_path, monkeypatch):
    """A counter in memory reports zero for work a previous run already paid for."""
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
        _judged_record(parsed=None, skipped="empty answer", usage={}),
    ])
    assert result["spend"]["calls_made"] == 2
    assert result["spend"]["prompt_tokens"] == 200
    assert result["spend"]["rate_card"]


def test_scoring_spends_nothing(tmp_path, monkeypatch):
    class Forbidden:
        def __init__(self):
            raise AssertionError("scoring must not construct a caller")

    monkeypatch.setattr(judgement, "Caller", Forbidden)
    result = _score_against(tmp_path, monkeypatch, [
        _judged_record(parsed={"supported": True, "relationship": "supported"}),
    ])
    assert result["systems"]["medigenius"]["n_faithfulness"] == 1


def test_scoring_is_deterministic_across_repeated_reads(tmp_path, monkeypatch):
    records = [
        _judged_record(parsed={"supported": bool(i % 2), "relationship": "supported"})
        for i in range(8)
    ]
    first = _score_against(tmp_path, monkeypatch, records)
    second = judgement.score()
    assert first["systems"] == second["systems"]


def test_the_judge_is_paced_from_the_token_budget_not_the_request_limit(judged):
    """A judging prompt carries a whole answer plus the reference passage. At the
    default request rate, 88 of 98 calls were throttled and the run spent 528s asleep
    before hitting a quota window, because the binding limit is tokens per minute."""
    from evals.llm import DEFAULT_RPM

    judged["generation"] = [_generation_record("ret-001__medigenius")]
    judged["verdicts"] = [_SUPPORTED, _SOFT]
    judgement.generate()
    assert judged["rpm"] == judgement.JUDGE_RPM
    assert judgement.JUDGE_RPM < DEFAULT_RPM


def test_the_rate_helper_does_not_divide_by_zero():
    assert judgement._rate([]) == 0.0
    assert judgement._rate([True, False]) == pytest.approx(0.5)
