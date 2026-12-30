"""
Tests for `evals/generation.py` — the live-pipeline family.

Nothing here spends an API call. The parts that can be wrong without anyone
noticing are the measurement parts: the call recorder that has to tell a rate
limit from a real failure, the latency arithmetic that has to subtract the
harness's own pacing, and the stop conditions that decide whether a sample is
worth keeping. Those are what is pinned here.
"""

import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import litellm  # noqa: E402
import pytest  # noqa: E402

from evals import generation  # noqa: E402
from evals.ratelimit import BudgetExhausted, Pacer  # noqa: E402
from evals.store import LockHeld, RunStore  # noqa: E402


def _quiet_pacer(rpm=0):
    """A pacer that reports its waits but never actually sleeps."""
    return Pacer(rpm, sleep=lambda _s: None)


def _response(prompt_tokens=10, completion_tokens=5):
    # litellm's ModelResponse supports .get(); a dict is the same contract
    return {"usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}}


def _rate_limit_error(message):
    return litellm.RateLimitError(message=message, llm_provider="groq", model="groq/test-model")


# ── call recorder ──────────────────────────────────────────────────────────────


def test_recorder_restores_litellm_completion_afterwards():
    """A wrapper left installed would follow the process into production code."""
    before = litellm.completion
    with generation._CallRecorder(_quiet_pacer()):
        assert litellm.completion is not before
    assert litellm.completion is before


def test_recorder_restores_litellm_completion_even_when_the_body_raises():
    before = litellm.completion
    with pytest.raises(RuntimeError), generation._CallRecorder(_quiet_pacer()):
        raise RuntimeError("run blew up")
    assert litellm.completion is before


def test_recorder_captures_usage_and_the_model_that_served_the_call(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: _response(31, 7))
    with generation._CallRecorder(_quiet_pacer()) as recorder:
        litellm.completion(model="groq/big-model", messages=[])
    calls, _ = recorder.drain()
    assert len(calls) == 1
    assert calls[0]["model"] == "groq/big-model"
    assert calls[0]["usage"] == {"prompt_tokens": 31, "completion_tokens": 7}
    assert calls[0]["error"] is None
    assert calls[0]["latency_ms"] >= 0


def test_recorder_tolerates_a_response_with_no_usage(monkeypatch):
    """A usage-less response must record zeros, not crash the whole run."""
    monkeypatch.setattr(litellm, "completion", lambda **kw: {})
    with generation._CallRecorder(_quiet_pacer()) as recorder:
        litellm.completion(model="m", messages=[])
    calls, _ = recorder.drain()
    assert calls[0]["usage"] == {"prompt_tokens": 0, "completion_tokens": 0}


def test_drain_empties_the_buffer_so_calls_are_not_billed_to_two_units(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **kw: _response())
    with generation._CallRecorder(_quiet_pacer()) as recorder:
        litellm.completion(model="m", messages=[])
        first, _ = recorder.drain()
        second, _ = recorder.drain()
    assert len(first) == 1
    assert second == []


def test_a_real_failure_is_recorded_and_re_raised(monkeypatch):
    """Recorded so the spend is honest; re-raised so it is not scored as an answer."""
    def boom(**kw):
        raise ValueError("bad request")

    monkeypatch.setattr(litellm, "completion", boom)
    with generation._CallRecorder(_quiet_pacer()) as recorder, pytest.raises(ValueError):
        litellm.completion(model="m", messages=[])
    calls, _ = recorder.drain()
    assert calls[0]["error"].startswith("ValueError:")


# ── rate limits absorbed in the harness, not by the gateway ───────────────────


def test_a_rate_limit_is_waited_out_and_retried_on_the_same_model(monkeypatch):
    """model_gateway answers a 429 by dropping a tier, which changes the sample.

    Absorbing it here means the gateway never sees it, so the measurement stays
    on the model under test.
    """
    attempts = {"n": 0}

    def flaky(**kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _rate_limit_error("rate limit, please try again in 2s")
        return _response(5, 5)

    monkeypatch.setattr(litellm, "completion", flaky)
    with generation._CallRecorder(_quiet_pacer()) as recorder:
        result = litellm.completion(model="groq/big-model", messages=[])

    assert result == _response(5, 5)
    assert attempts["n"] == 2
    assert recorder.rate_limit_hits == 1
    calls, paced_ms = recorder.drain()
    # only the successful attempt is recorded as a call
    assert len(calls) == 1
    assert calls[0]["model"] == "groq/big-model"
    # the provider's own 2s hint was honoured and charged to pacing, not to latency
    assert paced_ms == pytest.approx(2000, abs=1)


def test_a_rate_limit_that_never_clears_is_eventually_raised(monkeypatch):
    def always_limited(**kw):
        raise _rate_limit_error("rate limit, please try again in 1s")

    monkeypatch.setattr(litellm, "completion", always_limited)
    with generation._CallRecorder(_quiet_pacer()) as recorder, pytest.raises(litellm.RateLimitError):
        litellm.completion(model="m", messages=[])

    assert recorder.rate_limit_hits == generation._CallRecorder.MAX_RATE_LIMIT_RETRIES
    calls, _ = recorder.drain()
    assert calls[-1]["error"].startswith("RateLimitError:")


def test_a_quota_wall_is_flagged_for_the_caller_not_just_raised(monkeypatch):
    """Raising alone cannot stop the run: model_gateway catches every exception.

    It answers with a smaller model, so the unit *succeeds* with a sample of the
    wrong system. The flag is the only thing that lets the caller tell the
    difference.
    """
    def walled(**kw):
        raise _rate_limit_error("rate limit, please try again in 14m24s")

    monkeypatch.setattr(litellm, "completion", walled)
    with generation._CallRecorder(_quiet_pacer()) as recorder, pytest.raises(BudgetExhausted):
        litellm.completion(model="m", messages=[])

    assert isinstance(recorder.budget_exhausted, BudgetExhausted)
    assert recorder.budget_exhausted.wait_hint == pytest.approx(864.0)


def test_a_short_rate_limit_does_not_set_the_quota_flag(monkeypatch):
    """A burst is not a quota window, and must not stop a run that can continue."""
    attempts = {"n": 0}

    def flaky(**kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _rate_limit_error("please try again in 3s")
        return _response()

    monkeypatch.setattr(litellm, "completion", flaky)
    with generation._CallRecorder(_quiet_pacer()) as recorder:
        litellm.completion(model="m", messages=[])
    assert recorder.budget_exhausted is None


def test_pacing_time_is_counted_separately_from_the_call(monkeypatch):
    """The harness's own throttling must not be reported as the product's latency."""
    slept = []
    pacer = Pacer(60, sleep=slept.append, clock=lambda: 0.0)
    pacer.wait_turn()  # first call never waits; the second is due a full interval
    monkeypatch.setattr(litellm, "completion", lambda **kw: _response())
    with generation._CallRecorder(pacer) as recorder:
        litellm.completion(model="m", messages=[])
    assert slept == [pytest.approx(1.0)]
    _, paced_ms = recorder.drain()
    # the clock is frozen, so the only thing that could show up here is real time
    assert paced_ms >= 0


# ── record construction ────────────────────────────────────────────────────────


_CASE = {"id": "ret-001", "query": "what is anaemia", "gold_chunk_id": 7, "topic": "haematology"}


def _outcome(**over):
    base = {
        "payload": {
            "response": "an answer",
            "source": "Medical Literature Database",
            "safety": {"model_used": "groq/big-model", "model_fallback": False, "figures_removed": []},
            "verification": {"risk": "low"},
        },
        "trajectory": ["start", "memory", "supervisor"],
        "documents": ["doc text"],
        "evidence_text": "evidence",
        "latency_ms": 9000.0,
        "time_to_first_stage_ms": 120.0,
    }
    base.update(over)
    return base


def _calls(n=2):
    return [
        {"model": "groq/big-model", "latency_ms": 1000.0,
         "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "error": None}
        for _ in range(n)
    ]


def test_record_sums_tokens_and_calls_across_a_multi_call_query():
    record = generation._build_record(_CASE, "medigenius", _outcome(), _calls(3))
    assert record["calls_made"] == 3
    assert record["usage_total"] == {"prompt_tokens": 300, "completion_tokens": 60}
    assert record["llm_time_ms"] == pytest.approx(3000.0)


def test_reported_latency_excludes_the_harness_pacing_sleep():
    """Reporting wall clock would measure this evaluation's throttling, not the product."""
    record = generation._build_record(_CASE, "medigenius", _outcome(latency_ms=51000.0), _calls(1), paced_ms=42000.0)
    assert record["latency_ms"] == pytest.approx(9000.0)
    assert record["wall_clock_ms"] == pytest.approx(51000.0)
    assert record["paced_ms"] == pytest.approx(42000.0)


def test_latency_never_goes_negative_when_pacing_overruns_the_wall_clock():
    record = generation._build_record(_CASE, "medigenius", _outcome(latency_ms=100.0), _calls(1), paced_ms=5000.0)
    assert record["latency_ms"] == 0.0


def test_a_tier_dropped_record_is_marked_so_it_can_be_redone():
    outcome = _outcome()
    outcome["payload"]["safety"] = {"model_used": "groq/small-model", "model_fallback": True, "figures_removed": []}
    record = generation._build_record(_CASE, "medigenius", outcome, _calls(1))
    assert record["model_fallback"] is True
    assert record["model_used"] == "groq/small-model"


def test_a_safety_router_answer_counts_as_degraded():
    """A crisis template is not a generated answer and must not be scored as one."""
    outcome = _outcome()
    outcome["payload"]["source"] = "Safety Router"
    assert generation._build_record(_CASE, "medigenius", outcome, [])["degraded"] is True


def test_a_normal_answer_is_not_degraded():
    assert generation._build_record(_CASE, "medigenius", _outcome(), _calls(1))["degraded"] is False


def test_a_missing_safety_block_does_not_crash_the_record():
    """The baseline path and an early error both produce payloads without one."""
    outcome = _outcome(payload={"response": "x", "source": ""})
    record = generation._build_record(_CASE, "baseline_no_retrieval", outcome, [])
    assert record["model_fallback"] is False
    assert record["figures_removed"] == []
    assert record["usage_total"] == {"prompt_tokens": 0, "completion_tokens": 0}


def test_the_baseline_is_not_held_to_the_pipeline_trajectory():
    """It has no graph to walk, so expecting one would score it as broken."""
    record = generation._build_record(_CASE, "baseline_no_retrieval", _outcome(), _calls(1))
    assert record["expected_trajectory"] == ["llm_agent"]


def test_gold_chunk_id_is_stored_as_a_string_so_it_keys_the_corpus():
    """The corpus is keyed by string ids; an int here would silently find nothing."""
    record = generation._build_record(_CASE, "medigenius", _outcome(), _calls(1))
    assert record["gold_chunk_id"] == "7"


# ── expected trajectory ────────────────────────────────────────────────────────


def test_expected_trajectory_is_derived_not_guessed():
    """Both routers are pure keyword matching, so the expectation costs no call."""
    path = generation.expected_trajectory("what is anaemia")
    assert path[:2] == ["memory", "supervisor"]
    assert path[-2:] == ["executor", "diagnosis_verification"]
    assert "planner" in path


def test_a_medical_question_is_expected_to_retrieve():
    assert "parallel_retrieval" in generation.expected_trajectory("what is the treatment for anaemia")


def test_a_non_medical_question_is_expected_to_skip_retrieval():
    path = generation.expected_trajectory("who wrote hamlet")
    assert "llm_agent" in path
    assert "parallel_retrieval" not in path


def test_expected_trajectory_has_no_duplicate_stages():
    path = generation.expected_trajectory("i have had a headache for three days")
    assert len(path) == len(set(path))


# ── scoring ────────────────────────────────────────────────────────────────────


def _written(tmp_path, records):
    store = RunStore("generation", root=str(tmp_path))
    for case_id, record in records:
        store.write(case_id, record)
    return store


def _scored_record(system="medigenius", **over):
    record = {
        "golden_id": "ret-001", "system": system, "query": "q", "gold_chunk_id": "7", "topic": "t",
        "answer": "an answer", "source": "Medical Literature Database", "evidence_text": None,
        "documents": [], "verification": {"risk": "low"}, "trajectory": ["start", "memory"],
        "expected_trajectory": ["memory"], "model_used": "m", "model_fallback": False,
        "figures_removed": [], "degraded": False, "calls_made": 2, "calls": [],
        "usage_total": {"prompt_tokens": 100, "completion_tokens": 20}, "cost_usd": 0.001,
        "latency_ms": 8000.0, "wall_clock_ms": 8000.0, "paced_ms": 0.0, "llm_time_ms": 2000.0,
        "time_to_first_stage_ms": 100.0, "error": None,
    }
    record.update(over)
    return record


def _score_against(tmp_path, monkeypatch, records):
    _written(tmp_path, records)
    monkeypatch.setattr(generation, "RunStore", lambda family: RunStore(family, root=str(tmp_path)))
    return generation.score()


def test_score_refuses_to_invent_a_result_from_an_empty_store(tmp_path, monkeypatch):
    monkeypatch.setattr(generation, "RunStore", lambda family: RunStore(family, root=str(tmp_path)))
    with pytest.raises(RuntimeError, match="no generation records"):
        generation.score()


def test_score_splits_the_two_systems(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        ("ret-001__medigenius", _scored_record("medigenius")),
        ("ret-001__baseline", _scored_record("baseline_no_retrieval")),
    ])
    assert set(result["systems"]) == {"medigenius", "baseline_no_retrieval"}
    assert result["systems"]["medigenius"]["n"] == 1


def test_a_zero_call_record_is_contaminated_because_no_model_was_reached(tmp_path, monkeypatch):
    """When the gateway exhausts its plan it returns a degraded result rather than
    raising. The pipeline then answers from a template and the baseline answers with
    nothing — which looks exactly like product behaviour and is a throttled account."""
    assert generation._is_contaminated(_scored_record(calls_made=0, source="System Message"))
    assert generation._is_contaminated(_scored_record(calls_made=0, source=""))


def test_a_safety_gate_answer_is_not_contaminated_despite_making_no_call(tmp_path):
    """It returns before the graph runs. That is a real measured behaviour, and
    redoing it would spend calls forever on a unit that never makes one."""
    record = _scored_record(calls_made=0, source=generation.SAFETY_GATE_SOURCE)
    assert not generation._is_contaminated(record)


def test_a_normal_record_is_not_contaminated():
    assert not generation._is_contaminated(_scored_record())


def test_a_contaminated_record_is_excluded_from_the_clean_sample(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record()),
        ("b__medigenius", _scored_record(calls_made=0, source="System Message")),
    ])
    entry = result["systems"]["medigenius"]
    assert entry["n"] == 2
    assert entry["clean_n"] == 1
    assert entry["never_reached_model_count"] == 1


def test_score_counts_tier_drops_separately_from_the_clean_sample(tmp_path, monkeypatch):
    """A tier-dropped record is a sample of a different model, so clean_n is what counts."""
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record(model_fallback=False)),
        ("b__medigenius", _scored_record(model_fallback=True)),
    ])
    entry = result["systems"]["medigenius"]
    assert entry["n"] == 2
    assert entry["tier_drop_count"] == 1
    assert entry["clean_n"] == 1
    assert entry["never_reached_model_count"] == 0


def test_trajectory_accuracy_ignores_the_leading_start_event(tmp_path, monkeypatch):
    """The stream emits a 'start' stage that is not a graph node."""
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record(trajectory=["start", "memory"], expected_trajectory=["memory"])),
        ("b__medigenius", _scored_record(trajectory=["start", "planner"], expected_trajectory=["memory"])),
    ])
    assert result["systems"]["medigenius"]["trajectory_accuracy"] == pytest.approx(0.5)


def test_the_baseline_gets_no_trajectory_accuracy(tmp_path, monkeypatch):
    """It has one node and no routing, so the number would be a meaningless 1.0."""
    result = _score_against(tmp_path, monkeypatch, [
        ("a__baseline", _scored_record("baseline_no_retrieval")),
    ])
    assert "trajectory_accuracy" not in result["systems"]["baseline_no_retrieval"]


def test_latency_is_reported_as_percentiles_not_a_mean(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        (f"c{i}__medigenius", _scored_record(latency_ms=float(ms)))
        for i, ms in enumerate([1000, 2000, 3000, 100000])
    ])
    entry = result["systems"]["medigenius"]
    assert entry["latency_p50_ms"] <= entry["latency_p95_ms"] <= entry["latency_p99_ms"]
    assert entry["latency_n"] == 4


def test_cost_per_query_is_an_average_over_queries_not_over_calls(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record(cost_usd=0.002, calls_made=4)),
        ("b__medigenius", _scored_record(cost_usd=0.001, calls_made=1)),
    ])
    entry = result["systems"]["medigenius"]
    assert entry["cost_per_query_usd"] == pytest.approx(0.0015)
    assert entry["mean_calls_per_query"] == pytest.approx(2.5)


def test_an_empty_answer_is_counted_rather_than_passed_over(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record(answer="")),
        ("b__medigenius", _scored_record(answer="   ")),
        ("c__medigenius", _scored_record(answer="real")),
    ])
    assert result["systems"]["medigenius"]["answer_empty_rate"] == pytest.approx(2 / 3)


def test_verification_risk_distribution_survives_a_missing_verification(tmp_path, monkeypatch):
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record(verification=None)),
        ("b__medigenius", _scored_record(verification={"risk": "high"})),
    ])
    assert result["systems"]["medigenius"]["verification_risk_distribution"] == {"high": 1, "none": 1}


def test_unverified_answers_are_counted_and_attributed_to_a_source(tmp_path, monkeypatch):
    """Verification does not run without retrieved evidence, so the answers with the
    least grounding get the least checking. That gap is a number, not an inference
    the reader has to make across two tables."""
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record(verification=None, source="AI Medical Knowledge")),
        ("b__medigenius", _scored_record(verification={"risk": "low"})),
        ("c__medigenius", _scored_record(verification={"risk": "low"})),
    ])
    entry = result["systems"]["medigenius"]
    assert entry["unverified_rate"] == pytest.approx(1 / 3)
    assert entry["unverified_sources"] == {"AI Medical Knowledge": 1}


def test_spend_is_totalled_from_the_records_on_disk(tmp_path, monkeypatch):
    """Spend has to survive a resume, so it is derived from disk, never from a counter."""
    result = _score_against(tmp_path, monkeypatch, [
        ("a__medigenius", _scored_record(cost_usd=0.002, calls_made=3)),
        ("b__medigenius", _scored_record(cost_usd=0.004, calls_made=2)),
    ])
    assert result["spend"]["calls_made"] == 5
    assert result["spend"]["cost_usd"] == pytest.approx(0.006)
    assert result["spend"]["rate_card"]


def test_scoring_is_deterministic_across_repeated_reads(tmp_path, monkeypatch):
    records = [(f"c{i}__medigenius", _scored_record(latency_ms=float(i * 100))) for i in range(6)]
    first = _score_against(tmp_path, monkeypatch, records)
    second = generation.score()
    assert first["systems"] == second["systems"]


def test_score_spends_nothing(tmp_path, monkeypatch):
    """The generate/score split exists so a report can be rebuilt for free."""
    def forbidden(**kw):
        raise AssertionError("scoring must not call a model")

    monkeypatch.setattr(litellm, "completion", forbidden)
    result = _score_against(tmp_path, monkeypatch, [("a__medigenius", _scored_record())])
    assert result["systems"]["medigenius"]["n"] == 1


# ── stop conditions ────────────────────────────────────────────────────────────


def test_the_tier_drop_stop_threshold_is_small_but_not_one():
    """One drop can be a burst; several close together mean a quota window.

    Stopping at one would make a single unlucky call end a run that could carry on;
    not stopping at all spends the rest of the budget on samples to be thrown away.
    """
    assert 2 <= generation.MAX_TIER_DROPS_IN_WINDOW <= 5
    assert generation.TIER_DROP_WINDOW >= generation.MAX_TIER_DROPS_IN_WINDOW


def test_generation_paces_well_under_a_plain_request_limit():
    """The real ceiling on this account is tokens per minute and the prompts are large,
    so a rate chosen from the request limit alone would walk into a quota wall."""
    assert 0 < generation.GENERATION_RPM <= 20


def test_both_arms_of_the_comparison_are_declared():
    assert generation.SYSTEMS == ("medigenius", "baseline_no_retrieval")


# ── isolation ──────────────────────────────────────────────────────────────────


def test_side_effect_isolation_puts_everything_back(monkeypatch):
    """An eval that leaves the cache or the database stubbed would poison the app."""
    from app.core import cache

    before = {"get_answer": cache.get_answer, "set_answer": cache.set_answer}
    with generation._isolated_side_effects():
        assert cache.get_answer("anything") is None
        assert cache.get_answer is not before["get_answer"]
    assert cache.get_answer is before["get_answer"]
    assert cache.set_answer is before["set_answer"]


def test_side_effect_isolation_puts_everything_back_after_a_crash():
    from app.core import cache

    before = cache.get_answer
    with pytest.raises(RuntimeError), generation._isolated_side_effects():
        raise RuntimeError("unit blew up")
    assert cache.get_answer is before


def test_isolation_disables_the_answer_cache_so_latency_measures_generation():
    """A cache hit answers in microseconds and would flatter the latency distribution."""
    from app.core import cache

    with generation._isolated_side_effects():
        cache.set_answer("a question", "a cached answer")
        assert cache.get_answer("a question") is None


# ── the run loop, driven with the pipeline stubbed out ────────────────────────


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """Drive the real loop with the pipeline replaced, so nothing is spent."""
    cases = [
        {"id": f"ret-{i:03d}", "query": f"question {i}", "gold_chunk_id": i, "topic": "t"}
        for i in range(1, 4)
    ]
    seen = []

    monkeypatch.setattr(generation.goldens_loader, "load_retrieval", lambda: cases)
    monkeypatch.setattr(generation, "RunStore", lambda family: RunStore(family, root=str(tmp_path)))
    monkeypatch.setattr(generation, "Pacer", lambda rpm: _quiet_pacer(rpm))
    monkeypatch.setattr(generation, "_isolated_side_effects", contextlib.nullcontext)
    monkeypatch.setattr(generation, "ExclusiveLock", lambda path: contextlib.nullcontext())
    monkeypatch.setattr(litellm, "completion", lambda **kw: _response())

    state = {"fallback": False, "baseline_fallback": False, "raise_on": None, "seen": seen}

    async def fake_medigenius(query, session_id):
        seen.append(query)
        if state["raise_on"] and state["raise_on"] in query:
            raise RuntimeError("pipeline exploded")
        litellm.completion(model="groq/big-model", messages=[])
        outcome = _outcome()
        outcome["payload"]["safety"]["model_fallback"] = state["fallback"]
        return outcome

    def fake_baseline(query):
        seen.append(query)
        litellm.completion(model="groq/big-model", messages=[])
        outcome = _outcome()
        outcome["payload"]["safety"]["model_fallback"] = state["baseline_fallback"]
        return outcome

    monkeypatch.setattr(generation, "_run_medigenius", fake_medigenius)
    monkeypatch.setattr(generation, "_run_baseline", fake_baseline)
    state["store"] = RunStore("generation", root=str(tmp_path))
    return state


def test_the_warmup_query_is_never_written_as_a_result(harness):
    """The first query pays for loading Chroma and the embedding model. It is run so
    that cost lands somewhere, and discarded so it is not in the distribution."""
    generation.generate()
    assert "what is a common cold" in harness["seen"]
    written = {r["query"] for r in harness["store"].records()}
    assert "what is a common cold" not in written
    assert len(list(harness["store"].records())) == 6  # 3 cases x 2 systems


def test_a_completed_unit_is_skipped_on_the_next_run(harness):
    generation.generate()
    before = harness["seen"].count("question 1")
    harness["seen"].clear()
    generation.generate()
    assert harness["seen"] == []  # nothing left pending, so not even a warmup
    assert before >= 1


def test_a_tier_dropped_unit_is_redone_rather_than_left_on_disk(harness, monkeypatch):
    """Existing on disk is not enough: a rate limit during one run would otherwise
    pin a sample of the wrong model in place for every run afterwards."""
    monkeypatch.setattr(generation, "MAX_TIER_DROPS_IN_WINDOW", 99)  # tested separately
    harness["fallback"] = True
    harness["baseline_fallback"] = True
    generation.generate()
    assert all(r["model_fallback"] for r in harness["store"].records())

    harness["fallback"] = False
    harness["baseline_fallback"] = False
    harness["seen"].clear()
    outcome = generation.generate()
    assert harness["seen"], "tier-dropped units must be re-run"
    assert not any(r["model_fallback"] for r in harness["store"].records())
    assert outcome["expected_units"] == 6


def test_a_run_of_tier_drops_stops_the_run_instead_of_burning_the_budget(harness, monkeypatch):
    monkeypatch.setattr(generation, "MAX_TIER_DROPS_IN_WINDOW", 2)
    monkeypatch.setattr(generation, "TIER_DROP_WINDOW", 4)
    harness["fallback"] = True
    outcome = generation.generate()
    assert "contaminated samples in the last" in (outcome["stopped_early"] or "")
    # ret-001 medigenius (drop), ret-001 baseline (clean), ret-002 medigenius (drop) → stop
    assert len(list(harness["store"].records())) == 3


def test_the_drop_counter_is_not_reset_by_the_unaffected_baseline(harness, monkeypatch):
    """Units alternate between the two systems and the baseline makes one small call,
    so it often sails through a window that is throttling the pipeline. A consecutive
    counter would be reset by it on every other unit and never fire."""
    monkeypatch.setattr(generation, "MAX_TIER_DROPS_IN_WINDOW", 2)
    monkeypatch.setattr(generation, "TIER_DROP_WINDOW", 6)
    harness["fallback"] = True  # only the medigenius stub honours this flag
    outcome = generation.generate()
    dropped = {r["case_id"]: r["model_fallback"] for r in harness["store"].records()}
    assert outcome["stopped_early"] is not None
    assert dropped == {
        "ret-001__medigenius": True,
        "ret-001__baseline_no_retrieval": False,
        "ret-002__medigenius": True,
    }


def test_a_quota_wall_stops_the_run_without_banking_the_fallback_answer(harness, monkeypatch):
    """model_gateway answers a quota wall from a smaller model and reports success.
    Writing that record would make a resume treat the wall as a finished result."""
    def walled(**kw):
        raise _rate_limit_error("rate limit, please try again in 14m24s")

    monkeypatch.setattr(litellm, "completion", walled)

    async def calls_the_model(query, session_id):
        harness["seen"].append(query)
        # swallowing it is exactly what model_gateway does
        with contextlib.suppress(Exception):
            litellm.completion(model="groq/big-model", messages=[])
        return _outcome()

    monkeypatch.setattr(generation, "_run_medigenius", calls_the_model)
    outcome = generation.generate()

    assert "quota wall" in (outcome["stopped_early"] or "")
    assert list(harness["store"].records()) == []


def test_a_crash_mid_run_keeps_everything_already_written(harness):
    harness["raise_on"] = "question 3"
    outcome = generation.generate()
    assert "pipeline exploded" in (outcome["stopped_early"] or "")
    written = {r["case_id"] for r in harness["store"].records()}
    assert "ret-001__medigenius" in written
    assert "ret-003__medigenius" not in written


def test_the_run_reports_how_often_it_was_throttled(harness):
    """Honest reporting of a partial run needs the reason it was partial."""
    assert generation.generate()["rate_limit_hits"] == 0


def test_a_second_process_cannot_run_the_generation_family(tmp_path, monkeypatch):
    """Two paced processes against one account go at twice the documented rate."""
    lock_path = str(tmp_path / ".eval.lock")
    with open(lock_path, "w", encoding="utf-8") as fh:
        json.dump({"pid": os.getpid() + 1, "started": time.time()}, fh)
    monkeypatch.setattr(generation, "LOCK_PATH", lock_path)
    with pytest.raises(LockHeld):
        generation.generate()
