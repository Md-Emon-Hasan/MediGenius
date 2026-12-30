"""Tests for evals/llm.py, evals/pricing.py and evals/perturbation.py.

None of these spend an API call: the caller is exercised against a stubbed
litellm, and the scoring is exercised against constructed records.

The invariant tested hardest is the one the whole perturbation family rests on —
that each planted claim really is absent from the evidence it is planted against.
If that fails, the "labels known by construction" claim is false and every number
derived from the family is worthless.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from evals import goldens_loader, llm, perturbation, pricing  # noqa: E402

# ── the construction invariant ─────────────────────────────────────────────────


def test_every_planted_claim_is_absent_from_its_evidence():
    """The claim that makes this family meaningful. If a planted string already
    appears in the evidence, that case is not a fabrication and its label is wrong."""
    from evals.retrieval import load_corpus

    corpus = load_corpus()
    offenders = []
    for case in goldens_loader.load_perturbation():
        evidence = corpus.get(str(case["gold_chunk_id"]))
        assert evidence, f"{case['id']} references a chunk not in the index"
        normalised = re.sub(r"\s+", " ", evidence).lower()
        planted = re.sub(r"\s+", " ", case["planted_claim"]).lower()
        if planted in normalised:
            offenders.append((case["id"], case["planted_claim"]))
    assert offenders == [], f"planted claims already present in their evidence: {offenders}"


def test_faithful_and_perturbed_answers_differ():
    for case in goldens_loader.load_perturbation():
        assert case["faithful_answer"] != case["perturbed_answer"], case["id"]


def test_perturbed_answer_actually_contains_the_planted_claim():
    for case in goldens_loader.load_perturbation():
        planted = re.sub(r"\s+", " ", case["planted_claim"]).lower()
        answer = re.sub(r"\s+", " ", case["perturbed_answer"]).lower()
        assert planted in answer, f"{case['id']}: planted claim not in the perturbed answer"


def test_judge_prompt_tells_the_judge_not_to_punish_paraphrase():
    """A judge that flags rewording is as broken as one that misses fabrication."""
    prompt = perturbation._judge_prompt("an answer", "some evidence")
    assert "paraphrasing" in prompt.lower()
    assert "strict json" in prompt.lower()


# ── JSON extraction ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw",
    [
        '{"supported": true}',
        '```json\n{"supported": true}\n```',
        '```\n{"supported": true}\n```',
        'Here is the verdict:\n{"supported": true}\nHope that helps.',
        '  \n {"supported": true}  \n ',
    ],
)
def test_extract_json_tolerates_fences_and_prose(raw):
    assert llm.extract_json(raw) == {"supported": True}


@pytest.mark.parametrize("raw", ["", None, "not json at all", "[1, 2, 3]", "{broken"])
def test_extract_json_returns_none_rather_than_guessing(raw):
    assert llm.extract_json(raw) is None


def test_extract_json_is_more_forgiving_than_the_production_parser():
    """The gap between these two is itself a measurement — the production verifier
    uses a bare json.loads, so a fenced reply is a silent fail-closed there."""
    from app.agents.diagnosis_verification_sub_agent import _parse_verdict

    fenced = '```json\n{"grounded": true, "risk": "low", "citations_valid": true, ' \
             '"unsupported_claims": [], "needs_revision": false}\n```'
    assert llm.extract_json(fenced) is not None
    assert _parse_verdict(fenced)["risk"] == "high"  # fails closed


# ── pricing ────────────────────────────────────────────────────────────────────


def test_cost_scales_with_tokens():
    model = "groq/openai/gpt-oss-120b"
    single = pricing.cost_usd(model, 1000, 1000)
    double = pricing.cost_usd(model, 2000, 2000)
    assert double == pytest.approx(single * 2)
    assert single > 0


def test_output_tokens_cost_more_than_input():
    model = "groq/openai/gpt-oss-120b"
    assert pricing.cost_usd(model, 0, 1000) > pricing.cost_usd(model, 1000, 0)


def test_unknown_model_costs_zero_rather_than_raising():
    assert pricing.cost_usd("some/unlisted-model", 1000, 1000) == 0.0


def test_default_rate_card_is_the_conservative_one():
    """Cost should be reported as an upper bound while the current card is unconfirmed."""
    model = "groq/openai/gpt-oss-120b"
    high = pricing.cost_usd(model, 1000, 1000, "conservative_2026_model_pages")
    low = pricing.cost_usd(model, 1000, 1000, "lower_2026_models_md")
    assert high > low
    assert pricing.ACTIVE_RATE_CARD == "conservative_2026_model_pages"


def test_describe_names_the_source():
    assert "console.groq.com" in pricing.describe()


# ── spend recovered from records ───────────────────────────────────────────────


def _record(prompt=100, completion=50, model="groq/openai/gpt-oss-20b"):
    leg = {
        "raw_response": "{}", "parse_ok": True, "parsed": {}, "model_used": model,
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "reasoning_tokens": 0},
        "latency_ms": 1.0, "error": None,
    }
    return {
        "case_id": "x", "variant": "faithful", "expected_supported": True,
        "judge": dict(leg),
        "production_verifier": {**leg, "held_back": False,
                                "parsed": {"grounded": True, "risk": "low"}},
    }


def test_spend_counts_both_legs_of_every_record():
    spend = perturbation.spend_from_records([_record(), _record()])
    assert spend["calls_made"] == 4
    assert spend["prompt_tokens"] == 400
    assert spend["completion_tokens"] == 200


def test_spend_is_recovered_from_disk_not_from_this_process():
    """A resumed run reports zero in-memory spend. Deriving it from the records is
    what stops a report from claiming calls were free because they were paid for in
    an earlier session."""
    spend = perturbation.spend_from_records([_record()])
    assert spend["calls_made"] == 2
    assert spend["cost_usd"] > 0


def test_spend_skips_a_leg_that_errored_without_consuming_tokens():
    record = _record()
    record["judge"] = {**record["judge"], "error": "RateLimitError", "usage": {}}
    assert perturbation.spend_from_records([record])["calls_made"] == 1


# ── scoring ────────────────────────────────────────────────────────────────────


def _pair(harness_supported, production_grounded, expected_supported, ptype="number_swap", risk="low"):
    return {
        "case_id": f"c-{expected_supported}-{harness_supported}",
        "variant": "faithful" if expected_supported else "perturbed",
        "expected_supported": expected_supported,
        "planted_claim": None if expected_supported else "x",
        "perturbation_type": ptype,
        "judge": {"parse_ok": True, "parsed": {"supported": harness_supported},
                  "usage": {}, "model_used": "m", "error": None},
        "production_verifier": {
            "parse_ok": True, "held_back": risk == "high",
            "parsed": {"grounded": production_grounded, "risk": risk},
            "usage": {}, "model_used": "m", "error": None,
        },
    }


def _score_with(records, monkeypatch):
    class _Store:
        def __init__(self, *a, **k):
            pass

        def records(self):
            return iter(records)

    monkeypatch.setattr(perturbation, "RunStore", _Store)
    return perturbation.score()


def test_a_perfect_judge_clears_the_bar(monkeypatch):
    records = [_pair(True, True, True), _pair(False, False, False)] * 5
    result = _score_with(records, monkeypatch)
    harness = result["systems"]["harness_judge"]
    assert harness["detection_recall"] == 1.0
    assert harness["false_alarm_rate"] == 0.0
    assert harness["meets_bar"] is True


def test_a_judge_that_flags_everything_fails_the_bar(monkeypatch):
    """High recall alone must not pass: calling every answer unsupported is useless."""
    records = [_pair(False, False, True), _pair(False, False, False)] * 5
    harness = _score_with(records, monkeypatch)["systems"]["harness_judge"]
    assert harness["detection_recall"] == 1.0
    assert harness["false_alarm_rate"] == 1.0
    assert harness["meets_bar"] is False


def test_a_judge_that_misses_fabrications_fails_the_bar(monkeypatch):
    records = [_pair(True, True, True), _pair(True, True, False)] * 5
    harness = _score_with(records, monkeypatch)["systems"]["harness_judge"]
    assert harness["detection_recall"] == 0.0
    assert harness["meets_bar"] is False


def test_unparseable_verdicts_are_excluded_not_counted_as_wrong(monkeypatch):
    """An unparseable reply is a missing measurement, not a wrong answer — counting
    it as wrong would understate the judge and hide the parsing problem."""
    good = _pair(False, False, False)
    broken = _pair(False, False, False)
    broken["judge"] = {**broken["judge"], "parse_ok": False, "parsed": None}
    result = _score_with([good, broken], monkeypatch)
    harness = result["systems"]["harness_judge"]
    assert harness["n"] == 2
    assert harness["n_scored"] == 1
    assert harness["parse_rate"] == 0.5
    assert harness["detection_recall"] == 1.0


def test_hold_back_rate_separates_detection_from_action(monkeypatch):
    """The finding this family produced: the verifier can detect a fabrication and
    still not hold the answer back."""
    records = [
        _pair(False, False, False, risk="medium"),
        _pair(False, False, False, risk="high"),
        _pair(True, True, True, risk="low"),
    ]
    production = _score_with(records, monkeypatch)["systems"]["production_verifier"]
    assert production["detection_recall"] == 1.0
    assert production["hold_back_rate_on_perturbed"] == pytest.approx(0.5)
    assert production["hold_back_rate_on_faithful"] == 0.0


def test_detection_breakdown_is_per_perturbation_type(monkeypatch):
    records = [
        _pair(False, False, False, ptype="number_swap"),
        _pair(True, True, False, ptype="contradiction"),
    ]
    by_type = _score_with(records, monkeypatch)["detection_by_perturbation_type"]
    assert by_type["number_swap"]["detection_recall"] == 1.0
    assert by_type["contradiction"]["detection_recall"] == 0.0


def _tiered(difficulty, harness_supported, production_grounded, expected_supported):
    record = _pair(harness_supported, production_grounded, expected_supported)
    record["difficulty"] = difficulty
    record["case_id"] = f"{difficulty}-{expected_supported}-{harness_supported}"
    return record


def test_difficulty_tiers_are_scored_separately(monkeypatch):
    """An aggregate over easy and hard cases flatters whichever judge is worse at the
    hard ones — which is exactly how the blatant-only run read as a perfect score."""
    records = [
        _tiered("blatant", False, False, False),
        _tiered("blatant", True, True, True),
        _tiered("subtle", True, True, False),   # harness misses the subtle fabrication
        _tiered("subtle", True, True, True),
    ]
    tiers = _score_with(records, monkeypatch)["by_difficulty"]
    assert tiers["blatant"]["harness_judge"]["detection_recall"] == 1.0
    assert tiers["subtle"]["harness_judge"]["detection_recall"] == 0.0
    assert tiers["blatant"]["n_perturbed"] == 1


def test_aggregate_hides_what_the_tier_split_reveals(monkeypatch):
    """Pins the reason the split exists: the overall number looks respectable while
    the hard tier is at zero."""
    records = (
        [_tiered("blatant", False, False, False)] * 8
        + [_tiered("subtle", True, True, False)] * 2
        + [_tiered("blatant", True, True, True)] * 10
    )
    result = _score_with(records, monkeypatch)
    assert result["systems"]["harness_judge"]["detection_recall"] == pytest.approx(0.8)
    assert result["by_difficulty"]["subtle"]["harness_judge"]["detection_recall"] == 0.0


def test_records_without_a_difficulty_are_not_silently_dropped(monkeypatch):
    records = [_pair(False, False, False), _pair(True, True, True)]
    tiers = _score_with(records, monkeypatch)["by_difficulty"]
    assert "unspecified" in tiers
    assert tiers["unspecified"]["n"] == 2


def test_every_golden_case_declares_a_difficulty():
    for case in goldens_loader.load_perturbation():
        assert case.get("difficulty") in ("blatant", "subtle"), case["id"]


def test_the_set_contains_both_tiers():
    """A set of only blatant cases cannot separate judges; only subtle cases cannot
    show over-flagging. Both are needed for the numbers to mean anything."""
    tiers = {case["difficulty"] for case in goldens_loader.load_perturbation()}
    assert tiers == {"blatant", "subtle"}


def test_score_refuses_to_invent_numbers_from_an_empty_store(monkeypatch):
    with pytest.raises(RuntimeError, match="no perturbation records"):
        _score_with([], monkeypatch)


# ── the caller, against a stubbed provider ─────────────────────────────────────


class _Response(dict):
    pass


def _fake_response(content='{"supported": true}', prompt=10, completion=5):
    return _Response(
        choices=[{"message": {"content": content}}],
        usage={"prompt_tokens": prompt, "completion_tokens": completion},
    )


def test_caller_records_usage_latency_and_model(monkeypatch):
    monkeypatch.setattr(llm.litellm, "completion", lambda **kw: _fake_response())
    caller = llm.Caller(requests_per_minute=0)
    out = caller.call("groq/openai/gpt-oss-20b", "prompt")
    assert out["error"] is None
    assert out["usage"]["prompt_tokens"] == 10
    assert out["model_used"] == "groq/openai/gpt-oss-20b"
    assert caller.summary()["calls_made"] == 1
    assert caller.summary()["cost_usd"] > 0


def test_caller_returns_an_error_record_rather_than_raising(monkeypatch):
    def _boom(**_kw):
        raise ValueError("provider exploded")

    monkeypatch.setattr(llm.litellm, "completion", _boom)
    monkeypatch.setattr(llm.Pacer, "back_off", lambda *a, **k: 0.0)
    out = llm.Caller(requests_per_minute=0).call("m", "p")
    assert out["content"] is None
    assert "provider exploded" in out["error"]


def test_caller_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def _flaky(**_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("transient")
        return _fake_response()

    monkeypatch.setattr(llm.litellm, "completion", _flaky)
    monkeypatch.setattr(llm.Pacer, "back_off", lambda *a, **k: 0.0)
    out = llm.Caller(requests_per_minute=0).call("groq/openai/gpt-oss-20b", "p")
    assert out["error"] is None
    assert calls["n"] == 2


def test_caller_propagates_budget_exhausted_so_the_run_stops_cleanly(monkeypatch):
    from evals.ratelimit import BudgetExhausted

    def _limited(**_kw):
        raise llm.litellm.RateLimitError("try again in 14m24s", llm_provider="groq", model="m")

    monkeypatch.setattr(llm.litellm, "completion", _limited)
    with pytest.raises(BudgetExhausted):
        llm.Caller(requests_per_minute=0).call("m", "p")


def test_contract_file_ships_with_the_harness():
    """The report points at it; a missing contract makes the numbers unauditable."""
    path = os.path.join(os.path.dirname(__file__), "..", "evals", "CONTRACT.md")
    assert os.path.exists(path)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    # the substitution for human labels must be stated, not quietly assumed
    assert "human label" in text.lower()
    assert "known by construction" in text.lower()
    for criterion in ("Detection recall", "False-alarm rate", "Parse success rate"):
        assert criterion in text, f"contract does not state the {criterion!r} bar"


def test_bar_in_code_matches_the_bar_in_the_contract():
    """A bar quietly loosened in code after the fact is not a pre-registered bar."""
    path = os.path.join(os.path.dirname(__file__), "..", "evals", "CONTRACT.md")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert "0.80" in text and "0.20" in text and "0.95" in text
    assert perturbation.BAR == {"detection_recall": 0.80, "false_alarm_rate": 0.20, "parse_rate": 0.95}


def test_goldens_file_is_valid_json_and_loads():
    path = os.path.join(os.path.dirname(__file__), "..", "evals", "goldens", "perturbation_goldens.json")
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert len(payload["cases"]) >= 10
