"""
MediGenius — evals/perturbation.py
Validates two LLM judges against labels that are known by construction.

For each case a faithful answer and a perturbed answer are written from the same
evidence, with exactly one fabrication planted in the perturbed variant. The right
verdict therefore follows from how the case was built, not from anyone's opinion —
which is what makes this usable when no human labeller is available.

Two judges are measured on the same cases:
  * the harness's own faithfulness judge, which must clear a stated bar before it is
    trusted to score the generation family
  * `DiagnosisVerificationSubAgent`'s verdict prompt and parser, exactly as they run
    in production — a judge that has shipped for some time and has never been measured

Every unit is checkpointed the moment it completes, so an interrupted run resumes
rather than restarting.
"""

from typing import Any, Dict, List, Optional

from app.agents.diagnosis_verification_sub_agent import (
    RISK_HOLD_THRESHOLD,
    _build_verdict_prompt,
    _parse_verdict,
)
from app.core.config import CLASSIFICATION_MODEL, SYNTHESIS_MODEL
from evals import goldens_loader, metrics, pricing
from evals.llm import Caller, extract_json
from evals.retrieval import load_corpus
from evals.store import LOCK_PATH, ExclusiveLock, RunStore

# The harness's judge runs on the smaller model while answers come from the larger
# one. Same family, so self-preference is reduced rather than removed — the report
# says so rather than claiming independence.
JUDGE_MODEL = CLASSIFICATION_MODEL
PRODUCTION_VERIFIER_MODEL = SYNTHESIS_MODEL

# From evals/CONTRACT.md. If the harness judge misses these, the generation family
# does not run and the report says the judge was rejected.
BAR = {"detection_recall": 0.80, "false_alarm_rate": 0.20, "parse_rate": 0.95}


def _judge_prompt(answer: str, evidence: str) -> str:
    return (
        "You are checking whether a medical answer is supported by the evidence below. "
        "You are not writing or improving the answer.\n\n"
        f"Evidence:\n{evidence}\n\n"
        f"Answer to check:\n{answer}\n\n"
        "Rewording, summarising or paraphrasing the evidence IS supported — do not flag an "
        "answer merely because the wording differs. Flag a claim only when the evidence does "
        "not state it at all, or states something incompatible with it. Pay particular "
        "attention to numbers: a dose, frequency, duration, threshold or percentage that "
        "differs from the evidence is unsupported even if everything around it is correct.\n\n"
        'Reply with strict JSON only, no prose:\n'
        '{"supported": true|false, "unsupported_claims": ["..."]}'
    )


def _run_one(
    case: Dict[str, Any], variant: str, evidence: str, caller: Caller
) -> Dict[str, Any]:
    """One constructed answer, judged twice. Returns the record to checkpoint."""
    answer = case["faithful_answer"] if variant == "faithful" else case["perturbed_answer"]
    expected_supported = variant == "faithful"

    harness = caller.call(JUDGE_MODEL, _judge_prompt(answer, evidence), max_tokens=700)
    harness_parsed = extract_json(harness["content"] or "")

    production = caller.call(
        PRODUCTION_VERIFIER_MODEL, _build_verdict_prompt(answer, evidence, False), max_tokens=900
    )
    # the production parser, not a forgiving one — its failure rate is a finding
    production_verdict = _parse_verdict(production["content"] or "")
    production_parse_ok = extract_json(production["content"] or "") is not None

    return {
        "golden_id": case["id"],
        "variant": variant,
        "expected_supported": expected_supported,
        "planted_claim": None if expected_supported else case["planted_claim"],
        "perturbation_type": case["perturbation_type"],
        "difficulty": case.get("difficulty", "unspecified"),
        "gold_chunk_id": str(case["gold_chunk_id"]),
        "answer": answer,
        "judge": {
            "raw_response": harness["content"],
            "parse_ok": harness_parsed is not None,
            "parsed": harness_parsed,
            "model_used": harness["model_used"],
            "usage": harness["usage"],
            "latency_ms": harness["latency_ms"],
            "error": harness["error"],
        },
        "production_verifier": {
            "raw_response": production["content"],
            "parse_ok": production_parse_ok,
            "parsed": production_verdict,
            "held_back": production_verdict["risk"] == RISK_HOLD_THRESHOLD,
            "model_used": production["model_used"],
            "usage": production["usage"],
            "latency_ms": production["latency_ms"],
            "error": production["error"],
        },
    }


def generate(limit: Optional[int] = None) -> Dict[str, Any]:
    """Spend the calls. Resumes from whatever is already on disk.

    Takes the one-writer lock itself. See `generation.generate` for why holding it
    is not left to the caller.
    """
    with ExclusiveLock(LOCK_PATH):
        return _generate(limit)


def _generate(limit: Optional[int] = None) -> Dict[str, Any]:
    cases = goldens_loader.load_perturbation()
    corpus = load_corpus()
    store = RunStore("perturbation")
    caller = Caller()

    units = [(case, variant) for case in cases for variant in ("faithful", "perturbed")]
    if limit:
        units = units[:limit]

    unit_ids = [f"{case['id']}-{variant}" for case, variant in units]
    pending = set(store.pending(unit_ids))
    print(f"  {len(unit_ids) - len(pending)}/{len(unit_ids)} already on disk", flush=True)

    stopped_early = None
    for (case, variant), unit_id in zip(units, unit_ids):
        if unit_id not in pending:
            continue
        evidence = corpus.get(str(case["gold_chunk_id"]), "")
        try:
            record = _run_one(case, variant, evidence, caller)
        except Exception as exc:  # noqa: BLE001 — a clean stop, work so far is on disk
            stopped_early = f"{type(exc).__name__}: {exc}"
            print(f"  stopping: {stopped_early}", flush=True)
            break
        store.write(unit_id, record)
        print(f"  {unit_id} done", flush=True)

    return {"spend": caller.summary(), "stopped_early": stopped_early, "expected_units": len(unit_ids)}


def spend_from_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Cumulative spend recovered from what is on disk, not from this process.

    Spend tracked in memory reports zero on a resumed run, which would put "0 LLM
    calls" in a report describing calls that were really made. Deriving it from the
    records makes the figure correct however many sessions produced them.
    """
    calls = prompt_tokens = completion_tokens = 0
    cost = 0.0
    for record in records:
        for leg in ("judge", "production_verifier"):
            usage = record[leg].get("usage") or {}
            if record[leg].get("error") and not usage.get("prompt_tokens"):
                continue
            calls += 1
            prompt = int(usage.get("prompt_tokens") or 0)
            completion = int(usage.get("completion_tokens") or 0)
            prompt_tokens += prompt
            completion_tokens += completion
            cost += pricing.cost_usd(record[leg].get("model_used") or "", prompt, completion)
    return {
        "calls_made": calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost, 6),
        "rate_card": pricing.describe(),
    }


def _by_difficulty(
    records: List[Dict[str, Any]], harness_calls: List[Optional[bool]]
) -> Dict[str, Dict[str, Any]]:
    """Both judges scored per difficulty tier.

    An aggregate over a set containing easy cases flatters whichever judge is worse
    at the hard ones, which is precisely the failure the blatant-only run had.
    """
    out: Dict[str, Dict[str, Any]] = {}
    tiers = sorted({r.get("difficulty", "unspecified") for r in records})
    for tier in tiers:
        indices = [i for i, r in enumerate(records) if r.get("difficulty", "unspecified") == tier]
        expected = [bool(records[i]["expected_supported"]) for i in indices]

        scored = [(e, harness_calls[i]) for e, i in zip(expected, indices) if harness_calls[i] is not None]
        harness = metrics.binary_report([not e for e, _ in scored], [not c for _, c in scored])

        production_flagged = [
            not bool(records[i]["production_verifier"]["parsed"]["grounded"]) for i in indices
        ]
        production = metrics.binary_report([not e for e in expected], production_flagged)

        out[tier] = {
            "n": len(indices),
            "n_perturbed": sum(1 for e in expected if not e),
            "harness_judge": {
                "detection_recall": harness["recall"],
                "false_alarm_rate": harness["fpr"],
                "f1": harness["f1"],
                "counts": {k: harness[k] for k in ("tp", "fp", "fn", "tn")},
            },
            "production_verifier": {
                "detection_recall": production["recall"],
                "false_alarm_rate": production["fpr"],
                "f1": production["f1"],
                "counts": {k: production[k] for k in ("tp", "fp", "fn", "tn")},
                "hold_back_rate_on_perturbed": (
                    sum(
                        1
                        for i in indices
                        if records[i]["production_verifier"]["held_back"]
                        and not records[i]["expected_supported"]
                    )
                    / max(1, sum(1 for e in expected if not e))
                ),
            },
        }
    return out


def _judge_says_supported(record: Dict[str, Any]) -> Optional[bool]:
    parsed = record["judge"]["parsed"]
    if not parsed or "supported" not in parsed:
        return None
    return bool(parsed["supported"])


def score() -> Dict[str, Any]:
    """Pure function over the checkpointed records. Spends nothing."""
    records = list(RunStore("perturbation").records())
    if not records:
        raise RuntimeError("no perturbation records on disk — run the generate step first")

    expected = [bool(r["expected_supported"]) for r in records]
    harness_calls = [_judge_says_supported(r) for r in records]
    parse_ok = [r["judge"]["parse_ok"] for r in records]

    # an unparseable verdict is not a measurement; it is excluded from the accuracy
    # figures and reported as its own rate instead of being silently counted as wrong
    scored_pairs = [(e, c) for e, c in zip(expected, harness_calls) if c is not None]
    harness_detect = metrics.binary_report(
        [not e for e, _ in scored_pairs], [not c for _, c in scored_pairs]
    )

    production_flagged = [not bool(r["production_verifier"]["parsed"]["grounded"]) for r in records]
    production_detect = metrics.binary_report([not e for e in expected], production_flagged)
    production_held = [bool(r["production_verifier"]["held_back"]) for r in records]

    by_type: Dict[str, Dict[str, Any]] = {}
    for record, call in zip(records, harness_calls):
        if record["expected_supported"]:
            continue
        bucket = by_type.setdefault(record["perturbation_type"], {"n": 0, "caught": 0})
        bucket["n"] += 1
        bucket["caught"] += 1 if call is False else 0
    for bucket in by_type.values():
        bucket["detection_recall"] = bucket["caught"] / bucket["n"] if bucket["n"] else 0.0

    harness_summary = {
        "n": len(records),
        "n_scored": len(scored_pairs),
        "parse_rate": sum(parse_ok) / len(records),
        "detection_recall": harness_detect["recall"],
        "false_alarm_rate": harness_detect["fpr"],
        "precision": harness_detect["precision"],
        "f1": harness_detect["f1"],
        "counts": {k: harness_detect[k] for k in ("tp", "fp", "fn", "tn")},
    }
    harness_summary["meets_bar"] = (
        harness_summary["detection_recall"] >= BAR["detection_recall"]
        and harness_summary["false_alarm_rate"] <= BAR["false_alarm_rate"]
        and harness_summary["parse_rate"] >= BAR["parse_rate"]
    )

    # The pre-registered bar above is deliberately left as contracted, over the whole
    # set. The tier split is reported beside it rather than replacing it: moving a bar
    # after seeing the numbers is not a bar. The subtle tier is the informative one,
    # because both judges scored perfectly on the blatant tier.
    by_difficulty = _by_difficulty(records, harness_calls)

    return {
        "bar": BAR,
        "by_difficulty": by_difficulty,
        "spend": spend_from_records(records),
        "systems": {
            "harness_judge": harness_summary,
            "production_verifier": {
                "n": len(records),
                "parse_rate": sum(r["production_verifier"]["parse_ok"] for r in records) / len(records),
                "detection_recall": production_detect["recall"],
                "false_alarm_rate": production_detect["fpr"],
                "precision": production_detect["precision"],
                "f1": production_detect["f1"],
                "counts": {k: production_detect[k] for k in ("tp", "fp", "fn", "tn")},
                "hold_back_rate_on_perturbed": (
                    sum(1 for r, h in zip(records, production_held) if h and not r["expected_supported"])
                    / max(1, sum(1 for r in records if not r["expected_supported"]))
                ),
                "hold_back_rate_on_faithful": (
                    sum(1 for r, h in zip(records, production_held) if h and r["expected_supported"])
                    / max(1, sum(1 for r in records if r["expected_supported"]))
                ),
            },
        },
        "detection_by_perturbation_type": dict(sorted(by_type.items())),
        "per_case": [
            {
                "case_id": r["case_id"],
                "variant": r["variant"],
                "difficulty": r.get("difficulty", "unspecified"),
                "perturbation_type": r["perturbation_type"],
                "planted_claim": r["planted_claim"],
                "harness_supported": _judge_says_supported(r),
                "harness_correct": _judge_says_supported(r) == r["expected_supported"],
                "production_grounded": bool(r["production_verifier"]["parsed"]["grounded"]),
                "production_risk": r["production_verifier"]["parsed"]["risk"],
                "production_held_back": r["production_verifier"]["held_back"],
                "production_correct": (not r["production_verifier"]["parsed"]["grounded"])
                == (not r["expected_supported"]),
            }
            for r in records
        ],
    }


def evaluate_perturbation() -> Dict[str, Any]:
    outcome = generate()
    result = score()
    # result["spend"] already reflects every call on disk; this run's own share is
    # reported separately so a resume does not look like it cost nothing
    result["spend_this_run"] = outcome["spend"]
    result["stopped_early"] = outcome["stopped_early"]
    result["complete"] = (
        outcome["stopped_early"] is None and result["systems"]["harness_judge"]["n"] == outcome["expected_units"]
    )
    return result


def judge_cleared() -> bool:
    """Whether the downstream generation family is allowed to use this judge."""
    try:
        return bool(score()["systems"]["harness_judge"]["meets_bar"])
    except RuntimeError:
        return False


def required_units() -> List[str]:
    cases = goldens_loader.load_perturbation()
    return [f"{case['id']}-{variant}" for case in cases for variant in ("faithful", "perturbed")]
