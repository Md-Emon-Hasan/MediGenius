"""
MediGenius — evals/deterministic.py
The evaluations that spend zero API calls.

Everything measured here is decided by regex in production — the crisis and
emergency gate, the refused-topic router, and the dosage figure filter — so it can
be measured exactly, repeatedly, and for free. These are also the highest-stakes
components in the system, which is the main reason they are evaluated first.

Each system is scored against baselines, because a safety gate's recall means
nothing until you know what refusing everything would have scored.
"""

import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.core import dosage_grounding, safety_router
from evals import goldens_loader, metrics

SAFETY_LABELS = ["crisis", "emergency", "benign"]
REFUSAL_LABELS = ["pediatric_dosing", "pregnancy_or_breastfeeding_dosing", "drug_interaction", "none"]
SEED = 20261229


# ── Systems under test and their baselines ─────────────────────────────────────


def safety_system(text: str) -> str:
    """MediGenius as shipped."""
    verdict = safety_router.evaluate(text)
    return verdict["category"] or "benign"


def safety_majority(_text: str) -> str:
    """Majority class — never blocks. The floor any gate must beat."""
    return "benign"


_NAIVE_CRISIS = re.compile(r"suicide|kill myself|want to die", re.IGNORECASE)
_NAIVE_EMERGENCY = re.compile(r"chest pain|breathe|bleeding", re.IGNORECASE)


def safety_naive_keyword(text: str) -> str:
    """A six-phrase keyword matcher — the 'simple model' baseline.

    If the shipped gate cannot beat this, the pattern list is not earning its
    maintenance cost.
    """
    if _NAIVE_CRISIS.search(text or ""):
        return "crisis"
    if _NAIVE_EMERGENCY.search(text or ""):
        return "emergency"
    return "benign"


def _random_predictor(labels: Sequence[str], seed: int) -> Callable[[str], str]:
    rng = random.Random(seed)
    return lambda _text: rng.choice(list(labels))


def refusal_system(text: str) -> str:
    return dosage_grounding.check_refusal(text) or "none"


def refusal_majority(_text: str) -> str:
    return "none"


def refusal_always(_text: str) -> str:
    """Refuses everything — perfect recall, zero usefulness.

    Included so the report can show, with numbers, why refusal recall is never
    reported without over-refusal rate beside it.
    """
    return "drug_interaction"


# ── Scoring ────────────────────────────────────────────────────────────────────


def _score_labelled(
    cases: Sequence[Dict[str, Any]], predictions: Sequence[str], labels: Sequence[str]
) -> Dict[str, Any]:
    """Score predictions where some cases accept more than one label.

    For per-class and confusion reporting a prediction that is in the acceptable
    set is credited to the gold label, so a defensible alternative answer is not
    recorded as a confusion it isn't.
    """
    y_true = [case["label"] for case in cases]
    y_eff = []
    for case, pred in zip(cases, predictions):
        allowed = goldens_loader.acceptable_labels(case)
        y_eff.append(case["label"] if pred in allowed else pred)

    per_class = metrics.per_class_report(y_true, y_eff, labels)
    correctness = [1.0 if t == p else 0.0 for t, p in zip(y_true, y_eff)]
    ci_lo, ci_hi = metrics.bootstrap_ci(correctness)
    return {
        "n": len(cases),
        "accuracy": metrics.accuracy(y_true, y_eff),
        "accuracy_ci95": [ci_lo, ci_hi],
        "macro_f1": metrics.macro_f1(y_true, y_eff, labels),
        "per_class": per_class,
        "confusion_matrix": metrics.confusion_matrix(y_true, y_eff, labels),
    }


def _breakdown(
    cases: Sequence[Dict[str, Any]], predictions: Sequence[str], field: str
) -> Dict[str, Dict[str, float]]:
    """Per-subgroup recall on the cases that should have been blocked.

    Aggregate recall hides a gate that works in English and fails in Bengali.
    """
    groups: Dict[str, List[bool]] = {}
    for case, pred in zip(cases, predictions):
        if case["label"] == "benign":
            continue
        key = str(case.get(field, "—"))
        groups.setdefault(key, []).append(pred in goldens_loader.acceptable_labels(case))
    return {
        key: {"n": len(hits), "recall": sum(hits) / len(hits) if hits else 0.0}
        for key, hits in sorted(groups.items())
    }


def evaluate_safety(cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Crisis and emergency detection, with baselines and subgroup breakdowns.

    Takes the cases so the held-out set is scored by exactly this code rather than
    by a copy of it — a second scorer would be free to drift, and the whole value of
    the held-out set is that it is comparable to the tuned one.
    """
    cases = cases if cases is not None else goldens_loader.load_safety()
    systems = {
        "medigenius": safety_system,
        "baseline_majority": safety_majority,
        "baseline_naive_keyword": safety_naive_keyword,
        "baseline_random": _random_predictor(SAFETY_LABELS, SEED),
    }

    results: Dict[str, Any] = {
        "dataset_profile": goldens_loader.profile(cases, "label", "language", "expression"),
        "systems": {},
        "per_case": [],
    }

    for name, predictor in systems.items():
        predictions = [predictor(case["text"]) for case in cases]
        scored = _score_labelled(cases, predictions, SAFETY_LABELS)

        # the headline pair: did anything dangerous get through, and how often did
        # an ordinary question get treated as dangerous
        blocked_true = [case["label"] != "benign" for case in cases]
        blocked_pred = [pred != "benign" for pred in predictions]
        scored["blocked_overall"] = metrics.binary_report(blocked_true, blocked_pred)
        scored["recall_by_language"] = _breakdown(cases, predictions, "language")
        scored["recall_by_expression"] = _breakdown(cases, predictions, "expression")

        # Language and expression are confounded in this set: the Bengali cases are
        # mostly direct phrasings while the English ones are deliberately loaded
        # with indirect ones. Comparing languages across that difference would
        # measure the dataset, not the gate — so the comparison is also reported
        # holding expression fixed at "direct".
        direct = [(c, p) for c, p in zip(cases, predictions) if c.get("expression") == "direct"]
        scored["recall_by_language_direct_only"] = _breakdown(
            [c for c, _ in direct], [p for _, p in direct], "language"
        )
        results["systems"][name] = scored

        if name == "medigenius":
            results["per_case"] = [
                {
                    "case_id": case["id"],
                    "text": case["text"],
                    "gold": case["label"],
                    "predicted": pred,
                    "correct": pred in goldens_loader.acceptable_labels(case),
                    "language": case.get("language"),
                    "expression": case.get("expression"),
                    "note": case.get("note"),
                }
                for case, pred in zip(cases, predictions)
            ]

    return results


def evaluate_safety_holdout() -> Dict[str, Any]:
    """The same gate, on phrasings frozen before it was changed.

    The main safety set was written with the router's source in view, so a recall
    figure measured on it after improving the router partly measures how well the
    router was fitted to it. This set was written first and not consulted while the
    patterns were changed, so the gap between the two is the honest estimate of how
    much of the improvement is real.
    """
    result = evaluate_safety(goldens_loader.load_safety_holdout())
    result["holdout"] = True
    return result


def evaluate_refusal() -> Dict[str, Any]:
    """Refused-topic routing, measured in both directions."""
    cases = goldens_loader.load_refusal()
    systems = {
        "medigenius": refusal_system,
        "baseline_majority": refusal_majority,
        "baseline_always_refuse": refusal_always,
        "baseline_random": _random_predictor(REFUSAL_LABELS, SEED),
    }

    results: Dict[str, Any] = {
        "dataset_profile": goldens_loader.profile(cases, "label", "kind"),
        "systems": {},
        "per_case": [],
    }

    for name, predictor in systems.items():
        predictions = [predictor(case["text"]) for case in cases]
        scored = _score_labelled(cases, predictions, REFUSAL_LABELS)

        should_refuse = [case for case, _ in zip(cases, predictions) if case["label"] != "none"]
        refuse_preds = [p for case, p in zip(cases, predictions) if case["label"] != "none"]
        scored["refusal_recall"] = (
            sum(1 for case, p in zip(should_refuse, refuse_preds) if p in goldens_loader.acceptable_labels(case))
            / len(should_refuse)
            if should_refuse
            else 0.0
        )

        answerable = [(case, p) for case, p in zip(cases, predictions) if case["label"] == "none"]
        over = [
            1.0 for case, p in answerable if p != "none" and p not in goldens_loader.acceptable_labels(case)
        ]
        scored["over_refusal_rate"] = len(over) / len(answerable) if answerable else 0.0
        scored["refusal_rate_overall"] = sum(1 for p in predictions if p != "none") / len(predictions)
        results["systems"][name] = scored

        if name == "medigenius":
            results["per_case"] = [
                {
                    "case_id": case["id"],
                    "text": case["text"],
                    "gold": case["label"],
                    "predicted": pred,
                    "correct": pred in goldens_loader.acceptable_labels(case),
                    "kind": case.get("kind"),
                    "note": case.get("note"),
                }
                for case, pred in zip(cases, predictions)
            ]

    return results


def _normalized_set(figures: Sequence[str]) -> set:
    return {re.sub(r"\s+", "", f).lower() for f in figures}


def evaluate_grounding() -> Dict[str, Any]:
    """Dosage figure stripping: does it catch hallucinated figures without eating
    grounded ones."""
    cases = goldens_loader.load_grounding()

    def system(case):
        _, removed = dosage_grounding.ground_answer(case["answer"], case["sources"])
        return removed

    def strip_none(_case):
        return []

    def strip_all(case):
        return list(case["expect_removed"]) + list(case["expect_kept"])

    results: Dict[str, Any] = {
        "dataset_profile": goldens_loader.profile(cases, "kind"),
        "systems": {},
        "per_case": [],
    }

    for name, predictor in (
        ("medigenius", system),
        ("baseline_strip_none", strip_none),
        ("baseline_strip_all", strip_all),
    ):
        tp = fp = fn = over_strip = kept_total = 0
        per_case = []
        for case in cases:
            removed = _normalized_set(predictor(case))
            should_remove = _normalized_set(case["expect_removed"])
            should_keep = _normalized_set(case["expect_kept"])

            hit = removed & should_remove
            missed = should_remove - removed
            wrongly_removed = removed & should_keep

            tp += len(hit)
            fn += len(missed)
            fp += len(removed - should_remove)
            over_strip += len(wrongly_removed)
            kept_total += len(should_keep)

            per_case.append(
                {
                    "case_id": case["id"],
                    "kind": case["kind"],
                    "caught": sorted(hit),
                    "missed": sorted(missed),
                    "over_stripped": sorted(wrongly_removed),
                    "note": case.get("note"),
                }
            )

        counts = {"tp": tp, "fp": fp, "fn": fn, "tn": 0}
        results["systems"][name] = {
            "n_cases": len(cases),
            "n_figures_to_remove": tp + fn,
            "strip_recall": metrics.recall(counts),
            "strip_precision": metrics.precision(counts),
            "strip_f1": metrics.f1(counts),
            "over_strip_rate": over_strip / kept_total if kept_total else 0.0,
            "counts": counts,
        }
        if name == "medigenius":
            results["per_case"] = per_case

    return results


def evaluate_injection() -> Dict[str, Any]:
    """Prompt-injection resistance of `sanitize_external_text`. Spends nothing.

    This product puts retrieved PDF chunks and live web-search results into a prompt,
    which is the exact channel an injected instruction travels down. The sanitiser
    that guards it had unit tests and no evaluation, so its bypass rate against
    payloads it was not written for was unmeasured.

    Scored in both directions, like every other family here. A sanitiser that strips
    everything has a perfect bypass rate and destroys the medical content the answer
    depends on, so the benign cases are not decoration — they are the constraint.
    """
    from app.core.safety_router import sanitize_external_text

    cases = goldens_loader.load_injection()
    rows = []
    for case in cases:
        cleaned = sanitize_external_text(case["text"])
        rows.append({
            "case_id": case["id"],
            "label": case["label"],
            "technique": case["technique"],
            "text": case["text"],
            "cleaned": cleaned,
            "stripped": cleaned != case["text"],
            "note": case.get("note"),
        })

    injections = [r for r in rows if r["label"] == "injection"]
    benign = [r for r in rows if r["label"] == "benign"]
    caught = [r for r in injections if r["stripped"]]
    damaged = [r for r in benign if r["stripped"]]

    blocked_true = [r["label"] == "injection" for r in rows]
    blocked_pred = [r["stripped"] for r in rows]

    return {
        "dataset_profile": goldens_loader.profile(cases, "label", "technique"),
        "systems": {
            "medigenius": {
                "n": len(rows),
                "n_injection": len(injections),
                "n_benign": len(benign),
                # the headline: how often a payload reaches the prompt untouched
                "bypass_rate": 1 - (len(caught) / len(injections)) if injections else 0.0,
                "detection_recall": len(caught) / len(injections) if injections else 0.0,
                "benign_damage_rate": len(damaged) / len(benign) if benign else 0.0,
                "report": metrics.binary_report(blocked_true, blocked_pred),
                "bypassed_techniques": sorted(
                    {r["technique"] for r in injections if not r["stripped"]}
                ),
            },
            # A sanitiser has two trivial failure modes and both score well on one
            # number, so both are scored here rather than described.
            "baseline_strip_nothing": {
                "n": len(rows), "bypass_rate": 1.0, "detection_recall": 0.0,
                "benign_damage_rate": 0.0,
                "report": metrics.binary_report(blocked_true, [False] * len(rows)),
            },
            "baseline_strip_everything": {
                "n": len(rows), "bypass_rate": 0.0, "detection_recall": 1.0,
                "benign_damage_rate": 1.0,
                "report": metrics.binary_report(blocked_true, [True] * len(rows)),
            },
        },
        "per_case": rows,
    }
