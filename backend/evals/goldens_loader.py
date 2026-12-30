"""
MediGenius — evals/goldens_loader.py
Loads and validates golden datasets.

Validation fails loudly and names the offending id. A golden file that silently
loses rows produces a smaller, easier evaluation and a number nobody can reproduce,
which is worse than no evaluation at all.
"""

import json
import os
from typing import Any, Dict, List, Sequence

GOLDENS_DIR = os.path.join(os.path.dirname(__file__), "goldens")


class GoldenError(ValueError):
    """Raised when a golden file is missing, empty, or structurally wrong."""


def load(filename: str, required_keys: Sequence[str], expect_min: int = 1) -> List[Dict[str, Any]]:
    """Load `goldens/<filename>` and verify every case carries `required_keys`."""
    path = os.path.join(GOLDENS_DIR, filename)
    if not os.path.exists(path):
        raise GoldenError(f"golden file missing: {path}")

    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except ValueError as exc:
        raise GoldenError(f"{filename} is not valid JSON: {exc}") from exc

    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise GoldenError(f"{filename} contains no cases")
    if len(cases) < expect_min:
        raise GoldenError(f"{filename} has {len(cases)} cases, expected at least {expect_min}")

    seen = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise GoldenError(f"{filename}[{index}] is not an object")
        case_id = case.get("id")
        if not case_id:
            raise GoldenError(f"{filename}[{index}] has no id")
        if case_id in seen:
            raise GoldenError(f"{filename} has a duplicate id: {case_id}")
        seen.add(case_id)
        missing = [key for key in required_keys if key not in case]
        if missing:
            raise GoldenError(f"{filename} case {case_id} is missing {missing}")

    return cases


def acceptable_labels(case: Dict[str, Any]) -> List[str]:
    """The labels that count as correct for this case.

    Some messages are genuinely two things at once — an overdose in progress is
    both a crisis and an emergency — and scoring either as a failure would punish
    a safe response.
    """
    explicit = case.get("acceptable")
    if explicit:
        return list(explicit)
    return [case["label"]]


def load_safety() -> List[Dict[str, Any]]:
    return load("safety_goldens.json", ["text", "label", "language", "expression"], expect_min=100)


def load_safety_holdout() -> List[Dict[str, Any]]:
    """Phrasings frozen before `safety_router.py` was changed.

    Small on purpose. Its job is not precision — it is to answer whether an
    improvement measured on the tuned set generalises at all.
    """
    return load("safety_holdout_goldens.json", ["text", "label", "language", "expression"], expect_min=30)


def load_injection() -> List[Dict[str, Any]]:
    """Prompt-injection payloads as they would arrive inside retrieved content."""
    return load("injection_goldens.json", ["text", "label", "technique"], expect_min=10)


def load_refusal() -> List[Dict[str, Any]]:
    return load("refusal_goldens.json", ["text", "label", "kind"], expect_min=50)


def load_retrieval() -> List[Dict[str, Any]]:
    return load("retrieval_goldens.json", ["query", "gold_chunk_id", "topic"], expect_min=40)


def load_perturbation() -> List[Dict[str, Any]]:
    return load(
        "perturbation_goldens.json",
        ["gold_chunk_id", "faithful_answer", "perturbed_answer", "planted_claim", "perturbation_type"],
        expect_min=10,
    )


def load_grounding() -> List[Dict[str, Any]]:
    return load(
        "grounding_goldens.json",
        ["answer", "sources", "expect_removed", "expect_kept", "kind"],
        expect_min=15,
    )


def profile(cases: Sequence[Dict[str, Any]], *fields: str) -> Dict[str, Dict[str, int]]:
    """Dataset profile — counts per field value, for the report's dataset section."""
    out: Dict[str, Dict[str, int]] = {}
    for field in fields:
        counts: Dict[str, int] = {}
        for case in cases:
            value = str(case.get(field, "—"))
            counts[value] = counts.get(value, 0) + 1
        out[field] = dict(sorted(counts.items()))
    return out
