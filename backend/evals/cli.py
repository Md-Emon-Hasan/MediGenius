"""
MediGenius — evals/cli.py
Single entrypoint for the evaluation suite.

    python -m evals.cli deterministic    # zero API calls: safety, refusal, grounding
    python -m evals.cli retrieval        # zero API calls: dense vs BM25 vs random
    python -m evals.cli offline          # everything above — still zero API calls
    python -m evals.cli report           # rebuild reports from raw/ — zero API calls
    python -m evals.cli --force-unlock   # clear a lock left by a killed run

Scoring is always a pure function over reports/raw/, so a bug found in a metric is
fixed and recomputed with `report` — never by paying for the generation again.
"""

import argparse
import contextlib
import json
import os
import sys
import time
from typing import Any, Dict

from evals import (
    aligned,
    deterministic,
    generation,
    judgement,
    perturbation,
    report,
    retrieval,
)
from evals.store import (
    LOCK_PATH,
    REPORTS_DIR,
    ExclusiveLock,
    LockHeld,
    atomic_write_json,
)

RESULTS_PATH = os.path.join(REPORTS_DIR, "evaluation_results.json")

DETERMINISTIC_FAMILIES = {
    "safety": deterministic.evaluate_safety,
    "safety_holdout": deterministic.evaluate_safety_holdout,
    "refusal": deterministic.evaluate_refusal,
    "grounding": deterministic.evaluate_grounding,
    "injection": deterministic.evaluate_injection,
}

# Separate because it loads the embedding model and the Chroma index, so it takes
# seconds rather than milliseconds — still no API calls.
RETRIEVAL_FAMILIES = {"retrieval": retrieval.evaluate_retrieval}

# Spends API calls. Checkpointed per unit, so a rerun resumes rather than
# re-paying; once every unit is on disk this costs nothing.
JUDGED_FAMILIES = {"perturbation": perturbation.evaluate_perturbation}

# The live pipeline and the judging of its output. Generation must land before
# judgement, since judgement reads the generation records.
GENERATION_FAMILIES = {"generation": generation.evaluate_generation}
JUDGEMENT_FAMILIES = {"judgement": judgement.evaluate_judgement}

# RAGAS/DeepEval-aligned metrics over the records the generation family left on disk.
ALIGNED_FAMILIES = {"aligned": aligned.evaluate_aligned}


def _git_sha() -> str:
    """Provenance: which commit produced these numbers.

    A dirty tree is marked, because quoting a bare commit for numbers produced by
    uncommitted code attributes them to a state that never produced them.
    """
    import subprocess

    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        ).stdout.strip()
        if not sha:
            return "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _load_results() -> Dict[str, Any]:
    if os.path.exists(RESULTS_PATH):
        with contextlib.suppress(OSError, ValueError), open(RESULTS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def run_families(families) -> int:
    """Run the named zero-API-call families and persist raw records and scores."""
    results = _load_results()
    results.setdefault("meta", {})
    started = time.monotonic()
    failures = []

    for name, fn in families.items():
        print(f"[{name}] running...", flush=True)
        try:
            family_result = fn()
        except Exception as exc:  # noqa: BLE001 — one broken family must not lose the others
            print(f"[{name}] FAILED: {exc}", file=sys.stderr, flush=True)
            failures.append((name, str(exc)))
            continue

        # raw per-case records land on disk before anything is aggregated, so a
        # crash mid-suite still leaves the completed families fully recoverable
        # leading underscore keeps the aggregate out of RunStore.records(), which
        # treats every other .json in this directory as one checkpointed unit
        atomic_write_json(
            os.path.join(REPORTS_DIR, "raw", name, "_per_case.json"), family_result["per_case"]
        )
        results[name] = family_result
        print(f"[{name}] done — {len(family_result['per_case'])} cases", flush=True)

    # Results accumulate across partial runs, so stale keys from an earlier shape of
    # this metadata would otherwise linger and describe a run that no longer exists.
    for legacy in ("deterministic_seconds", "deterministic_families_failed"):
        results["meta"].pop(legacy, None)

    previously_failed = [f for f in results["meta"].get("families_failed", []) if f not in families]
    results["meta"].update(
        {
            "git_sha": _git_sha(),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "offline_seconds": round(time.monotonic() - started, 2),
            # recovered from the records on disk, so a resumed run does not report
            # zero calls for work that really was paid for
            "llm_calls_spent": sum(
                (results.get(name, {}).get("spend") or {}).get("calls_made", 0)
                for name in results
                if name != "meta"
            ),
            "llm_cost_usd": round(
                sum(
                    (results.get(name, {}).get("spend") or {}).get("cost_usd", 0.0)
                    for name in results
                    if name != "meta"
                ),
                6,
            ),
            "families_failed": previously_failed + [name for name, _ in failures],
        }
    )
    atomic_write_json(RESULTS_PATH, results)
    print(f"\nwrote {RESULTS_PATH}")

    report.write_markdown(results)
    print(f"wrote {os.path.join(REPORTS_DIR, 'EVALUATION.md')}")

    if failures:
        print(f"\n{len(failures)} family/families failed — results are PARTIAL", file=sys.stderr)
        return 1
    return 0


def run_report(_args) -> int:
    """Recompute the markdown report from whatever is already on disk."""
    results = _load_results()
    if not results:
        print(f"no results at {RESULTS_PATH} — run a family first", file=sys.stderr)
        return 1
    report.write_markdown(results)
    print(f"wrote {os.path.join(REPORTS_DIR, 'EVALUATION.md')}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="evals.cli", description="MediGenius evaluation suite")
    parser.add_argument("--force-unlock", action="store_true", help="clear a lock left by a killed run")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("deterministic", help="zero API calls: safety, refusal, grounding")
    sub.add_parser("retrieval", help="zero API calls: dense vs BM25 vs random retrieval")
    sub.add_parser("offline", help="every evaluation that costs no API calls")
    sub.add_parser("perturbation", help="judge validation against construction-derived labels (spends calls)")
    sub.add_parser("generation", help="run the live pipeline vs the no-retrieval baseline (spends calls)")
    sub.add_parser("judgement", help="judge the generated answers (spends calls)")
    sub.add_parser("aligned", help="RAGAS/DeepEval-aligned metrics over existing answers (spends calls)")
    sub.add_parser("all", help="every family, offline first, in dependency order (spends calls)")
    sub.add_parser("report", help="rebuild reports/EVALUATION.md from existing results")

    args = parser.parse_args(argv)

    if args.force_unlock:
        released = ExclusiveLock.force_release(LOCK_PATH)
        print("lock released" if released else "no lock to release")
        if not args.command:
            return 0

    if not args.command:
        parser.print_help()
        return 0

    handlers = {
        "deterministic": lambda: run_families(DETERMINISTIC_FAMILIES),
        "retrieval": lambda: run_families(RETRIEVAL_FAMILIES),
        "offline": lambda: run_families({**DETERMINISTIC_FAMILIES, **RETRIEVAL_FAMILIES}),
        "perturbation": lambda: run_families(JUDGED_FAMILIES),
        "generation": lambda: run_families(GENERATION_FAMILIES),
        "judgement": lambda: run_families(JUDGEMENT_FAMILIES),
        "aligned": lambda: run_families(ALIGNED_FAMILIES),
        "all": lambda: run_families({
            **DETERMINISTIC_FAMILIES, **RETRIEVAL_FAMILIES, **JUDGED_FAMILIES,
            **GENERATION_FAMILIES, **JUDGEMENT_FAMILIES, **ALIGNED_FAMILIES,
        }),
        "report": lambda: run_report(args),
    }
    handler = handlers[args.command]

    try:
        with ExclusiveLock(LOCK_PATH):
            return handler()
    except LockHeld as exc:
        print(f"refusing to run: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # the lock is released by the context manager; everything already written
        # stays on disk and the same command resumes from there
        print("\ninterrupted — completed work is on disk, re-run to resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
