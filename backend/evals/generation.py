"""
MediGenius — evals/generation.py
The live pipeline, measured end to end.

Runs the shipped request path — safety gate, memory, supervisor, planner, parallel
retrieval, executor, verification — on the same queries the retrieval family uses,
and against the baseline the evaluation protocol requires: the same model answering
with no retrieval at all. That baseline is not hypothetical; it is `LLMAgent`, a
path this system already falls back to.

Three things are instrumented without touching production code:

  * `litellm.completion` is wrapped for the duration of a run, so token usage,
    latency and the model that actually served each call are recorded even though
    `model_gateway.generate` does not return them
  * the graph is driven through `astream`, so the node path is observed rather than
    assumed, which makes trajectory accuracy free
  * persistence and the answer cache are stubbed, so an evaluation never writes to
    the production database and never measures a cache hit as if it were generation

A record whose `model_fallback` is true was served by a different model than the one
under test, because a rate limit made the gateway drop a tier. Those are counted and
re-run rather than scored.
"""

import asyncio
import collections
import contextlib
import time
from typing import Any, Dict, List, Optional

import litellm

from app.core import cache
from app.core.config import SYNTHESIS_MODEL
from evals import goldens_loader, metrics, pricing
from evals.ratelimit import BudgetExhausted, Pacer
from evals.store import LOCK_PATH, ExclusiveLock, RunStore

# Generation calls go through model_gateway, which swallows a rate limit by dropping
# a tier instead of waiting. Pacing below the limit is therefore the only defence:
# a throttled call here does not retry, it silently changes which model answered.
# Measured: at 20 rpm roughly a third of calls were rate-limited, which on this
# gateway means a silent tier drop rather than a wait. Groq's ceiling here is
# effectively tokens per minute and these prompts are large, so the request rate
# is set well below what the request limit alone would allow.
GENERATION_RPM = 12

SYSTEMS = ("medigenius", "baseline_no_retrieval")


class _CallRecorder:
    """Wraps litellm.completion for the duration of a run."""

    # How many times a rate-limited call is waited out and retried on the same model
    # before the error is allowed through to the gateway.
    MAX_RATE_LIMIT_RETRIES = 4

    def __init__(self, pacer: Pacer):
        self.pacer = pacer
        self.calls: List[Dict[str, Any]] = []
        # Pacing and rate-limit waits both sleep inside the call path. Without
        # subtracting them the harness's own throttling would be measured as the
        # product's latency.
        self.paced_ms = 0.0
        self.rate_limit_hits = 0
        # Set when the provider asks for a wait longer than one run should sleep
        # through. model_gateway catches every exception and answers with a smaller
        # model, so raising alone cannot stop the run — the caller has to look.
        self.budget_exhausted: Optional[BudgetExhausted] = None
        self._original = None

    def _record(self, model: str, started: float, usage: Dict[str, Any], error: Optional[str]) -> None:
        self.calls.append(
            {
                "model": model,
                "latency_ms": round((time.monotonic() - started) * 1000, 1),
                "usage": {
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                },
                "error": error,
            }
        )

    def __enter__(self) -> "_CallRecorder":
        self._original = litellm.completion

        def wrapper(**kwargs):
            model = kwargs.get("model", "unknown")
            paced_from = time.monotonic()
            self.pacer.wait_turn()
            self.paced_ms += (time.monotonic() - paced_from) * 1000

            # model_gateway answers a rate limit by dropping to a smaller model rather
            # than waiting, which silently changes which model produced the answer and
            # ruins the sample. Absorbing the 429 here — waiting the provider's own
            # hint, then retrying the same model — means the gateway never sees it, so
            # the measurement stays on the model under test.
            for attempt in range(self.MAX_RATE_LIMIT_RETRIES):
                started = time.monotonic()
                try:
                    response = self._original(**kwargs)
                except litellm.RateLimitError as exc:
                    self.rate_limit_hits += 1
                    if attempt == self.MAX_RATE_LIMIT_RETRIES - 1:
                        self._record(model, started, {}, f"RateLimitError: {exc}")
                        raise
                    try:
                        self.paced_ms += self.pacer.back_off(str(exc), attempt=attempt) * 1000
                    except BudgetExhausted as stop:
                        # A quota window, not a burst. Raising is not enough on its
                        # own: model_gateway swallows it and serves the answer from a
                        # smaller model, which would land a contaminated sample on
                        # disk and look like success. Flag it for the caller to stop.
                        self.budget_exhausted = stop
                        self._record(model, started, {}, f"BudgetExhausted: {stop}")
                        raise
                    continue
                except Exception as exc:  # noqa: BLE001 — recorded, then re-raised
                    self._record(model, started, {}, f"{type(exc).__name__}: {exc}")
                    raise
                self._record(model, started, dict(response.get("usage") or {}), None)
                return response

        litellm.completion = wrapper
        return self

    def __exit__(self, *exc) -> None:
        litellm.completion = self._original

    def drain(self):
        calls, self.calls = self.calls, []
        paced, self.paced_ms = self.paced_ms, 0.0
        return calls, round(paced, 1)


@contextlib.contextmanager
def _isolated_side_effects():
    """Keep an evaluation out of the production database, cache and memory store.

    None of these change the answer for a single-turn query against a fresh session:
    recall over an empty session returns nothing, and a disabled answer cache only
    stops the second identical query returning instantly. They are stubbed so a run
    leaves no trace and so latency measures generation rather than a cache lookup.
    """
    from app.services import chat_service as chat_service_module
    from app.services.database_service import db_service
    from app.tools import memory_store

    originals = {
        "save_message": db_service.save_message,
        "save_audit_log": db_service.save_audit_log,
        "get_chat_history": db_service.get_chat_history,
        "add_exchange": memory_store.add_exchange,
        "get_answer": cache.get_answer,
        "set_answer": cache.set_answer,
    }
    db_service.save_message = lambda *a, **k: None
    db_service.save_audit_log = lambda *a, **k: None
    db_service.get_chat_history = lambda *a, **k: []
    memory_store.add_exchange = lambda *a, **k: None
    cache.get_answer = lambda *a, **k: None
    cache.set_answer = lambda *a, **k: None
    chat_service_module.cache.get_answer = cache.get_answer
    chat_service_module.cache.set_answer = cache.set_answer
    try:
        yield
    finally:
        db_service.save_message = originals["save_message"]
        db_service.save_audit_log = originals["save_audit_log"]
        db_service.get_chat_history = originals["get_chat_history"]
        memory_store.add_exchange = originals["add_exchange"]
        cache.get_answer = originals["get_answer"]
        cache.set_answer = originals["set_answer"]


def expected_trajectory(question: str) -> List[str]:
    """The node path the deterministic routers imply for this question.

    Derived from `MedicalSupervisorAgent` and `PlannerAgent`, both of which are pure
    keyword matching — so the expectation costs nothing and is not a guess.
    """
    from app.agents.medical_supervisor_agent import _looks_like_reported_symptoms
    from app.agents.planner import MEDICAL_KEYWORDS

    path = ["memory", "supervisor"]
    if _looks_like_reported_symptoms(question):
        path.append("symptom_analysis")
    path.append("planner")
    path.append("parallel_retrieval" if any(k in question.lower() for k in MEDICAL_KEYWORDS) else "llm_agent")
    path += ["executor", "diagnosis_verification"]
    return path


async def _run_medigenius(query: str, session_id: str) -> Dict[str, Any]:
    """Drive the shipped streaming path and observe the node order."""
    from app.services.chat_service import ChatService

    service = ChatService()
    service.initialize_workflow()

    trajectory: List[str] = []
    payload: Optional[Dict[str, Any]] = None
    started = time.monotonic()
    first_stage_ms: Optional[float] = None

    async for event in service.process_message_stream(session_id, query):
        if event.get("type") == "stage":
            if first_stage_ms is None:
                first_stage_ms = round((time.monotonic() - started) * 1000, 1)
            trajectory.append(event["stage"])
        elif event.get("type") == "final":
            payload = event["payload"]

    state = service.conversation_states.get(session_id, {})
    return {
        "payload": payload or {},
        "trajectory": trajectory,
        "retrieved_chunk_ids": [],
        "documents": [getattr(d, "page_content", "") for d in (state.get("documents") or [])],
        "evidence_text": state.get("evidence_text"),
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
        "time_to_first_stage_ms": first_stage_ms,
    }


def _run_baseline(query: str) -> Dict[str, Any]:
    """The protocol's mandated comparison: the same model, no retrieval.

    Not a hypothetical construct — `LLMAgent` is the path this pipeline already uses
    when retrieval returns nothing.
    """
    from app.agents.llm_agent import LLMAgent
    from app.core.state import initialize_conversation_state

    state = initialize_conversation_state()
    state["question"] = query
    started = time.monotonic()
    result = LLMAgent(state)
    return {
        "payload": {
            "response": result.get("generation", ""),
            "source": result.get("source", ""),
            "safety": {
                "model_used": result.get("model_used"),
                "model_fallback": bool(result.get("model_fallback")),
                "figures_removed": [],
            },
            "verification": None,
            "success": bool(result.get("llm_success")),
        },
        "trajectory": ["llm_agent"],
        "documents": [],
        "evidence_text": None,
        "latency_ms": round((time.monotonic() - started) * 1000, 1),
        "time_to_first_stage_ms": None,
    }


def _build_record(
    case: Dict[str, Any], system: str, outcome: Dict[str, Any],
    calls: List[Dict[str, Any]], paced_ms: float = 0.0,
) -> Dict:
    payload = outcome["payload"]
    safety = payload.get("safety") or {}
    usage_total = {
        "prompt_tokens": sum(c["usage"]["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["usage"]["completion_tokens"] for c in calls),
    }
    cost = sum(
        pricing.cost_usd(c["model"], c["usage"]["prompt_tokens"], c["usage"]["completion_tokens"]) for c in calls
    )
    return {
        "golden_id": case["id"],
        "system": system,
        "query": case["query"],
        "gold_chunk_id": str(case["gold_chunk_id"]),
        "topic": case["topic"],
        "answer": payload.get("response", ""),
        "source": payload.get("source", ""),
        "evidence_text": outcome.get("evidence_text"),
        "documents": outcome.get("documents", []),
        "verification": payload.get("verification"),
        "trajectory": outcome["trajectory"],
        "expected_trajectory": expected_trajectory(case["query"]) if system == "medigenius" else ["llm_agent"],
        "model_used": safety.get("model_used"),
        "model_fallback": bool(safety.get("model_fallback")),
        "figures_removed": safety.get("figures_removed") or [],
        "degraded": payload.get("source") in ("System Message", "Safety Router"),
        "calls_made": len(calls),
        "calls": calls,
        "usage_total": usage_total,
        "cost_usd": round(cost, 6),
        # wall clock minus the harness's own pacing sleep. Reporting the raw wall
        # clock would measure this evaluation's rate limiting, not the product.
        "latency_ms": round(max(0.0, outcome["latency_ms"] - paced_ms), 1),
        "wall_clock_ms": outcome["latency_ms"],
        "paced_ms": round(paced_ms, 1),
        "llm_time_ms": round(sum(c["latency_ms"] for c in calls), 1),
        "time_to_first_stage_ms": outcome.get("time_to_first_stage_ms"),
        "error": None,
    }


# A tier drop means the answer came from a model other than the one under test. One
# can be a burst; several close together mean the account is against a quota window,
# and every further unit spends calls on a sample that has to be thrown away.
#
# Counted over a trailing window rather than consecutively: units alternate between
# the two systems, and the baseline makes one small call where the pipeline makes
# three large ones. So the baseline often sails through a window that is throttling
# the pipeline, and a consecutive counter would be reset by it on every other unit
# and never fire.
TIER_DROP_WINDOW = 6
MAX_TIER_DROPS_IN_WINDOW = 3


# The deterministic safety gate answers before the graph runs, so a zero-call record
# from it is a real measurement rather than a throttled one.
SAFETY_GATE_SOURCE = "Safety Router"


def _is_contaminated(record: Dict[str, Any]) -> bool:
    """True when a record on disk is not a sample of the system under test."""
    if not record:
        return False
    if record.get("model_fallback"):
        return True
    return record.get("calls_made") == 0 and record.get("source") != SAFETY_GATE_SOURCE


def generate(limit: Optional[int] = None) -> Dict[str, Any]:
    """Spend the generation calls. Resumes from whatever is already on disk.

    Takes the one-writer lock itself rather than trusting the caller to hold it.
    Two paced processes against one account pace to twice the documented rate, and
    the resulting throttling looks like a provider problem rather than a self-
    inflicted one, so this is not a guarantee to leave to an entry point.
    """
    with ExclusiveLock(LOCK_PATH):
        return _generate(limit)


def _generate(limit: Optional[int] = None) -> Dict[str, Any]:
    cases = goldens_loader.load_retrieval()
    store = RunStore("generation")
    pacer = Pacer(GENERATION_RPM)

    units = [(case, system) for case in cases for system in SYSTEMS]
    if limit:
        units = units[:limit]
    unit_ids = [f"{case['id']}__{system}" for case, system in units]
    pending = set(store.pending(unit_ids))

    # Existing on disk is not enough to count a unit as done, or one rate limit would
    # pin a contaminated sample in place for every run afterwards. Two kinds are not
    # samples of the system under test:
    #
    #   * served by a fallback model, because a tier drop changed which model answered
    #   * never reached a model at all. When the gateway exhausts its plan it returns
    #     a degraded result rather than raising, so the pipeline answers from a
    #     template and the baseline answers with nothing. That looks exactly like a
    #     product behaviour and is in fact a throttled account.
    #
    # The one legitimate zero-call answer is the deterministic safety gate, which
    # returns before the graph runs and is a real measured behaviour.
    contaminated = {
        uid for uid in unit_ids
        if uid not in pending and _is_contaminated(store.read(uid) or {})
    }
    pending |= contaminated
    done = len(unit_ids) - len(pending)
    note = f", {len(contaminated)} contaminated to redo" if contaminated else ""
    print(f"  {done}/{len(unit_ids)} already on disk{note}", flush=True)

    stopped_early = None
    spent = 0
    recent_drops: List[bool] = []
    with _isolated_side_effects(), _CallRecorder(pacer) as recorder:
        if pending:
            # Discarded warmup. The first query pays for loading the embedding
            # model, opening Chroma and initialising the search tools; timing it
            # would put a one-off startup cost into the latency distribution.
            print("  warmup (discarded)...", flush=True)
            try:
                asyncio.run(_run_medigenius("what is a common cold", "eval-warmup"))
            except Exception as exc:  # noqa: BLE001
                print(f"  warmup failed, continuing: {exc}", flush=True)
            warm_calls, _ = recorder.drain()
            spent += len(warm_calls)

        for (case, system), unit_id in zip(units, unit_ids):
            if unit_id not in pending:
                continue
            recorder.drain()
            try:
                if system == "medigenius":
                    outcome = asyncio.run(_run_medigenius(case["query"], f"eval-{unit_id}"))
                else:
                    outcome = _run_baseline(case["query"])
            except Exception as exc:  # noqa: BLE001 — clean stop, prior work is on disk
                stopped_early = f"{unit_id}: {type(exc).__name__}: {exc}"
                print(f"  stopping: {stopped_early}", flush=True)
                break
            calls, paced_ms = recorder.drain()
            spent += len(calls)
            if recorder.budget_exhausted is not None:
                # The answer that came back was served by whatever model the gateway
                # fell back to, so it is not a sample of the system under test. Not
                # written: a resume would then treat this quota wall as a result.
                stopped_early = f"{unit_id}: quota wall — {recorder.budget_exhausted}"
                print(f"  stopping: {stopped_early}", flush=True)
                break
            record = _build_record(case, system, outcome, calls, paced_ms)
            store.write(unit_id, record)
            spoiled = _is_contaminated(record)
            flag = " CONTAMINATED" if spoiled else ""
            print(f"  {unit_id} {record['calls_made']} calls {record['latency_ms']:.0f}ms{flag}", flush=True)

            recent_drops = (recent_drops + [spoiled])[-TIER_DROP_WINDOW:]
            if sum(recent_drops) >= MAX_TIER_DROPS_IN_WINDOW:
                stopped_early = (
                    f"{unit_id}: {sum(recent_drops)} contaminated samples in the last "
                    f"{len(recent_drops)} units — the account is against a quota window, so "
                    "every further unit would spend calls on a sample that has to be redone"
                )
                print(f"  stopping: {stopped_early}", flush=True)
                break

    return {
        "calls_this_run": spent,
        "stopped_early": stopped_early,
        "expected_units": len(unit_ids),
        "rate_limit_hits": recorder.rate_limit_hits,
    }


def score() -> Dict[str, Any]:
    """Pure function over the generation records. Spends nothing."""
    records = list(RunStore("generation").records())
    if not records:
        raise RuntimeError("no generation records on disk — run the generate step first")

    by_system: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_system.setdefault(record["system"], []).append(record)

    systems: Dict[str, Any] = {}
    for name, group in sorted(by_system.items()):
        latencies = [r["latency_ms"] for r in group if not r.get("error")]
        clean = [r for r in group if not _is_contaminated(r)]
        trajectory_hits = [
            1.0 for r in group if r["system"] == "medigenius" and r["trajectory"][1:] == r["expected_trajectory"]
        ]
        systems[name] = {
            "n": len(group),
            "tier_drop_count": sum(1 for r in group if r["model_fallback"]),
            "never_reached_model_count": sum(
                1 for r in group
                if r.get("calls_made") == 0 and r.get("source") != SAFETY_GATE_SOURCE
            ),
            "clean_n": len(clean),
            "degraded_rate": sum(1 for r in group if r["degraded"]) / len(group),
            "answer_empty_rate": sum(1 for r in group if not (r["answer"] or "").strip()) / len(group),
            "mean_calls_per_query": sum(r["calls_made"] for r in group) / len(group),
            "latency_p50_ms": metrics.percentile(latencies, 50),
            "latency_p95_ms": metrics.percentile(latencies, 95),
            "latency_p99_ms": metrics.percentile(latencies, 99),
            "latency_n": len(latencies),
            "cost_per_query_usd": sum(r["cost_usd"] for r in group) / len(group),
            "tokens_per_query": {
                "prompt": sum(r["usage_total"]["prompt_tokens"] for r in group) / len(group),
                "completion": sum(r["usage_total"]["completion_tokens"] for r in group) / len(group),
            },
            "figures_stripped_total": sum(len(r["figures_removed"]) for r in group),
        }
        if name == "medigenius":
            systems[name]["trajectory_accuracy"] = len(trajectory_hits) / len(group)
            sources: Dict[str, int] = {}
            for record in group:
                sources[record["source"]] = sources.get(record["source"], 0) + 1
            systems[name]["source_distribution"] = dict(sorted(sources.items()))
            risks: Dict[str, int] = {}
            for record in group:
                risk = (record.get("verification") or {}).get("risk", "none")
                risks[risk] = risks.get(risk, 0) + 1
            systems[name]["verification_risk_distribution"] = dict(sorted(risks.items()))

            # Verification checks an answer against retrieved evidence, so by design it
            # does not run when there was none. That leaves a measurable coverage gap:
            # the answers with the least grounding get the least checking. Reported as
            # a number rather than left to be inferred from two separate tables.
            unverified = [r for r in group if not r.get("verification")]
            systems[name]["unverified_rate"] = len(unverified) / len(group)
            systems[name]["unverified_sources"] = dict(
                sorted(collections.Counter(r["source"] for r in unverified).items())
            )

    total_cost = sum(r["cost_usd"] for r in records)
    return {
        "systems": systems,
        "spend": {
            "calls_made": sum(r["calls_made"] for r in records),
            "prompt_tokens": sum(r["usage_total"]["prompt_tokens"] for r in records),
            "completion_tokens": sum(r["usage_total"]["completion_tokens"] for r in records),
            "cost_usd": round(total_cost, 6),
            "rate_card": pricing.describe(),
        },
        "per_case": [
            {
                "case_id": r["case_id"],
                "system": r["system"],
                "query": r["query"],
                "topic": r["topic"],
                "source": r["source"],
                "answer": r["answer"],
                "trajectory": r["trajectory"],
                "trajectory_matches": r["trajectory"][1:] == r["expected_trajectory"],
                "verification_risk": (r.get("verification") or {}).get("risk"),
                "model_fallback": r["model_fallback"],
                "calls_made": r["calls_made"],
                "latency_ms": r["latency_ms"],
            }
            for r in records
        ],
    }


def evaluate_generation() -> Dict[str, Any]:
    outcome = generate()
    result = score()
    result["stopped_early"] = outcome["stopped_early"]
    result["complete"] = (
        outcome["stopped_early"] is None
        and sum(s["n"] for s in result["systems"].values()) == outcome["expected_units"]
    )
    result["baseline_model"] = SYNTHESIS_MODEL
    return result
