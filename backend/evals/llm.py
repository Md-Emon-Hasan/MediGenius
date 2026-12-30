"""
MediGenius — evals/llm.py
The single place an evaluation spends an API call.

Everything the contract needs from a call — the verbatim response, token usage,
latency, which model actually served it — is captured here and returned as a plain
dict, so the caller writes it straight to disk before any scoring happens.

Rate limits are handled by pacing before the call and by honouring the provider's
own hint after one. A wait longer than a single run should absorb ends the run
cleanly: the checkpoint makes resuming free, and looping on a per-day quota does
not.
"""

import json
import re
import time
from typing import Any, Dict, Optional

import litellm

from app.core.config import GROQ_API_KEY
from evals import pricing
from evals.ratelimit import BudgetExhausted, Pacer

litellm.suppress_debug_info = True

# Groq's documented limits vary by account tier and litellm does not pass the
# rate-limit response headers through, so pacing is set conservatively rather than
# adapted. Being slower than necessary costs minutes; being faster costs the run.
DEFAULT_RPM = 30

MAX_ATTEMPTS = 3

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse a model's JSON reply, tolerating a markdown fence or surrounding prose.

    Deliberately more forgiving than the production parser in
    `diagnosis_verification_sub_agent._parse_verdict`, which calls `json.loads`
    directly. The harness must not score a judge as wrong when the only problem was
    a code fence — and the gap between the two parsers is itself measured, as the
    production parse-failure rate.
    """
    if not text:
        return None
    candidate = text.strip()
    fenced = _FENCE_RE.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(candidate[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None


class Caller:
    """Paced, retry-aware caller that records everything the contract asks for."""

    def __init__(self, requests_per_minute: float = DEFAULT_RPM):
        self.pacer = Pacer(requests_per_minute)
        self.calls_made = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0

    def call(
        self, model: str, prompt: str, max_tokens: int = 900, reasoning_effort: Optional[str] = "low"
    ) -> Dict[str, Any]:
        """One call. Raises BudgetExhausted when the run should stop and resume later."""
        kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        last_error = None

        for attempt in range(MAX_ATTEMPTS):
            self.pacer.wait_turn()
            started = time.monotonic()
            try:
                response = litellm.completion(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    api_key=GROQ_API_KEY,
                    temperature=0.3,
                    max_tokens=max_tokens,
                    **kwargs,
                )
            except litellm.RateLimitError as exc:
                # a BudgetExhausted raised in here is intentional and propagates
                self.pacer.back_off(str(exc), attempt=attempt)
                last_error = f"RateLimitError: {exc}"
                continue
            except BudgetExhausted:
                raise
            except Exception as exc:  # noqa: BLE001 — recorded, not swallowed
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt == MAX_ATTEMPTS - 1:
                    break
                self.pacer.back_off("", attempt=attempt)
                continue

            elapsed_ms = (time.monotonic() - started) * 1000
            self.calls_made += 1
            usage = dict(response.get("usage") or {})
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            details = usage.get("completion_tokens_details")
            reasoning_tokens = int(getattr(details, "reasoning_tokens", None) or 0)

            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.cost_usd += pricing.cost_usd(model, prompt_tokens, completion_tokens)

            return {
                "content": response["choices"][0]["message"]["content"],
                "model_used": model,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    # already inside completion_tokens; recorded for visibility, never re-billed
                    "reasoning_tokens": reasoning_tokens,
                },
                "latency_ms": round(elapsed_ms, 1),
                "error": None,
            }

        return {
            "content": None,
            "model_used": model,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
            "latency_ms": 0.0,
            "error": last_error or "exhausted attempts",
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "calls_made": self.calls_made,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "rate_card": pricing.describe(),
            "throttle_events": self.pacer.throttle_events,
            "seconds_slept_on_limits": round(self.pacer.total_backoff, 1),
        }
