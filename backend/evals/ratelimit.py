"""
MediGenius — evals/ratelimit.py
Proactive pacing and complete retry-hint parsing.

Two rules drive this module:
  * stay under the documented limit rather than discovering it by hitting it
  * when the provider says how long to wait, believe it — and parse the whole
    hint, because "try again in 14m24s" and "7.2s" are the same field

A wait longer than one run should ever sleep through means a per-day quota, not a
per-minute one. Sleeping on that is pointless, so the run exits cleanly and the
checkpoint makes resuming free.
"""

import contextlib
import re
import time
from typing import Optional

# Longest a single wait may block before the run gives up and exits for a resume.
MAX_SINGLE_WAIT_S = 120.0
# Total time a run is allowed to spend asleep on rate limits before exiting.
MAX_TOTAL_BACKOFF_S = 600.0

# "14m24s", "7.2s", "1h2m3s", "90", "1m". Each unit optional, but at least one must
# be present and the string must be consumed entirely, so "v1.2s" never parses.
_DURATION_RE = re.compile(
    r"^(?:(?P<h>\d+(?:\.\d+)?)\s*h(?:ours?|rs?)?)?\s*"
    r"(?:(?P<m>\d+(?:\.\d+)?)\s*m(?:in(?:utes?)?)?)?\s*"
    r"(?:(?P<s>\d+(?:\.\d+)?)\s*s(?:ec(?:onds?)?)?)?$",
    re.IGNORECASE,
)
# Finds the duration inside a sentence like "Please try again in 14m24.5s."
# Built from explicit number+unit tokens rather than a loose character class: a
# class containing '.' stops a lazy match at the decimal point, so "7.2s" would be
# read as 7 seconds — an under-read of a retry hint, which is the direction that
# turns one wait into a retry loop.
_DUR_TOKEN = r"\d+(?:\.\d+)?\s*(?:hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)"
_HINT_RE = re.compile(
    r"(?:try again in|retry after|retry in|wait)\s+"
    r"(?P<dur>(?:" + _DUR_TOKEN + r")(?:\s*" + _DUR_TOKEN + r")*|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_duration(text: str) -> Optional[float]:
    """Parse a duration like '14m24s', '7.2s', '1h2m', or a bare '90' into seconds."""
    if text is None:
        return None
    cleaned = str(text).strip()
    if not cleaned:
        return None
    # a bare number is seconds, which is what Retry-After uses
    with contextlib.suppress(ValueError):
        return float(cleaned)
    m = _DURATION_RE.match(cleaned.replace(" ", ""))
    if not m or not any(m.group(g) for g in ("h", "m", "s")):
        return None
    hours = float(m.group("h") or 0)
    minutes = float(m.group("m") or 0)
    seconds = float(m.group("s") or 0)
    return hours * 3600 + minutes * 60 + seconds


def retry_after_seconds(error_text: str = "", headers: Optional[dict] = None) -> Optional[float]:
    """Pull the provider's own wait hint out of the headers or the error body.

    Headers win when present. The body is parsed too because the message often
    carries a more precise hint than the header, and sometimes the only one.
    """
    for key in ("retry-after", "Retry-After", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        raw = (headers or {}).get(key)
        if raw is not None:
            parsed = parse_duration(raw)
            if parsed is not None:
                return parsed
    match = _HINT_RE.search(error_text or "")
    if match:
        return parse_duration(match.group("dur"))
    return None


class BudgetExhausted(RuntimeError):
    """Raised to end a run cleanly when waiting further makes no sense.

    Not an error in the run's logic — the completed work is on disk and the same
    command resumes from there.

    `wait_hint` carries the provider's requested wait, so the caller can tell the
    user when it is worth coming back. It is a plain attribute rather than a
    constructor argument so the exception still pickles and copies normally.
    """

    wait_hint: Optional[float] = None


def _exhausted(message: str, wait_hint: Optional[float]) -> BudgetExhausted:
    error = BudgetExhausted(message)
    error.wait_hint = wait_hint
    return error


class Pacer:
    """Token-bucket pacing plus bounded, hint-aware backoff.

    `requests_per_minute` should come from the provider's published limit for the
    account, read at preflight — not guessed, and not learned by being throttled.
    """

    def __init__(self, requests_per_minute: float, sleep=time.sleep, clock=time.monotonic):
        self.min_interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._sleep = sleep
        self._clock = clock
        self._last_call: Optional[float] = None
        self.total_backoff = 0.0
        self.throttle_events = 0

    def wait_turn(self) -> None:
        """Block just long enough to stay under the documented rate."""
        if self.min_interval <= 0:
            return
        now = self._clock()
        if self._last_call is not None:
            gap = now - self._last_call
            if gap < self.min_interval:
                self._sleep(self.min_interval - gap)
        self._last_call = self._clock()

    def back_off(self, error_text: str = "", headers: Optional[dict] = None, attempt: int = 0) -> float:
        """Sleep for the provider's hint, or exit the run cleanly if that is too long.

        Returns the seconds actually slept. Raises BudgetExhausted when the wait
        would exceed what a single run should absorb — a per-day quota is not
        something to loop on.
        """
        hint = retry_after_seconds(error_text, headers)
        wait = hint if hint is not None else min(2.0 ** attempt, 30.0)

        if wait > MAX_SINGLE_WAIT_S:
            raise _exhausted(
                f"provider asked to wait {wait:.0f}s ({wait / 60:.1f} min) — that is a longer "
                "quota window than one run should sleep through, so stopping here",
                wait,
            )
        if self.total_backoff + wait > MAX_TOTAL_BACKOFF_S:
            raise _exhausted(
                f"cumulative backoff would exceed {MAX_TOTAL_BACKOFF_S:.0f}s — stopping here",
                wait,
            )

        self.throttle_events += 1
        self.total_backoff += wait
        self._sleep(wait)
        return wait
