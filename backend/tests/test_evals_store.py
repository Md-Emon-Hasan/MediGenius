"""Tests for evals/store.py and evals/ratelimit.py.

These pin the property the whole harness is built around: an evaluation run that
is rate-limited, killed or interrupted loses at most the one unit in flight, and
re-running the same command continues from there instead of starting over.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest  # noqa: E402

from evals import ratelimit  # noqa: E402
from evals.store import (  # noqa: E402
    ExclusiveLock,
    LockHeld,
    RunStore,
    atomic_write_json,
)

# ── checkpointing and resume ───────────────────────────────────────────────────


def test_completed_units_are_skipped_on_resume(tmp_path):
    store = RunStore("fam", root=str(tmp_path))
    ids = ["a", "b", "c", "d"]
    store.write("a", {"answer": "one"})
    store.write("c", {"answer": "three"})
    assert store.pending(ids) == ["b", "d"]


def test_pending_preserves_original_order(tmp_path):
    store = RunStore("fam", root=str(tmp_path))
    store.write("b", {"answer": "two"})
    assert store.pending(["a", "b", "c"]) == ["a", "c"]


def test_an_interrupted_run_keeps_everything_already_written(tmp_path):
    """Simulates a kill partway through: the units already done survive intact."""
    store = RunStore("fam", root=str(tmp_path))
    ids = [f"case-{i}" for i in range(10)]
    for case_id in ids[:6]:
        store.write(case_id, {"answer": case_id})
    # process dies here — a fresh store object is what a resume would construct
    resumed = RunStore("fam", root=str(tmp_path))
    assert resumed.count() == 6
    assert resumed.pending(ids) == ids[6:]
    assert resumed.read("case-3")["answer"] == "case-3"


def test_a_half_written_file_is_redone_not_trusted(tmp_path):
    """A truncated record must not be counted as completed work."""
    store = RunStore("fam", root=str(tmp_path))
    store.write("a", {"answer": "one"})
    with open(store.path_for("a"), "w", encoding="utf-8") as fh:
        fh.write('{"answer": "tru')
    assert store.is_done("a") is False
    assert store.pending(["a"]) == ["a"]


def test_atomic_write_leaves_no_temp_file_behind(tmp_path):
    path = str(tmp_path / "out.json")
    atomic_write_json(path, {"x": 1})
    assert not os.path.exists(path + ".tmp")
    with open(path, encoding="utf-8") as fh:
        assert json.load(fh)["x"] == 1


def test_atomic_write_replaces_previous_content_wholesale(tmp_path):
    path = str(tmp_path / "out.json")
    atomic_write_json(path, {"long": "a" * 500})
    atomic_write_json(path, {"short": 1})
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload == {"short": 1}


def test_records_are_returned_in_a_stable_order(tmp_path):
    store = RunStore("fam", root=str(tmp_path))
    for case_id in ("c", "a", "b"):
        store.write(case_id, {"answer": case_id})
    assert [r["case_id"] for r in store.records()] == ["a", "b", "c"]


def test_case_ids_with_path_characters_do_not_escape_the_directory(tmp_path):
    store = RunStore("fam", root=str(tmp_path))
    store.write("../../etc/passwd", {"answer": "x"})
    written = [n for n in os.listdir(store.dir) if n.endswith(".json")]
    assert len(written) == 1
    assert os.path.dirname(os.path.abspath(store.path_for("../../etc/passwd"))) == os.path.abspath(store.dir)


# ── single writer ──────────────────────────────────────────────────────────────


def test_second_process_is_refused(tmp_path):
    """Two runs against one output directory silently destroy each other's progress.

    They also pace independently: two processes each holding to the documented rate
    go at twice it, so the account hits a quota wall that looks like the provider's
    fault. The lock file left by the other process is the whole signal.
    """
    lock_path = str(tmp_path / ".eval.lock")
    with open(lock_path, "w", encoding="utf-8") as fh:
        json.dump({"pid": os.getpid() + 1, "started": time.time()}, fh)
    with pytest.raises(LockHeld) as caught, ExclusiveLock(lock_path):
        pass
    assert "--force-unlock" in str(caught.value)


def test_nesting_in_one_process_does_not_deadlock(tmp_path):
    """Every spending path takes the lock itself, so the CLI's hold must nest.

    The guarantee is one writing *process*. If nesting were refused, a family that
    protects itself could not be run from the CLI that also protects it.
    """
    lock_path = str(tmp_path / ".eval.lock")
    with ExclusiveLock(lock_path):
        with ExclusiveLock(lock_path):
            assert os.path.exists(lock_path)
        # the inner release must not drop the outer hold
        assert os.path.exists(lock_path)
    assert not os.path.exists(lock_path)


def test_a_nested_hold_still_refuses_another_process(tmp_path):
    lock_path = str(tmp_path / ".eval.lock")
    with ExclusiveLock(lock_path), ExclusiveLock(lock_path), open(lock_path, encoding="utf-8") as fh:
        # the file is what another process sees, and it is still there
        assert json.load(fh)["pid"] == os.getpid()


def test_lock_is_released_even_when_the_run_raises(tmp_path):
    lock_path = str(tmp_path / ".eval.lock")
    with pytest.raises(RuntimeError), ExclusiveLock(lock_path):
        raise RuntimeError("run blew up")
    assert not os.path.exists(lock_path)
    with ExclusiveLock(lock_path):
        pass


def test_lock_is_released_on_keyboard_interrupt(tmp_path):
    """Ctrl-C must not leave a lock that blocks the resume."""
    lock_path = str(tmp_path / ".eval.lock")
    with pytest.raises(KeyboardInterrupt), ExclusiveLock(lock_path):
        raise KeyboardInterrupt
    assert not os.path.exists(lock_path)


def test_force_release_clears_a_stale_lock(tmp_path):
    lock_path = str(tmp_path / ".eval.lock")
    with open(lock_path, "w", encoding="utf-8"):
        pass
    assert ExclusiveLock.force_release(lock_path) is True
    assert ExclusiveLock.force_release(lock_path) is False


# ── retry hints ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text, expected",
    [
        ("7.2s", 7.2),
        ("30", 30.0),
        ("14m24s", 864.0),
        ("1m", 60.0),
        ("1h2m3s", 3723.0),
        ("2h", 7200.0),
    ],
)
def test_duration_parsing_covers_every_hint_shape(text, expected):
    assert ratelimit.parse_duration(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", None, "soon", "v1.2s", "abc"])
def test_unparseable_durations_return_none(text):
    assert ratelimit.parse_duration(text) is None


def test_long_hint_in_an_error_body_is_parsed_not_truncated():
    """'14m24s' must not be read as 14 seconds — that turns one wait into a loop."""
    body = "Rate limit reached for model. Please try again in 14m24s. Visit the docs."
    assert ratelimit.retry_after_seconds(body) == pytest.approx(864.0)


def test_short_hint_in_an_error_body_is_parsed():
    body = "Rate limit reached. Please try again in 7.2s."
    assert ratelimit.retry_after_seconds(body) == pytest.approx(7.2)


def test_headers_take_precedence_over_the_body():
    assert ratelimit.retry_after_seconds("try again in 60s", {"retry-after": "5"}) == pytest.approx(5.0)


def test_missing_hint_returns_none():
    assert ratelimit.retry_after_seconds("something went wrong", {}) is None


# ── pacing and backoff ─────────────────────────────────────────────────────────


class _FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def time(self):
        return self.now


def test_pacer_sleeps_to_stay_under_the_documented_rate():
    clock = _FakeClock()
    pacer = ratelimit.Pacer(60, sleep=clock.sleep, clock=clock.time)
    pacer.wait_turn()
    pacer.wait_turn()
    assert clock.slept and clock.slept[0] == pytest.approx(1.0)


def test_pacer_does_not_sleep_when_unrestricted():
    clock = _FakeClock()
    ratelimit.Pacer(0, sleep=clock.sleep, clock=clock.time).wait_turn()
    assert clock.slept == []


def test_backoff_honours_a_short_hint():
    clock = _FakeClock()
    pacer = ratelimit.Pacer(600, sleep=clock.sleep, clock=clock.time)
    assert pacer.back_off("try again in 7.2s") == pytest.approx(7.2)
    assert pacer.throttle_events == 1


def test_a_daily_quota_wait_exits_cleanly_instead_of_looping():
    """A 14-minute wait is a per-day quota. Sleeping on it wastes the run; the
    checkpoint makes resuming later free, so the run stops instead."""
    clock = _FakeClock()
    pacer = ratelimit.Pacer(600, sleep=clock.sleep, clock=clock.time)
    with pytest.raises(ratelimit.BudgetExhausted) as excinfo:
        pacer.back_off("try again in 14m24s")
    assert excinfo.value.wait_hint == pytest.approx(864.0)
    assert clock.slept == []


def test_cumulative_backoff_is_capped():
    clock = _FakeClock()
    pacer = ratelimit.Pacer(600, sleep=clock.sleep, clock=clock.time)
    with pytest.raises(ratelimit.BudgetExhausted):
        for _ in range(100):
            pacer.back_off("try again in 100s")
    assert pacer.total_backoff <= ratelimit.MAX_TOTAL_BACKOFF_S


def test_backoff_falls_back_to_exponential_without_a_hint():
    clock = _FakeClock()
    pacer = ratelimit.Pacer(600, sleep=clock.sleep, clock=clock.time)
    first = pacer.back_off("no hint here", attempt=0)
    second = pacer.back_off("no hint here", attempt=3)
    assert second > first
