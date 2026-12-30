"""
MediGenius — evals/store.py
Crash-safe result store for evaluation runs.

The reason an interrupted eval normally loses work is not the interruption — it is
holding results in memory until the end. Nothing here is held: every unit is written
to its own file and atomically renamed into place the moment it completes, so a
Ctrl-C, a rate-limit exit, or a power cut costs exactly the one in-flight unit and
nothing that came before it.

Re-running the same command resumes: completed units are skipped, not redone.
"""

import contextlib
import json
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence

_BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(_BACKEND_DIR, ".."))
REPORTS_DIR = os.path.join(REPO_ROOT, "reports")
RAW_DIR = os.path.join(REPORTS_DIR, "raw")
LOCK_PATH = os.path.join(REPORTS_DIR, ".eval.lock")


def _safe_name(case_id: str) -> str:
    """Case ids become filenames, so anything path-like has to go."""
    out = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in case_id)
    return out or "_"


def atomic_write_json(path: str, payload: Any) -> None:
    """Write JSON so that `path` is never observed half-written.

    os.replace is atomic on both POSIX and Windows, so a reader either sees the
    previous complete file or the new complete file — never a truncated one.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class LockHeld(RuntimeError):
    """Raised when another eval process already owns this output directory."""


class ExclusiveLock:
    """One writer per output directory, enforced by O_CREAT|O_EXCL.

    Two processes writing the same results each keep their own view of progress,
    and the one that finishes last silently erases the other's work. Worse on a
    paced run: each process paces itself to the documented limit, so two of them
    together go at twice it and walk the account into a quota wall that neither
    one can see the cause of. The lock makes that impossible rather than unlikely.

    Acquiring is reentrant *within one process*. The guarantee this class exists to
    give is one writing process, and every spending path now takes the lock for
    itself rather than trusting its caller to have done it — so the CLI holding it
    around a family that also takes it must nest, not deadlock.
    """

    # path -> how many times this process currently holds it
    _held: Dict[str, int] = {}

    def __init__(self, path: str):
        self.path = path
        self._fd: Optional[int] = None
        self._nested = False

    def __enter__(self) -> "ExclusiveLock":
        if ExclusiveLock._held.get(self.path):
            ExclusiveLock._held[self.path] += 1
            self._nested = True
            return self
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        try:
            self._fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise LockHeld(
                f"another eval run holds {self.path}\n"
                f"  {self._describe_holder()}\n"
                "  if that process is gone, re-run with --force-unlock"
            )
        os.write(self._fd, json.dumps({"pid": os.getpid(), "started": time.time()}).encode())
        ExclusiveLock._held[self.path] = 1
        return self

    def _describe_holder(self) -> str:
        try:
            with open(self.path, encoding="utf-8") as fh:
                info = json.load(fh)
            age = time.time() - float(info.get("started", 0))
            return f"held by pid {info.get('pid')}, {age / 60:.1f} min ago"
        except (OSError, ValueError, TypeError):
            return "holder unknown (lock file unreadable)"

    def __exit__(self, *exc) -> None:
        # released on every exit path, including KeyboardInterrupt, so an interrupted
        # run never leaves a stale lock behind for the resume to trip over
        if self._nested:
            ExclusiveLock._held[self.path] -= 1
            self._nested = False
            return
        ExclusiveLock._held.pop(self.path, None)
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        with contextlib.suppress(OSError):
            os.remove(self.path)

    @staticmethod
    def force_release(path: str) -> bool:
        ExclusiveLock._held.pop(path, None)
        try:
            os.remove(path)
            return True
        except OSError:
            return False


class RunStore:
    """Per-case checkpointed storage for one evaluation family.

    Layout:
        reports/raw/<family>/<case_id>.json   one completed unit, atomically written
        reports/raw/<family>/_manifest.jsonl  append-only log of what landed when
    """

    def __init__(self, family: str, root: str = RAW_DIR):
        self.family = family
        self.dir = os.path.join(root, family)
        self.manifest = os.path.join(self.dir, "_manifest.jsonl")
        os.makedirs(self.dir, exist_ok=True)

    def path_for(self, case_id: str) -> str:
        return os.path.join(self.dir, f"{_safe_name(case_id)}.json")

    def is_done(self, case_id: str) -> bool:
        """A unit counts as done only if its file parses — a corrupt file is redone."""
        path = self.path_for(case_id)
        if not os.path.exists(path):
            return False
        try:
            with open(path, encoding="utf-8") as fh:
                json.load(fh)
            return True
        except (OSError, ValueError):
            return False

    def write(self, case_id: str, record: Dict[str, Any]) -> None:
        payload = dict(record)
        payload["case_id"] = case_id
        payload.setdefault("written_at", time.time())
        atomic_write_json(self.path_for(case_id), payload)
        # manifest is a convenience index; the per-case files remain the source of
        # truth, so a manifest lost mid-append costs nothing
        entry = json.dumps({"case_id": case_id, "at": payload["written_at"]}) + "\n"
        with contextlib.suppress(OSError), open(self.manifest, "a", encoding="utf-8") as fh:
            fh.write(entry)

    def read(self, case_id: str) -> Optional[Dict[str, Any]]:
        try:
            with open(self.path_for(case_id), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def pending(self, case_ids: Sequence[str]) -> List[str]:
        """The units a resume still has to run, in the original order."""
        return [cid for cid in case_ids if not self.is_done(cid)]

    def records(self) -> Iterator[Dict[str, Any]]:
        """Every completed record, id-sorted so scoring is deterministic."""
        for name in sorted(os.listdir(self.dir)):
            if not name.endswith(".json") or name.startswith("_"):
                continue
            try:
                with open(os.path.join(self.dir, name), encoding="utf-8") as fh:
                    yield json.load(fh)
            except (OSError, ValueError):
                continue

    def count(self) -> int:
        return sum(1 for _ in self.records())
