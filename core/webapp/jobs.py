"""
Running CPU-bound work without freezing the server.

The problem
-----------
The API runs under gevent. Gevent multiplexes greenlets on one OS thread and
only switches on I/O, so any CPU-bound call blocks *every* concurrent request
for its whole duration — including ``GET /api/health``.

``monkey.patch_all()`` makes this worse than it looks: ``threading.Thread``
is patched to spawn a greenlet, so the obvious fix of "run it in a thread"
changes nothing. Measured with a 1.13s CPU burn:

    threading.Thread (patched)     1 heartbeat   — hub frozen for the full 1.13s
    gevent ThreadPool (real OS)   63 heartbeats  — worst stall 18.8ms

A containerised walk-forward was enough to make Docker's healthcheck fail.

The fix
-------
``gevent.threadpool.ThreadPool`` dispatches to real OS threads and parks the
calling greenlet on a hub-friendly event, so the hub keeps serving.

The guarantee here is **responsiveness, not throughput**. Whether two
offloaded jobs actually run in parallel depends on the workload: pure-Python
loops hold the GIL and still serialise, and NumPy operations backed by a
multi-threaded BLAS already saturate every core, so running two at once is
slower than running them in sequence. Neither of those changes the thing
that matters — one request can no longer make the whole server unreachable.

Pool size is therefore deliberately small. It exists to bound concurrent CPU
work, not to scale it.

Two entry points:

``run_offloaded(fn, ...)``
    Drop-in for a synchronous handler. Blocks the *calling greenlet* only;
    the response shape does not change.

``submit(kind, fn, ...)`` + ``get_job(job_id)``
    For work too long to hold a connection open. Returns immediately with a
    job id to poll.

Worker functions run outside the Flask request context. Pull everything you
need out of ``request`` *before* handing work to this module.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

# CPU-bound work: more workers than cores makes throughput worse, not better.
_DEFAULT_WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))

# Bounded so a long-lived process cannot accumulate results forever.
_MAX_JOBS_RETAINED = 200

QUEUED, RUNNING, SUCCEEDED, FAILED = "queued", "running", "succeeded", "failed"
TERMINAL_STATES = frozenset({SUCCEEDED, FAILED})


@dataclass
class Job:
    """A unit of work handed to the pool."""

    id: str
    kind: str
    status: str = QUEUED
    result: Any = None
    error: str | None = None
    progress: int = 0
    message: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def duration(self) -> float | None:
        if self.started_at is None:
            return None
        return (self.finished_at or time.time()) - self.started_at

    @property
    def is_done(self) -> bool:
        return self.status in TERMINAL_STATES

    def as_dict(self, include_result: bool = True) -> dict:
        payload = {
            "job_id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "created_at": self.created_at,
            "duration_seconds": round(self.duration, 3) if self.duration else None,
        }
        if self.status == FAILED:
            payload["error"] = self.error
        if include_result and self.status == SUCCEEDED:
            payload["result"] = self.result
        return payload


class _Pool:
    """Lazily-created gevent threadpool.

    Created on first use rather than at import, because the pool must be
    built after ``monkey.patch_all()`` has run.
    """

    def __init__(self, size: int = _DEFAULT_WORKERS):
        self._size = size
        self._pool = None
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        return self._size

    def _ensure(self):
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    from gevent.threadpool import ThreadPool
                    self._pool = ThreadPool(self._size)
                    logger.info("Started CPU worker pool (%d threads)", self._size)
        return self._pool

    def apply(self, fn, args, kwargs):
        """Run *fn* in an OS thread; block this greenlet, not the hub."""
        return self._ensure().apply(fn, args, kwargs)

    def spawn(self, fn, *args, **kwargs):
        return self._ensure().spawn(fn, *args, **kwargs)


_pool = _Pool()
_jobs: dict[str, Job] = {}
_jobs_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Synchronous offload
# ---------------------------------------------------------------------------

def run_offloaded(fn: Callable, *args, **kwargs):
    """Run *fn* on the worker pool and return its result.

    From the caller's perspective this is an ordinary blocking call. The
    difference is that only the calling greenlet waits — other requests,
    the healthcheck and the WebSocket heartbeat keep being served.

    Exceptions propagate unchanged, so existing error handling still works.
    """
    return _pool.apply(fn, args, kwargs)


# ---------------------------------------------------------------------------
# Asynchronous jobs
# ---------------------------------------------------------------------------

def _record(job: Job) -> None:
    with _jobs_lock:
        _jobs[job.id] = job
        if len(_jobs) > _MAX_JOBS_RETAINED:
            # Drop the oldest finished jobs first; never evict running work.
            finished = sorted(
                (j for j in _jobs.values() if j.is_done),
                key=lambda j: j.finished_at or j.created_at,
            )
            for stale in finished[: len(_jobs) - _MAX_JOBS_RETAINED]:
                _jobs.pop(stale.id, None)


def submit(kind: str, fn: Callable, *args, on_done: Callable | None = None,
           **kwargs) -> Job:
    """Queue *fn* on the worker pool and return its :class:`Job` immediately.

    Args:
        kind: Short label for what this is, e.g. ``"walk_forward"``.
        fn: The callable to run. Must not touch the Flask request context.
        on_done: Optional callback invoked with the finished Job, for
            emitting a socket event or writing a result somewhere.
    """
    job = Job(id=str(uuid.uuid4()), kind=kind)
    _record(job)

    def _run():
        job.status = RUNNING
        job.started_at = time.time()
        try:
            job.result = fn(*args, **kwargs)
            job.status = SUCCEEDED
            job.progress = 100
        except Exception as exc:
            job.status = FAILED
            job.error = str(exc)
            logger.error("Job %s (%s) failed: %s", job.id, kind, exc, exc_info=True)
        finally:
            job.finished_at = time.time()
            if on_done is not None:
                try:
                    on_done(job)
                except Exception as exc:      # pragma: no cover - callback bug
                    logger.error("Job %s on_done callback failed: %s", job.id, exc)
        return job

    _pool.spawn(_run)
    return job


def get_job(job_id: str) -> Job | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def list_jobs(kind: str | None = None, limit: int = 50) -> list[Job]:
    with _jobs_lock:
        jobs = list(_jobs.values())
    if kind:
        jobs = [j for j in jobs if j.kind == kind]
    jobs.sort(key=lambda j: j.created_at, reverse=True)
    return jobs[:limit]


def pool_status() -> dict:
    """Worker pool state, surfaced by /api/health."""
    with _jobs_lock:
        jobs = list(_jobs.values())
    return {
        "workers": _pool.size,
        "running": sum(1 for j in jobs if j.status == RUNNING),
        "queued": sum(1 for j in jobs if j.status == QUEUED),
        "retained": len(jobs),
    }


def reset() -> None:
    """Clear the job registry. Tests only."""
    with _jobs_lock:
        _jobs.clear()
