"""
test_jobs.py -- CPU work must not freeze the server.
====================================================

The regression this file exists to prevent:

    Backtests ran synchronously on the gevent hub. Gevent only switches
    greenlets on I/O, so a CPU-bound backtest blocked every concurrent
    request for its full duration — including GET /api/health, which was
    enough to make Docker mark the container unhealthy mid-walk-forward.

    The obvious fix does not work: monkey.patch_all() turns
    threading.Thread into a greenlet, so "run it in a thread" changes
    nothing at all.

``TestHubStaysResponsive`` measures it directly rather than asserting on
implementation details.
"""

import time

import pytest

from core.webapp import jobs


@pytest.fixture(autouse=True)
def _clean_registry():
    jobs.reset()
    yield
    jobs.reset()


def _burn(iterations=3_000_000):
    """Pure-Python CPU work — holds the GIL exactly like a tight numeric loop."""
    total = 0
    for i in range(iterations):
        total += i * i
    return total


def _boom():
    raise ValueError("deliberate failure")


# ═════════════════════════════════════════════════════════════════
# The property that matters
# ═════════════════════════════════════════════════════════════════

class TestHubStaysResponsive:
    """Measured, not asserted-by-inspection."""

    def _count_heartbeats(self, run_work):
        """Run *run_work* while a greenlet ticks every 10ms; count the ticks.

        A frozen hub yields ~1 tick regardless of how long the work takes.
        A responsive one yields roughly duration/10ms.
        """
        import gevent

        ticks, stop = [], [False]

        def heartbeat():
            while not stop[0]:
                ticks.append(time.time())
                gevent.sleep(0.01)

        hb = gevent.spawn(heartbeat)
        gevent.sleep(0)          # let the heartbeat start before timing
        started = time.time()
        run_work()
        elapsed = time.time() - started
        stop[0] = True
        hb.join()
        return len(ticks), elapsed

    def test_offloaded_work_leaves_the_hub_scheduling(self):
        ticks, elapsed = self._count_heartbeats(lambda: jobs.run_offloaded(_burn))
        assert elapsed > 0.05, "work finished too fast to be a meaningful test"
        assert ticks > 5, (
            f"only {ticks} heartbeats during {elapsed:.2f}s of offloaded work — "
            "the hub was starved, so the work is not on a real OS thread"
        )

    def test_a_patched_thread_would_have_starved_the_hub(self):
        """Documents *why* run_offloaded exists.

        If this ever starts passing with many heartbeats, gevent's patching
        behaviour changed and the offload layer may no longer be needed.
        """
        import threading

        def via_patched_thread():
            t = threading.Thread(target=_burn)
            t.start()
            t.join()

        ticks, elapsed = self._count_heartbeats(via_patched_thread)
        assert elapsed > 0.05
        assert ticks <= 3, (
            f"{ticks} heartbeats — threading.Thread no longer blocks the hub; "
            "re-evaluate whether the offload layer is still required"
        )


# ═════════════════════════════════════════════════════════════════
# run_offloaded
# ═════════════════════════════════════════════════════════════════

class TestRunOffloaded:

    def test_returns_the_result(self):
        assert jobs.run_offloaded(lambda a, b: a + b, 2, 3) == 5

    def test_passes_keyword_arguments(self):
        assert jobs.run_offloaded(lambda *, x, y: x * y, x=4, y=5) == 20

    def test_exceptions_propagate_unchanged(self):
        """Existing handler error paths must keep working."""
        with pytest.raises(ValueError, match="deliberate failure"):
            jobs.run_offloaded(_boom)


# ═════════════════════════════════════════════════════════════════
# submit / get_job
# ═════════════════════════════════════════════════════════════════

class TestJobSubmission:

    def _await(self, job, timeout=10):
        import gevent
        deadline = time.time() + timeout
        while not job.is_done and time.time() < deadline:
            gevent.sleep(0.01)
        return job

    def test_submit_returns_immediately(self):
        started = time.time()
        job = jobs.submit("test", _burn)
        assert time.time() - started < 0.5
        assert job.status in (jobs.QUEUED, jobs.RUNNING)
        self._await(job)

    def test_job_succeeds_and_carries_its_result(self):
        job = self._await(jobs.submit("test", lambda: {"answer": 42}))
        assert job.status == jobs.SUCCEEDED
        assert job.result == {"answer": 42}
        assert job.progress == 100
        assert job.duration is not None

    def test_job_failure_is_recorded_not_raised(self):
        job = self._await(jobs.submit("test", _boom))
        assert job.status == jobs.FAILED
        assert "deliberate failure" in job.error

    def test_on_done_callback_fires(self):
        seen = []
        self._await(jobs.submit("test", lambda: 1, on_done=seen.append))
        assert len(seen) == 1
        assert seen[0].status == jobs.SUCCEEDED

    def test_a_broken_callback_does_not_lose_the_result(self):
        def bad(_job):
            raise RuntimeError("callback is broken")

        job = self._await(jobs.submit("test", lambda: "kept", on_done=bad))
        assert job.status == jobs.SUCCEEDED
        assert job.result == "kept"

    def test_get_job_by_id(self):
        job = self._await(jobs.submit("test", lambda: 1))
        assert jobs.get_job(job.id) is job

    def test_unknown_job_id_returns_none(self):
        assert jobs.get_job("not-a-real-id") is None

    def test_list_filters_by_kind(self):
        self._await(jobs.submit("alpha", lambda: 1))
        self._await(jobs.submit("beta", lambda: 2))
        assert {j.kind for j in jobs.list_jobs(kind="alpha")} == {"alpha"}
        assert len(jobs.list_jobs()) == 2

    def test_list_is_newest_first(self):
        first = self._await(jobs.submit("test", lambda: 1))
        second = self._await(jobs.submit("test", lambda: 2))
        assert [j.id for j in jobs.list_jobs()][:2] == [second.id, first.id]

    def test_registry_is_bounded(self):
        """A long-lived process must not accumulate results forever."""
        for i in range(jobs._MAX_JOBS_RETAINED + 25):
            self._await(jobs.submit("test", lambda i=i: i))
        assert len(jobs.list_jobs(limit=1000)) <= jobs._MAX_JOBS_RETAINED

    def test_list_view_omits_results(self):
        """Results can be large; the list endpoint carries metadata only."""
        job = self._await(jobs.submit("test", lambda: "x" * 10_000))
        assert "result" not in job.as_dict(include_result=False)
        assert job.as_dict()["result"] == "x" * 10_000

    def test_pool_status_reports_workers(self):
        status = jobs.pool_status()
        assert status["workers"] >= 1
        assert {"running", "queued", "retained"} <= set(status)


# ═════════════════════════════════════════════════════════════════
# HTTP surface
# ═════════════════════════════════════════════════════════════════

@pytest.fixture
def client(monkeypatch, tmp_path):
    from flask import Flask

    from core.webapp.api.jobs_bp import jobs_bp
    from core.webapp.auth import reset_provider

    monkeypatch.setenv("AUTH_PROVIDER", "none")
    monkeypatch.setenv("TRADING_MODE", "paper")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path))
    reset_provider()

    app = Flask(__name__)
    app.register_blueprint(jobs_bp, url_prefix="/api")
    yield app.test_client()
    reset_provider()


class TestJobsEndpoints:

    def _await(self, job, timeout=10):
        import gevent
        deadline = time.time() + timeout
        while not job.is_done and time.time() < deadline:
            gevent.sleep(0.01)
        return job

    def test_unknown_job_is_404(self, client):
        assert client.get("/api/jobs/nope").status_code == 404

    def test_running_job_returns_202(self, client):
        job = jobs.submit("test", _burn)
        resp = client.get(f"/api/jobs/{job.id}")
        assert resp.status_code in (200, 202)   # may finish between the two calls
        self._await(job)

    def test_finished_job_returns_200_with_result(self, client):
        job = self._await(jobs.submit("test", lambda: {"ok": True}))
        resp = client.get(f"/api/jobs/{job.id}")
        assert resp.status_code == 200
        assert resp.get_json()["data"]["result"] == {"ok": True}

    def test_failed_job_reports_the_error(self, client):
        job = self._await(jobs.submit("test", _boom))
        data = client.get(f"/api/jobs/{job.id}").get_json()["data"]
        assert data["status"] == "failed"
        assert "deliberate failure" in data["error"]

    def test_list_endpoint_includes_pool_status(self, client):
        self._await(jobs.submit("test", lambda: 1))
        data = client.get("/api/jobs").get_json()["data"]
        assert len(data["jobs"]) == 1
        assert data["pool"]["workers"] >= 1

    def test_list_endpoint_filters_by_kind(self, client):
        self._await(jobs.submit("alpha", lambda: 1))
        self._await(jobs.submit("beta", lambda: 2))
        data = client.get("/api/jobs?kind=alpha").get_json()["data"]
        assert [j["kind"] for j in data["jobs"]] == ["alpha"]

    def test_bad_limit_is_a_400(self, client):
        assert client.get("/api/jobs?limit=lots").status_code == 400
