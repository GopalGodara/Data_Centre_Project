from types import SimpleNamespace

import pytest

from Serving import scheduler_main


def test_maintenance_worker_runs_health_and_reconciliation(monkeypatch):
    scheduler = scheduler_main.CarbonScheduler.__new__(
        scheduler_main.CarbonScheduler
    )

    health_calls = []
    list_calls = []

    scheduler.refresh_node_health = lambda: health_calls.append(True)

    class FakeAPI:
        def list_pod_for_all_namespaces(self, **kwargs):
            list_calls.append(kwargs)
            return SimpleNamespace(items=[])

    scheduler.v1 = FakeAPI()

    class StopWorker(Exception):
        pass

    monkeypatch.setattr(scheduler_main.time, "monotonic", lambda: 1.0)
    monkeypatch.setattr(
        scheduler_main.time, "sleep",
        lambda _: (_ for _ in ()).throw(StopWorker())
    )

    with pytest.raises(StopWorker):
        scheduler.scheduler_maintenance_worker()

    assert health_calls == [True]
    assert len(list_calls) == 1
    assert list_calls[0]["watch"] is False
    assert list_calls[0]["_request_timeout"] == (
        scheduler_main.KUBERNETES_API_TIMEOUT
    )


def test_watch_loop_does_not_run_maintenance_synchronously():
    scheduler = scheduler_main.CarbonScheduler.__new__(
        scheduler_main.CarbonScheduler
    )

    scheduler._ensure_pending_worker_state()
    scheduler.pending_worker_started = True
    scheduler.maintenance_worker_started = True

    health_calls = []
    scheduler.refresh_node_health = lambda: health_calls.append(True)

    class FakeAPI:
        def list_pod_for_all_namespaces(self, **kwargs):
            raise AssertionError(
                "Watch loop must not perform reconciliation directly"
            )

    scheduler.v1 = FakeAPI()

    class FakeWatch:
        def stream(self, callback, **kwargs):
            assert callback == scheduler.v1.list_pod_for_all_namespaces
            raise KeyboardInterrupt
            yield

    scheduler.watch = FakeWatch()

    scheduler.run_forever()

    assert health_calls == []


def test_health_refresh_uses_lock_for_quarantine_updates(monkeypatch):
    scheduler = scheduler_main.CarbonScheduler.__new__(
        scheduler_main.CarbonScheduler
    )
    scheduler._ensure_pending_worker_state()
    scheduler.quarantined_nodes = set()

    class TrackingLock:
        def __init__(self):
            self.entries = 0

        def __enter__(self):
            self.entries += 1

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    tracking_lock = TrackingLock()
    scheduler.quarantine_lock = tracking_lock

    def make_node(name):
        return SimpleNamespace(
            metadata=SimpleNamespace(name=name)
        )

    scheduler.v1 = SimpleNamespace(
        list_node=lambda **kwargs: SimpleNamespace(
            items=[make_node("worker-a"), make_node("worker-b")]
        )
    )
    scheduler._is_schedulable_worker = lambda node: True
    scheduler.check_health = lambda name, window: 0.1

    monkeypatch.setattr(
        scheduler_main,
        "fetch_node_window",
        lambda name: {"cpu": [0.1], "memory": [0.1]},
    )

    scheduler.refresh_node_health()

    assert scheduler.quarantined_nodes == {"worker-a"}
    assert tracking_lock.entries >= 3
