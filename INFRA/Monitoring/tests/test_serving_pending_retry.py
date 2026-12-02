from types import SimpleNamespace
from unittest.mock import patch

from Serving.scheduler_main import CarbonScheduler


def make_pending_pod():
    return SimpleNamespace(
        metadata=SimpleNamespace(
            namespace="default",
            name="retry-test",
            uid="test-uid",
        ),
        status=SimpleNamespace(phase="Pending"),
    )


def test_pending_pod_retry_interval_and_duplicate_suppression():
    scheduler = CarbonScheduler.__new__(CarbonScheduler)
    scheduler._ensure_pending_worker_state()

    pod = make_pending_pod()

    with patch(
        "Serving.scheduler_main.time.monotonic",
        side_effect=[100.0, 120.0, 160.0, 161.0],
    ):
        scheduler.process_pending_if_due(pod)
        scheduler.process_pending_if_due(pod)
        scheduler.process_pending_if_due(pod)

        assert scheduler.pending_pod_queue.qsize() == 1

        key, queued_pod = scheduler.pending_pod_queue.get_nowait()
        scheduler.pending_pod_queue.task_done()

        scheduler.pending_pods_in_flight.discard(key)

        scheduler.process_pending_if_due(pod)

    assert scheduler.pending_pod_queue.qsize() == 1
    assert scheduler.last_pod_attempt[key] == 161.0


def test_non_pending_pod_is_not_retried():
    scheduler = CarbonScheduler.__new__(CarbonScheduler)
    scheduler._ensure_pending_worker_state()

    pod = make_pending_pod()
    pod.status.phase = "Running"

    scheduler.process_pending_if_due(pod)

    assert scheduler.last_pod_attempt == {}
    assert scheduler.pending_pod_queue.empty()