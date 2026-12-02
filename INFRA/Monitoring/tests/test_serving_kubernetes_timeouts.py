from types import SimpleNamespace

from Serving import scheduler_main


def make_scheduler():
    scheduler = scheduler_main.CarbonScheduler.__new__(
        scheduler_main.CarbonScheduler
    )
    scheduler.quarantined_nodes = set()
    scheduler.last_pod_attempt = {}
    return scheduler


def test_node_listing_methods_pass_standard_timeout():
    scheduler = make_scheduler()
    calls = []

    scheduler.v1 = SimpleNamespace(
        list_node=lambda **kwargs: (
            calls.append(kwargs)
            or SimpleNamespace(items=[])
        )
    )
    scheduler.r = SimpleNamespace(
        get=lambda key: "{}"
    )

    scheduler.refresh_node_health()
    assert scheduler.get_nodes() == []

    assert calls == [
        {"_request_timeout": scheduler_main.KUBERNETES_API_TIMEOUT},
        {"_request_timeout": scheduler_main.KUBERNETES_API_TIMEOUT},
    ]


def test_placement_resource_listing_passes_standard_timeout(
    monkeypatch,
):
    scheduler = make_scheduler()
    calls = []

    scheduler.v1 = SimpleNamespace(
        list_pod_for_all_namespaces=lambda **kwargs: (
            calls.append(kwargs)
            or SimpleNamespace(items=[])
        )
    )
    scheduler.get_nodes = lambda: [{"name": "worker-a"}]
    scheduler._pod_elapsed_seconds = lambda pod: 0.0

    monkeypatch.setattr(
        scheduler_main,
        "validate_workload_contract",
        lambda annotations, containers: {
            "workload_class": "latency",
            "data_site": "IN-NE",
            "deadline_seconds": 300.0,
            "max_wait_seconds": 120.0,
        },
    )

    def stop_after_resource_listing(*args, **kwargs):
        raise scheduler_main.ResourceAccountingError(
            "intentional test stop"
        )

    monkeypatch.setattr(
        scheduler_main,
        "resource_capacity_snapshot",
        stop_after_resource_listing,
    )

    pod = SimpleNamespace(
        metadata=SimpleNamespace(
            name="timeout-test",
            namespace="default",
            annotations={},
        ),
        spec=SimpleNamespace(
            containers=[
                SimpleNamespace(
                    name="container",
                    resources=SimpleNamespace(
                        requests={}
                    ),
                )
            ]
        ),
    )

    scheduler.process_pending_pod({
        "type": "ADDED",
        "object": pod,
    })

    assert calls == [
        {
            "watch": False,
            "_request_timeout": scheduler_main.KUBERNETES_API_TIMEOUT,
        }
    ]


def test_watch_and_reconciliation_pass_their_timeouts(
    monkeypatch,
):
    scheduler = make_scheduler()

    watch_calls = []
    started_workers = []

    scheduler.v1 = SimpleNamespace(
        list_node=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("Node refresh must not run in the watch loop")
        ),
        list_pod_for_all_namespaces=lambda **kwargs: (
            SimpleNamespace(items=[])
        ),
    )

    def fake_worker_start(worker):
        started_workers.append(worker)

    monkeypatch.setattr(
        scheduler_main.threading.Thread,
        "start",
        fake_worker_start,
    )

    def fake_stream(func, **kwargs):
        watch_calls.append((func, kwargs))
        raise KeyboardInterrupt

    scheduler.watch = SimpleNamespace(stream=fake_stream)

    scheduler.run_forever()

    assert len(started_workers) == 2
    assert {
        worker.name for worker in started_workers
    } == {
        "pending-pod-worker",
        "scheduler-maintenance-worker",
    }

    assert len(watch_calls) == 1
    watched_function, watch_kwargs = watch_calls[0]

    assert watched_function == scheduler.v1.list_pod_for_all_namespaces
    assert watch_kwargs == {
        "timeout_seconds": 30,
        "_request_timeout": scheduler_main.KUBERNETES_WATCH_TIMEOUT,
    }


def test_maintenance_reconciliation_passes_standard_timeout(
    monkeypatch,
):
    scheduler = make_scheduler()
    pod_list_calls = []

    scheduler.refresh_node_health = lambda: None
    scheduler.v1 = SimpleNamespace(
        list_pod_for_all_namespaces=lambda **kwargs: (
            pod_list_calls.append(kwargs)
            or SimpleNamespace(items=[])
        )
    )

    class StopWorker(Exception):
        pass

    def stop_worker(_seconds):
        raise StopWorker

    monkeypatch.setattr(
        scheduler_main.time,
        "sleep",
        stop_worker,
    )

    try:
        scheduler.scheduler_maintenance_worker()
    except StopWorker:
        pass

    assert pod_list_calls == [
        {
            "watch": False,
            "_request_timeout": scheduler_main.KUBERNETES_API_TIMEOUT,
        }
    ]
