import sys
import time
import statistics
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kubernetes import client, config

from INFRA.Monitoring.get_metrics import (
    fetch_node_window,
    MetricsUnavailable,
)

from INFRA.Monitoring.resource_admission import (
    resource_capacity_snapshot,
)

from INFRA.Network.path_cost_estimator import (
    estimate_transfer,
    NetworkEstimateError,
)


REPEATS = 10


def report(label, function, repeats=REPEATS):
    timings = []
    failures = []

    for index in range(repeats):
        started = time.perf_counter()

        try:
            result = function()
            elapsed = (time.perf_counter() - started) * 1000
            timings.append(elapsed)

            print(
                f"  Run {index + 1}: {elapsed:.3f} ms"
            )

        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000
            failures.append(str(exc))

            print(
                f"  Run {index + 1}: FAILED after "
                f"{elapsed:.3f} ms: {exc}"
            )

    if timings:
        print(
            f"  SUCCESS: {len(timings)}/{repeats} | "
            f"median={statistics.median(timings):.3f} ms | "
            f"min={min(timings):.3f} ms | "
            f"max={max(timings):.3f} ms"
        )

    if failures:
        print(f"  Failures: {len(failures)}")

def make_synthetic_pod(index, node_name=None):
    """Create an in-memory Kubernetes Pod for snapshot benchmarking."""

    phase = "Running" if node_name else "Pending"

    return client.V1Pod(
        metadata=client.V1ObjectMeta(
            name=f"benchmark-pod-{index}",
            namespace="benchmark",
            uid=f"benchmark-uid-{index}",
        ),
        spec=client.V1PodSpec(
            node_name=node_name,
            containers=[
                client.V1Container(
                    name="benchmark-container",
                    resources=client.V1ResourceRequirements(
                        requests={
                            "cpu": "10m",
                            "memory": "8Mi",
                        }
                    ),
                )
            ],
        ),
        status=client.V1PodStatus(
            phase=phase,
        ),
    )


def benchmark_pod_snapshot_load(candidates):
    """Measure actual resource accounting and pending-queue scanning."""

    print("\n===== POD SNAPSHOT LOAD SCALING =====")
    print("Synthetic in-memory Pods; no Kubernetes writes.")
    print("50% bound Running / 50% unbound Pending.")
    print("Resource requests: 10m CPU / 8Mi memory per Pod.")

    incoming_pod = make_synthetic_pod(
        "incoming",
        node_name=None,
    )

    incoming_pod.metadata.name = "incoming-benchmark-pod"
    incoming_pod.metadata.uid = "incoming-benchmark-uid"

    sizes = [10, 100, 500, 1000]
    repeats = 10

    for total in sizes:
        bound_count = total // 2
        pending_count = total - bound_count

        synthetic_pods = []

        for index in range(bound_count):
            node = candidates[index % len(candidates)]["name"]

            synthetic_pods.append(
                make_synthetic_pod(index, node_name=node)
            )

        for index in range(pending_count):
            synthetic_pods.append(
                make_synthetic_pod(
                    bound_count + index,
                    node_name=None,
                )
            )

        timings = []
        admitted_counts = []
        resource_fit_counts = []
        queue_counts = []

        for _ in range(repeats):
            started = time.perf_counter()

            snapshots = resource_capacity_snapshot(
                incoming_pod,
                candidates,
                synthetic_pods,
            )

            pending_pods = [
                pod
                for pod in synthetic_pods
                if getattr(
                    getattr(pod, "status", None),
                    "phase",
                    None,
                ) == "Pending"
            ]

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            timings.append(elapsed)

            admitted_counts.append(len(snapshots))
            resource_fit_counts.append(
                sum(
                    1
                    for item in snapshots
                    if item["resource_fit"]
                )
            )
            queue_counts.append(len(pending_pods))

        print(f"\nSnapshot size: {total}")
        print(
            f"  Bound Running Pods: {bound_count} | "
            f"Unbound Pending Pods: {pending_count}"
        )
        print(
            f"  Median: {np.percentile(timings, 50):.3f} ms | "
            f"P95: {np.percentile(timings, 95):.3f} ms | "
            f"P99: {np.percentile(timings, 99):.3f} ms"
        )
        print(
            f"  Min: {min(timings):.3f} ms | "
            f"Max: {max(timings):.3f} ms"
        )
        print(
            f"  Candidate snapshots: {admitted_counts[-1]} | "
            f"Resource-fit workers: {resource_fit_counts[-1]} | "
            f"Pending queue count: {queue_counts[-1]}"
        )

def main():
    print("===== CONTROL-PLANE COMPONENT BENCHMARK =====")
    print(f"Repeats: {REPEATS}")
    print("Read-only operations; no pod scheduling or binding.")

    # Kubernetes client: same kubeconfig and CA approach as scheduler.
    configuration = client.Configuration()
    config.load_kube_config(
        client_configuration=configuration
    )
    configuration.verify_ssl = True

    ca_path = Path.home() / ".minikube" / "ca.crt"

    if not ca_path.exists():
        raise FileNotFoundError(ca_path)

    configuration.ssl_ca_cert = str(ca_path)

    api = client.CoreV1Api(
        client.ApiClient(configuration)
    )

    print("\n===== KUBERNETES API READS =====")

    report(
        "Kubernetes list_node",
        lambda: api.list_node(
            _request_timeout=(3, 10)
        ),
    )

    report(
        "Kubernetes list_pod_for_all_namespaces",
        lambda: api.list_pod_for_all_namespaces(
            watch=False,
            _request_timeout=(3, 10),
        ),
    )

    print("\n===== ELIGIBLE WORKER DISCOVERY =====")

    node_response = api.list_node(
        _request_timeout=(3, 10)
    )

    workers = []
    worker_candidates = []

    for node in node_response.items:
        labels = node.metadata.labels or {}
        conditions = node.status.conditions or []

        is_control_plane = (
            "node-role.kubernetes.io/control-plane" in labels
            or "node-role.kubernetes.io/master" in labels
        )

        is_ready = any(
            condition.type == "Ready"
            and condition.status == "True"
            for condition in conditions
        )

        if (
            not is_control_plane
            and not getattr(node.spec, "unschedulable", False)
            and is_ready
        ):
            workers.append(node.metadata.name)

            worker_candidates.append({
                "name": node.metadata.name,
                "allocatable": dict(
                    node.status.allocatable or {}
                ),
            })

    print(f"Ready schedulable workers found: {len(workers)}")

    print("\n===== PROMETHEUS TELEMETRY =====")

    benchmark_pod_snapshot_load(worker_candidates)

    for name in workers:
        print(f"\nWorker: {name}")

        report(
            f"fetch_node_window({name})",
            lambda name=name: fetch_node_window(name),
        )

    print("\n===== POSTGRES TRANSFER ESTIMATION =====")
    print(
        "Test pair: IN-NE -> IN-EA; "
        "data size: 10,000,000 bytes"
    )
    print(
        "This tests the database-backed estimator; "
        "its provenance must be checked separately."
    )

    report(
        "estimate_transfer(IN-NE, IN-EA)",
        lambda: estimate_transfer(
            "IN-NE",
            "IN-EA",
            10_000_000,
        ),
        repeats=2,
    )

    print("\n===== BENCHMARK COMPLETE =====")
    print(
        "Kubernetes API calls used an explicit "
        "3s connect / 10s read timeout for safety."
    )
    print(
        "The benchmark's 3s connect / 10s read timeout "
        "matches KUBERNETES_API_TIMEOUT in Serving/scheduler_main.py."
    )
    print(
        "The scheduler watch separately uses a 30s server timeout "
        "and a 3s connect / 35s read timeout."
    )


if __name__ == "__main__":
    main()
