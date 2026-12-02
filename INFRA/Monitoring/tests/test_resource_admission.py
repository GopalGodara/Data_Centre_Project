import unittest
from decimal import Decimal
from types import SimpleNamespace

from INFRA.Monitoring.resource_admission import (
    ResourceAccountingError,
    pod_resource_requests,
    resource_fit_candidates,
)


def make_container(cpu=None, memory=None, restart_policy=None):
    requests = {}

    if cpu is not None:
        requests["cpu"] = cpu

    if memory is not None:
        requests["memory"] = memory

    return SimpleNamespace(
        resources=SimpleNamespace(requests=requests),
        restart_policy=restart_policy,
    )


def make_pod(
    name,
    namespace="default",
    phase="Pending",
    node_name=None,
    containers=None,
    init_containers=None,
    overhead=None,
    uid=None,
):
    return SimpleNamespace(
        metadata=SimpleNamespace(
            name=name,
            namespace=namespace,
            uid=uid or name,
        ),
        status=SimpleNamespace(phase=phase),
        spec=SimpleNamespace(
            node_name=node_name,
            containers=containers or [],
            init_containers=init_containers or [],
            overhead=overhead or {},
        ),
    )


def make_candidate(name="node-a", cpu="4", memory="8Gi"):
    return {
        "name": name,
        "cluster": "green",
        "allocatable": {
            "cpu": cpu,
            "memory": memory,
        },
    }


class TestResourceAdmission(unittest.TestCase):

    def test_regular_container_requests_are_summed(self):
        pod = make_pod(
            "incoming",
            containers=[
                make_container("500m", "512Mi"),
                make_container("250m", "256Mi"),
            ],
        )

        requests = pod_resource_requests(pod)

        self.assertEqual(requests["cpu"], 0.75)
        self.assertEqual(
            requests["memory"],
            768 * 1024 * 1024,
        )

    def test_init_container_peak_is_accounted(self):
        pod = make_pod(
            "incoming",
            containers=[
                make_container("500m", "512Mi"),
            ],
            init_containers=[
                make_container("2", "2Gi"),
                make_container("1", "1Gi"),
            ],
        )

        requests = pod_resource_requests(pod)

        self.assertEqual(requests["cpu"], 2)
        self.assertEqual(
            requests["memory"],
            2 * 1024 ** 3,
        )

    def test_restartable_init_sidecar_is_accounted(self):
        pod = make_pod(
            "incoming",
            containers=[
                make_container("500m", "512Mi"),
            ],
            init_containers=[
                make_container(
                    "250m",
                    "128Mi",
                    restart_policy="Always",
                ),
                make_container("1", "1Gi"),
            ],
        )

        requests = pod_resource_requests(pod)

        self.assertEqual(requests["cpu"], 1.25)
        self.assertEqual(
            requests["memory"],
            1152 * 1024 * 1024,
        )

    def test_pod_overhead_is_added(self):
        pod = make_pod(
            "incoming",
            containers=[
                make_container("500m", "512Mi"),
            ],
            overhead={
                "cpu": "100m",
                "memory": "64Mi",
            },
        )

        requests = pod_resource_requests(pod)

        self.assertEqual(requests["cpu"], Decimal("0.6"))
        self.assertEqual(
            requests["memory"],
            576 * 1024 * 1024,
        )

    def test_existing_pod_requests_reduce_available_capacity(self):
        incoming = make_pod(
            "incoming",
            containers=[make_container("2", "2Gi")],
        )

        existing = make_pod(
            "existing",
            phase="Running",
            node_name="node-a",
            containers=[make_container("2500m", "6Gi")],
        )

        candidates = [make_candidate()]

        admitted = resource_fit_candidates(
            incoming,
            candidates,
            [incoming, existing],
        )

        self.assertEqual(admitted, [])

    def test_sufficient_capacity_admits_node(self):
        incoming = make_pod(
            "incoming",
            containers=[make_container("1", "1Gi")],
        )

        existing = make_pod(
            "existing",
            phase="Running",
            node_name="node-a",
            containers=[make_container("1", "2Gi")],
        )

        candidates = [make_candidate()]

        admitted = resource_fit_candidates(
            incoming,
            candidates,
            [incoming, existing],
        )

        self.assertEqual(admitted, candidates)

    def test_terminal_pods_do_not_consume_capacity(self):
        incoming = make_pod(
            "incoming",
            containers=[make_container("3", "7Gi")],
        )

        completed = make_pod(
            "completed",
            phase="Succeeded",
            node_name="node-a",
            containers=[make_container("3", "7Gi")],
        )

        candidates = [make_candidate()]

        admitted = resource_fit_candidates(
            incoming,
            candidates,
            [incoming, completed],
        )

        self.assertEqual(admitted, candidates)

    def test_malformed_existing_request_fails_closed(self):
        incoming = make_pod(
            "incoming",
            containers=[make_container("1", "1Gi")],
        )

        existing = make_pod(
            "existing",
            phase="Running",
            node_name="node-a",
            containers=[make_container("not-a-quantity", "1Gi")],
        )

        with self.assertRaises(ResourceAccountingError):
            resource_fit_candidates(
                incoming,
                [make_candidate()],
                [incoming, existing],
            )

    def test_missing_allocatable_resource_fails_closed(self):
        incoming = make_pod(
            "incoming",
            containers=[make_container("1", "1Gi")],
        )

        candidate = make_candidate()
        del candidate["allocatable"]["memory"]

        with self.assertRaises(ResourceAccountingError):
            resource_fit_candidates(
                incoming,
                [candidate],
                [incoming],
            )


if __name__ == "__main__":
    unittest.main()
