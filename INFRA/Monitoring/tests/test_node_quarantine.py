
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from Serving.scheduler_main import CarbonScheduler


def make_node(name):
    labels = {
        "node-a": {
            "carbon-aware.io/cluster": "green",
            "carbon-aware.io/site": "IN-NE",
        },
        "node-b": {
            "carbon-aware.io/cluster": "brown",
            "carbon-aware.io/site": "IN-EA",
        },
        "minikube": {
            "carbon-aware.io/cluster": "green",
            "carbon-aware.io/site": "IN-NE",
        },
    }

    return SimpleNamespace(
        metadata=SimpleNamespace(name=name, labels=labels.get(name, {})),
        spec=SimpleNamespace(unschedulable=False),
        status=SimpleNamespace(
            conditions=[
                SimpleNamespace(type="Ready", status="True")
            ],
            allocatable={
                "cpu": "4",
                "memory": "8Gi",
            },
        ),
    )


class TestNodeQuarantine(unittest.TestCase):

    def setUp(self):
        self.scheduler = CarbonScheduler.__new__(CarbonScheduler)
        self.scheduler.quarantined_nodes = set()
        self.scheduler.cordon_dry_run = True

        self.nodes = [make_node("node-a"), make_node("node-b")]

        self.scheduler.v1 = SimpleNamespace(
            list_node=lambda **kwargs: SimpleNamespace(items=self.nodes)
        )

        self.scheduler.r = SimpleNamespace(
            get=lambda key: json.dumps({
                "node-a": "green",
                "node-b": "brown",
                "minikube": "green",
            })
        )

    @patch("Serving.scheduler_main.fetch_node_window", return_value={
        "cpu": [0.1] * 12,
        "ram": [0.2] * 12,
    })
    def test_unhealthy_node_is_quarantined(self, _):
        with patch.object(
            self.scheduler, "check_health",
            side_effect=[0.2, 0.8]
        ):
            self.scheduler.refresh_node_health()

        self.assertIn("node-a", self.scheduler.quarantined_nodes)
        self.assertNotIn("node-a", {
            n["name"] for n in self.scheduler.get_nodes()
        })

    @patch("Serving.scheduler_main.fetch_node_window", return_value={
        "cpu": [0.1] * 12,
        "ram": [0.2] * 12,
    })
    def test_healthy_node_is_restored(self, _):
        self.scheduler.quarantined_nodes.add("node-a")

        with patch.object(
            self.scheduler, "check_health",
            return_value=0.8
        ):
            self.scheduler.refresh_node_health()

        self.assertNotIn("node-a", self.scheduler.quarantined_nodes)
        self.assertIn("node-a", {
            n["name"] for n in self.scheduler.get_nodes()
        })

    @patch("Serving.scheduler_main.fetch_node_window", return_value={
        "cpu": [0.1] * 12,
        "ram": [0.2] * 12,
    })
    def test_only_ready_node_is_never_quarantined(self, _):
        self.nodes = [make_node("minikube")]

        with patch.object(
            self.scheduler, "check_health",
            return_value=0.1
        ):
            self.scheduler.refresh_node_health()

        self.assertNotIn("minikube", self.scheduler.quarantined_nodes)
        self.assertEqual(
            [n["name"] for n in self.scheduler.get_nodes()],
            ["minikube"],
        )


if __name__ == "__main__":
    unittest.main()
