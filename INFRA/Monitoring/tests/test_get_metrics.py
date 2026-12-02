
import time
import unittest
from unittest.mock import patch, Mock

from INFRA.Monitoring.get_metrics import (
    fetch_node_window,
    MetricsUnavailable,
)


class TestFetchNodeWindow(unittest.TestCase):

    def setUp(self):
        self.now = time.time()
        self.timestamps = [
            self.now - 660 + i * 60
            for i in range(12)
        ]

    def response(self, results):
        mock = Mock()
        mock.raise_for_status.return_value = None
        mock.json.return_value = {
            "status": "success",
            "data": {"result": results},
        }
        return mock

    def valid_responses(self):
        node = self.response([{
            "metric": {"instance": "192.168.49.2:9100"}
        }])

        cpu = self.response([{
            "values": [
                [ts, "0.25"] for ts in self.timestamps
            ]
        }])

        ram = self.response([{
            "values": [
                [ts, "0.40"] for ts in self.timestamps
            ]
        }])

        return [node, cpu, ram]

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_success(self, mock_get):
        mock_get.side_effect = self.valid_responses()

        result = fetch_node_window("minikube")

        self.assertEqual(len(result["cpu"]), 12)
        self.assertEqual(len(result["ram"]), 12)
        self.assertTrue(all(v == 0.25 for v in result["cpu"]))
        self.assertTrue(all(v == 0.40 for v in result["ram"]))
        self.assertEqual(mock_get.call_count, 3)

        for call in mock_get.call_args_list:
            self.assertEqual(
                call.kwargs["timeout"], 10
            )

        self.assertIn(
            'instance="192.168.49.2:9100"',
            mock_get.call_args_list[1].kwargs["params"]["query"],
        )

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_unknown_node(self, mock_get):
        mock_get.return_value = self.response([])

        with self.assertRaises(MetricsUnavailable):
            fetch_node_window("unknown-node")

        self.assertEqual(mock_get.call_count, 1)

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_multiple_node_exporters(self, mock_get):
        mock_get.return_value = self.response([
            {"metric": {"instance": "node1:9100"}},
            {"metric": {"instance": "node2:9100"}},
        ])

        with self.assertRaises(MetricsUnavailable):
            fetch_node_window("minikube")

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_missing_samples(self, mock_get):
        responses = self.valid_responses()
        responses[1] = self.response([{
            "values": [
                [ts, "0.25"] for ts in self.timestamps[:5]
            ]
        }])
        mock_get.side_effect = responses

        with self.assertRaises(MetricsUnavailable):
            fetch_node_window("minikube")

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_stale_samples(self, mock_get):
        old = [self.now - 2000 + i * 60 for i in range(12)]

        responses = self.valid_responses()
        responses[1] = self.response([{
            "values": [[ts, "0.25"] for ts in old]
        }])
        responses[2] = self.response([{
            "values": [[ts, "0.40"] for ts in old]
        }])
        mock_get.side_effect = responses

        with self.assertRaises(MetricsUnavailable):
            fetch_node_window("minikube")

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_mismatched_timestamps(self, mock_get):
        responses = self.valid_responses()
        responses[2] = self.response([{
            "values": [
                [ts + 1, "0.40"] for ts in self.timestamps
            ]
        }])
        mock_get.side_effect = responses

        with self.assertRaises(MetricsUnavailable):
            fetch_node_window("minikube")

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_http_error(self, mock_get):
        error = Mock()
        error.raise_for_status.side_effect = (
            __import__("requests").exceptions.HTTPError("404")
        )
        mock_get.return_value = error

        with self.assertRaises(MetricsUnavailable):
            fetch_node_window("minikube")

    @patch("INFRA.Monitoring.get_metrics.requests.get")
    def test_invalid_metric_value(self, mock_get):
        responses = self.valid_responses()
        responses[1] = self.response([{
            "values": [
                [ts, "2.5"] for ts in self.timestamps
            ]
        }])
        mock_get.side_effect = responses

        with self.assertRaises(MetricsUnavailable):
            fetch_node_window("minikube")


if __name__ == "__main__":
    unittest.main()
