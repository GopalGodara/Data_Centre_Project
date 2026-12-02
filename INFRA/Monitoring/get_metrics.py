import os
import json
import time
import math
import requests


PROMETHEUS_URL = os.getenv(
    "PROMETHEUS_URL", "http://localhost:9090"
).rstrip("/")

REQUEST_TIMEOUT = 10
WINDOW = 12
STEP = 60


class MetricsUnavailable(Exception):
    """Raised when valid, fresh node telemetry cannot be retrieved."""
    pass


def _prometheus_query(endpoint, query, **params):
    """Execute a Prometheus API query and validate its response."""
    try:
        response = requests.get(
            f"{PROMETHEUS_URL}/api/v1/{endpoint}",
            params={"query": query, **params},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        payload = response.json()

        if payload.get("status") != "success":
            raise MetricsUnavailable(
                f"Prometheus query failed: {payload.get('error', 'Unknown error')}"
            )

        return payload["data"]["result"]

    except MetricsUnavailable:
        raise
    except (requests.exceptions.RequestException, ValueError, KeyError) as exc:
        raise MetricsUnavailable(
            f"Prometheus request failed: {exc}"
        ) from exc


def fetch_node_window(node_name):
    """
    Fetch 12 real CPU and RAM utilization samples for one Kubernetes node.

    Returns:
        {"cpu": [12 values], "ram": [12 values]}

    All values are utilization fractions between 0 and 1.
    """

    if not node_name:
        raise MetricsUnavailable("Node name cannot be empty")

    # Resolve Kubernetes node name to its node-exporter instance.
    node_query = (
        f"node_uname_info{{nodename={json.dumps(node_name)}}}"
    )

    node_results = _prometheus_query("query", node_query)

    if len(node_results) != 1:
        raise MetricsUnavailable(
            f"Expected exactly one exporter for node {node_name}; "
            f"found {len(node_results)}"
        )

    instance = node_results[0].get("metric", {}).get("instance")

    if not instance:
        raise MetricsUnavailable(
            f"No instance label found for node {node_name}"
        )

    # Escape the instance label safely for PromQL.
    instance_label = json.dumps(instance)

    cpu_query = (
        "1 - avg by (instance) ("
        "rate(node_cpu_seconds_total{"
        f'mode="idle",instance={instance_label}'
        "}[2m]))"
    )

    ram_query = (
        "1 - ("
        f"node_memory_MemAvailable_bytes{{instance={instance_label}}}"
        " / "
        f"node_memory_MemTotal_bytes{{instance={instance_label}}}"
        ")"
    )

    # Align the range to minute boundaries: 12 samples, 60 seconds apart.
    now = time.time()
    end = int(now // STEP) * STEP
    start = end - (WINDOW - 1) * STEP

    range_params = {
        "start": start,
        "end": end,
        "step": STEP,
    }

    cpu_results = _prometheus_query(
        "query_range", cpu_query, **range_params
    )
    ram_results = _prometheus_query(
        "query_range", ram_query, **range_params
    )

    def extract_samples(results, metric_name):
        if len(results) != 1:
            raise MetricsUnavailable(
                f"Expected one {metric_name} series; found {len(results)}"
            )

        samples = results[0].get("values", [])

        if len(samples) != WINDOW:
            raise MetricsUnavailable(
                f"Expected {WINDOW} {metric_name} samples; "
                f"received {len(samples)}"
            )

        timestamps = []
        values = []

        try:
            for timestamp, raw_value in samples:
                timestamp = float(timestamp)
                value = float(raw_value)

                if not math.isfinite(timestamp):
                    raise ValueError("Non-finite timestamp")

                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(
                        f"Invalid {metric_name} value: {value}"
                    )

                timestamps.append(timestamp)
                values.append(value)

        except (TypeError, ValueError) as exc:
            raise MetricsUnavailable(
                f"Invalid {metric_name} samples: {exc}"
            ) from exc

        return timestamps, values

    cpu_timestamps, cpu_values = extract_samples(
        cpu_results, "CPU"
    )
    ram_timestamps, ram_values = extract_samples(
        ram_results, "RAM"
    )

    # Both metrics must describe exactly the same time window.
    if cpu_timestamps != ram_timestamps:
        raise MetricsUnavailable(
            "CPU and RAM timestamps do not match"
        )

    # Confirm samples are exactly 60 seconds apart.
    for previous, current in zip(
        cpu_timestamps, cpu_timestamps[1:]
    ):
        if current - previous != STEP:
            raise MetricsUnavailable(
                "Samples are not exactly 60 seconds apart"
            )

    # Latest sample must be fresh.
    latest_age = time.time() - cpu_timestamps[-1]

    if latest_age < 0 or latest_age > 90:
        raise MetricsUnavailable(
            f"Latest telemetry is stale ({latest_age:.1f} seconds old)"
        )

    return {
        "cpu": cpu_values,
        "ram": ram_values,
    }
