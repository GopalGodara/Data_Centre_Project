"""Collect timestamped Prometheus and Kubernetes node evidence.

This collector records raw operational evidence. It does not create
ground-truth TCN health labels and does not modify model checkpoints.
"""

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from kubernetes import client, config


PROMETHEUS_URL = os.getenv(
    "PROMETHEUS_URL", "http://localhost:9090"
).rstrip("/")

REQUEST_TIMEOUT = 10
WINDOW = 12
STEP = 60
MAX_TELEMETRY_AGE_SECONDS = 90
MAX_CONDITION_HEARTBEAT_AGE_SECONDS = 180
MAX_LEASE_AGE_SECONDS = 90

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "Data"
    / "tcn_evidence"
    / "node_evidence.jsonl"
)


class EvidenceCollectionError(RuntimeError):
    """Raised when required evidence cannot be collected."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_timestamp(value):
    if value is None:
        return None

    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed.astimezone(timezone.utc)


def iso_timestamp(value):
    parsed = parse_timestamp(value)
    return parsed.isoformat() if parsed else None


def prometheus_query(endpoint, query, **params):
    try:
        response = requests.get(
            f"{PROMETHEUS_URL}/api/v1/{endpoint}",
            params={"query": query, **params},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()

        if payload.get("status") != "success":
            raise EvidenceCollectionError(
                "Prometheus query failed: "
                + str(payload.get("error", "unknown error"))
            )

        return payload["data"]["result"]

    except EvidenceCollectionError:
        raise
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise EvidenceCollectionError(
            f"Prometheus API request failed: {exc}"
        ) from exc


def fetch_timestamped_telemetry(node_name):
    """Return 12 aligned CPU/RAM samples, retaining their timestamps."""

    if not node_name:
        raise EvidenceCollectionError("Node name cannot be empty")

    node_query = (
        f"node_uname_info{{nodename={json.dumps(node_name)}}}"
    )
    node_results = prometheus_query("query", node_query)

    if len(node_results) != 1:
        raise EvidenceCollectionError(
            f"Expected one exporter for {node_name}; "
            f"found {len(node_results)}"
        )

    instance = (
        node_results[0].get("metric", {}).get("instance")
    )
    if not instance:
        raise EvidenceCollectionError(
            f"No exporter instance found for {node_name}"
        )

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

    end = int(time.time() // STEP) * STEP
    start = end - (WINDOW - 1) * STEP
    params = {
        "start": start,
        "end": end,
        "step": STEP,
    }

    cpu_result = prometheus_query(
        "query_range", cpu_query, **params
    )
    ram_result = prometheus_query(
        "query_range", ram_query, **params
    )

    def extract(result, metric_name):
        if len(result) != 1:
            raise EvidenceCollectionError(
                f"Expected one {metric_name} series; "
                f"found {len(result)}"
            )

        samples = result[0].get("values", [])
        if len(samples) != WINDOW:
            raise EvidenceCollectionError(
                f"Expected {WINDOW} {metric_name} samples; "
                f"received {len(samples)}"
            )

        output = []
        for raw_timestamp, raw_value in samples:
            try:
                timestamp = float(raw_timestamp)
                value = float(raw_value)
            except (TypeError, ValueError) as exc:
                raise EvidenceCollectionError(
                    f"Invalid {metric_name} sample: {exc}"
                ) from exc

            if not math.isfinite(timestamp):
                raise EvidenceCollectionError(
                    f"Non-finite {metric_name} timestamp"
                )
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise EvidenceCollectionError(
                    f"Invalid {metric_name} utilization: {value}"
                )

            output.append({
                "timestamp": datetime.fromtimestamp(
                    timestamp, timezone.utc
                ).isoformat(),
                "value": value,
            })

        return output

    cpu = extract(cpu_result, "CPU")
    ram = extract(ram_result, "RAM")

    cpu_times = [item["timestamp"] for item in cpu]
    ram_times = [item["timestamp"] for item in ram]

    if cpu_times != ram_times:
        raise EvidenceCollectionError(
            "CPU and RAM sample timestamps do not match"
        )

    numeric_times = [
        datetime.fromisoformat(value).timestamp()
        for value in cpu_times
    ]

    for previous, current in zip(
        numeric_times, numeric_times[1:]
    ):
        if current - previous != STEP:
            raise EvidenceCollectionError(
                "Telemetry samples are not 60 seconds apart"
            )

    latest_age = time.time() - numeric_times[-1]
    if latest_age < 0 or latest_age > MAX_TELEMETRY_AGE_SECONDS:
        raise EvidenceCollectionError(
            f"Latest telemetry is stale ({latest_age:.1f}s)"
        )

    return {
        "exporter_instance": instance,
        "sample_count": WINDOW,
        "step_seconds": STEP,
        "latest_sample_age_seconds": round(latest_age, 2),
        "cpu": cpu,
        "ram": ram,
    }


def create_kubernetes_client():
    configuration = client.Configuration()
    config.load_kube_config(
        client_configuration=configuration
    )

    configuration.verify_ssl = True
    ca_path = Path.home() / ".minikube" / "ca.crt"

    if not ca_path.exists():
        raise FileNotFoundError(
            f"Minikube CA certificate not found: {ca_path}"
        )

    configuration.ssl_ca_cert = str(ca_path)
    return client.CoreV1Api(client.ApiClient(configuration))


def condition_evidence(node):
    conditions = {}

    for condition in (node.status.conditions or []):
        conditions[condition.type] = {
            "status": condition.status,
            "reason": condition.reason,
            "message": condition.message,
            "last_heartbeat_time": iso_timestamp(
                condition.last_heartbeat_time
            ),
            "last_transition_time": iso_timestamp(
                condition.last_transition_time
            ),
        }

    required = (
        "Ready",
        "MemoryPressure",
        "DiskPressure",
        "PIDPressure",
    )

    missing = [
        name for name in required if name not in conditions
    ]

    heartbeat_ages = []
    for name in required:
        value = conditions.get(name, {}).get(
            "last_heartbeat_time"
        )
        if value:
            heartbeat = parse_timestamp(value)
            heartbeat_ages.append(
                (
                    datetime.now(timezone.utc) - heartbeat
                ).total_seconds()
            )

    heartbeat_stale = (
        not heartbeat_ages
        or max(heartbeat_ages) > MAX_CONDITION_HEARTBEAT_AGE_SECONDS
        or min(heartbeat_ages) < 0
    )

    return {
        "conditions": conditions,
        "missing_conditions": missing,
        "condition_heartbeat_stale": heartbeat_stale,
    }


def collect_node_lease(coordination, node_name):
    try:
        lease = coordination.read_namespaced_lease(
            name=node_name,
            namespace="kube-node-lease",
            _request_timeout=REQUEST_TIMEOUT,
        )

        renew_time = iso_timestamp(lease.spec.renew_time)
        if renew_time is None:
            raise EvidenceCollectionError(
                "Node Lease has no renewTime"
            )

        age = (
            datetime.now(timezone.utc)
            - parse_timestamp(renew_time)
        ).total_seconds()

        return {
            "available": True,
            "observed_at": utc_now(),
            "renew_time": renew_time,
            "holder_identity": lease.spec.holder_identity,
            "age_seconds": round(age, 2),
            "fresh": 0 <= age <= MAX_LEASE_AGE_SECONDS,
        }

    except Exception as exc:
        return {
            "available": False,
            "observed_at": utc_now(),
            "renew_time": None,
            "holder_identity": None,
            "age_seconds": None,
            "fresh": False,
            "error": str(exc),
        }


def assess_operational_condition(condition_data, lease_data):
    conditions = condition_data["conditions"]

    ready_status = conditions.get(
        "Ready", {}
    ).get("status")

    pressure_true = any(
        conditions.get(name, {}).get("status") == "True"
        for name in (
            "MemoryPressure",
            "DiskPressure",
            "PIDPressure",
        )
    )

    if ready_status == "False" or pressure_true:
        return "ADVERSE_CONDITION"

    if (
        condition_data["missing_conditions"]
        or ready_status != "True"
        or not lease_data.get("available")
        or not lease_data.get("fresh")
    ):
        return "UNCERTAIN"

    if all(
        conditions[name]["status"] == "False"
        for name in (
            "MemoryPressure",
            "DiskPressure",
            "PIDPressure",
        )
    ):
        return "READY_NO_PRESSURE"

    return "UNCERTAIN"


def collect_node_events(v1, node_name):
    """Capture currently retained Node events; these are not labels."""

    try:
        response = v1.list_event_for_all_namespaces(
            field_selector=(
                "involvedObject.kind=Node,"
                f"involvedObject.name={node_name}"
            ),
            _request_timeout=REQUEST_TIMEOUT,
        )

        events = []
        for event in response.items:
            events.append({
                "uid": event.metadata.uid,
                "resource_version": event.metadata.resource_version,
                "namespace": event.metadata.namespace,
                "reason": event.reason,
                "message": event.message,
                "type": event.type,
                "count": event.count,
                "first_timestamp": iso_timestamp(
                    event.first_timestamp
                ),
                "last_timestamp": iso_timestamp(
                    event.last_timestamp
                ),
                "event_time": iso_timestamp(event.event_time),
                "creation_timestamp": iso_timestamp(
                    event.metadata.creation_timestamp
                ),
            })

        return {
            "available": True,
            "observed_at": utc_now(),
            "events": events,
        }

    except Exception as exc:
        return {
            "available": False,
            "observed_at": utc_now(),
            "events": [],
            "error": str(exc),
        }


def determine_collection_status(telemetry, kubernetes):
    """Describe collection completeness, not operational node health."""
    has_telemetry = telemetry is not None
    has_node_snapshot = kubernetes is not None

    lease_data = (kubernetes or {}).get("lease") or {}
    has_lease = lease_data.get("available") is True

    if has_telemetry and has_node_snapshot and has_lease:
        return "COMPLETE"
    if has_telemetry or has_node_snapshot:
        return "PARTIAL"
    return "FAILED"


def collect_node(v1, coordination, node_name):
    record = {
        "schema_version": "tcn-node-evidence-v2",
        "collected_at": utc_now(),
        "node_name": node_name,
        "telemetry_observed_at": None,
        "sources": {
            "telemetry": "Prometheus node-exporter",
            "conditions": "Kubernetes CoreV1 API",
            "events": "Kubernetes CoreV1 API",
        },
        "telemetry": None,
        "kubernetes": None,
        "collection_status": "UNCERTAIN",
        "errors": [],
    }

    try:
        record["telemetry"] = fetch_timestamped_telemetry(
            node_name
        )
        record["telemetry_observed_at"] = utc_now()
    except Exception as exc:
        record["errors"].append({
            "source": "prometheus",
            "error": str(exc),
        })

    try:
        node = v1.read_node(
            name=node_name,
            _request_timeout=REQUEST_TIMEOUT,
        )
        node_snapshot_observed_at = utc_now()
        condition_data = condition_evidence(node)
        lease_data = collect_node_lease(coordination, node_name)

        record["kubernetes"] = {
            "uid": node.metadata.uid,
            "resource_version": node.metadata.resource_version,
            "creation_timestamp": iso_timestamp(
                node.metadata.creation_timestamp
            ),
            "internal_ip": next(
                (
                    address.address
                    for address in (node.status.addresses or [])
                    if address.type == "InternalIP"
                ),
                None,
            ),
            "node_snapshot_observed_at": (
                node_snapshot_observed_at
            ),
            **condition_data,
            "lease": lease_data,
            "operational_condition_summary": (
                assess_operational_condition(
                    condition_data, lease_data
                )
            ),
            "events": collect_node_events(v1, node_name),
        }
    except Exception as exc:
        record["errors"].append({
            "source": "kubernetes",
            "error": str(exc),
        })

    record["collection_status"] = determine_collection_status(
        record["telemetry"],
        record["kubernetes"],
    )

    return record


def append_record(output_path, record):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(record, sort_keys=True, allow_nan=False)
            + "\n"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Collect timestamped TCN node evidence"
    )
    parser.add_argument(
        "--nodes",
        default="minikube,minikube-m02",
        help="Comma-separated Kubernetes node names",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Append-only JSONL output path",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=0,
        help="Repeat interval in seconds; 0 means one collection",
    )
    args = parser.parse_args()

    if args.interval and args.interval < STEP:
        parser.error("--interval must be at least 60 seconds")

    nodes = [
        value.strip()
        for value in args.nodes.split(",")
        if value.strip()
    ]
    if not nodes:
        parser.error("At least one node is required")

    output_path = Path(args.output).expanduser()
    v1 = create_kubernetes_client()
    coordination = client.CoordinationV1Api(v1.api_client)

    print(f"Output: {output_path}")
    print(f"Nodes: {', '.join(nodes)}")

    while True:
        cycle_started = time.time()

        for node_name in nodes:
            record = collect_node(v1, coordination, node_name)
            append_record(output_path, record)

            print(
                f"{node_name}: {record['collection_status']} "
                f"| condition summary: "
                f"{(record.get('kubernetes') or {}).get('operational_condition_summary', 'UNKNOWN')} "
                f"| errors: {len(record['errors'])}"
            )

        if args.interval == 0:
            break

        elapsed = time.time() - cycle_started
        time.sleep(max(0, args.interval - elapsed))


if __name__ == "__main__":
    main()
