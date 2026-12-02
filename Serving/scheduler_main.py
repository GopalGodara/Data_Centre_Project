
"""
Carbon-Aware Kubernetes Scheduler.

Pending Pods -> Redis Carbon Data -> TCN Health Gate ->
Worker Profiles -> Carbon Decision -> Safety Check -> Kubernetes Binding.

Includes periodic retry/reconciliation for Pending pods.
Kubernetes node cordon/uncordon remains dry-run only.
"""

import sys
import time
import json
import subprocess
import queue
import threading
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
import redis
from kubernetes import client, config, watch


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from INFRA.Monitoring.get_metrics import (
    fetch_node_window,
    MetricsUnavailable,
)
from INFRA.Monitoring.worker_profiles import assign_worker_profiles
from INFRA.Monitoring.resource_admission import (
    ResourceAccountingError,
    resource_capacity_snapshot,
)

from INFRA.Workload.workload_contract import (
    validate_workload_contract,
    WorkloadContractError,
)
from INFRA.Network.path_cost_estimator import (
    estimate_transfer,
    NetworkEstimateError,
)


# ---------------------------------------------------------
# Scheduler configuration
# ---------------------------------------------------------

NORM = 1000.0

HEALTH_THRESHOLD = 0.5
SAFETY_UTIL_LIMIT = 0.90

CORDON_DRY_RUN = True

NODE_HEALTH_REFRESH_SECONDS = 900
PENDING_RETRY_SECONDS = 60

# Explicit Kubernetes API request timeouts (connect, read), seconds.
KUBERNETES_API_TIMEOUT = (3, 10)
# The watch server timeout is 30s, so its read timeout must exceed it.
KUBERNETES_WATCH_TIMEOUT = (3, 35)


REDIS_KEYS = {
    "now_green": "ci:now:green",
    "now_brown": "ci:now:brown",
    "fc_green": "ci:fc:green",
    "fc_brown": "ci:fc:brown",
    "cluster_map": "cluster:map",
    "last_green": "ci:last:green",
    "last_brown": "ci:last:brown",
    "observation_timestamp": "ci:meta:observation_timestamp",
    "published_at": "ci:meta:published_at",
    "forecast_source": "ci:meta:forecast_source",
    "allow_persistence_forecast": "ci:meta:allow_persistence_forecast",
}

NODE_LABEL_KEY = "carbon-aware.io/cluster"
SITE_LABEL_KEY = "carbon-aware.io/site"

GREEN_SITES = {"IN-NE", "IN-NO", "IN-SO"}
BROWN_SITES = {"IN-EA", "IN-WE"}


class CarbonScheduler:

    def __init__(self):
        print("=" * 60)
        print("Initializing Carbon-Aware Scheduler")
        print("=" * 60)

        # Kubernetes configuration
        try:
            configuration = client.Configuration()
            config.load_kube_config(
                client_configuration=configuration
            )

            configuration.verify_ssl = True

            ca_path = Path.home() / ".minikube" / "ca.crt"

            if not ca_path.exists():
                raise FileNotFoundError(
                    f"Minikube CA cert not found at {ca_path}"
                )

            configuration.ssl_ca_cert = str(ca_path)

            api_client = client.ApiClient(configuration)
            self.v1 = client.CoreV1Api(api_client)

        except Exception as exc:
            print(f"Failed to load kube config: {exc}")
            raise

        self.watch = watch.Watch()

        # In-memory quarantine; no actual Kubernetes cordon.
        self.quarantined_nodes = set()
        self.quarantine_lock = threading.Lock()
        self.cordon_dry_run = CORDON_DRY_RUN

        # In-memory retry tracking, keyed by namespace/name/UID.
        self.last_pod_attempt = {}
        # Serial background processing keeps slow per-Pod operations
        # from blocking Kubernetes watch event consumption.
        self.pending_pod_queue = queue.Queue(maxsize=1000)
        self.pending_queue_lock = threading.Lock()
        self.pending_worker_started = False

        # Redis connection
        self.r = redis.Redis(
            host="localhost",
            port=6379,
            decode_responses=True,
        )

        try:
            self.r.ping()
            print("Redis connected.")

        except redis.ConnectionError:
            print("Redis unavailable at startup. Will retry per-pod.")

        # Load TCN health model
        tcn_path = ROOT / "Artifacts" / "tcn_health_model.pth"

        if not tcn_path.exists():
            raise FileNotFoundError(
                f"TCN weights missing: {tcn_path}. "
                "Run ml_models/tcn/train.py first."
            )

        from ml_models.tcn.tcn_model import TCNHealthModel

        self.tcn = TCNHealthModel(num_metrics=2)

        self.tcn.load_state_dict(
            torch.load(tcn_path, map_location="cpu")
        )

        self.tcn.eval()

        print("TCN Health Monitor loaded.")

        # Strict canonical 11-state / 4-action policy.
        # This checkpoint is CQL-initialised; inference is deterministic.
        from ml_models.DQN.dqn_agent import DQNAgent

        policy_path = (
            ROOT
            / "Artifacts"
            / "dqn_online_11x4"
            / "cql_v2_initial_policy.pt"
        )

        if not policy_path.is_file():
            raise FileNotFoundError(
                f"Required 11/4 policy checkpoint missing: {policy_path}"
            )

        self.policy_agent = DQNAgent()
        policy_checkpoint = self.policy_agent.load(
            policy_path,
            load_optimizer=False,
        )
        self.policy_agent.policy_net.eval()

        print(
            "11/4 placement policy loaded: "
            "CQL-initialised, deterministic inference, "
            f"training_steps={self.policy_agent.training_steps}, "
            f"epsilon_metadata={self.policy_agent.epsilon:.4f}"
        )

    # -----------------------------------------------------
    # Shared worker eligibility
    # -----------------------------------------------------

    @staticmethod
    def _is_schedulable_worker(node):
        """
        Return True only for a Ready, schedulable worker
        with allocatable CPU and memory.

        This definition is shared by health protection
        and placement candidate discovery.
        """

        labels = node.metadata.labels or {}
        conditions = node.status.conditions or []
        allocatable = node.status.allocatable or {}

        is_ready = any(
            condition.type == "Ready"
            and condition.status == "True"
            for condition in conditions
        )

        is_control_plane = (
            "node-role.kubernetes.io/control-plane" in labels
            or "node-role.kubernetes.io/master" in labels
        )

        is_schedulable = not getattr(
            node.spec,
            "unschedulable",
            False,
        )

        has_resources = (
            "cpu" in allocatable
            and "memory" in allocatable
        )

        return (
            is_ready
            and not is_control_plane
            and is_schedulable
            and has_resources
        )

    # -----------------------------------------------------
    # Node health and quarantine
    # -----------------------------------------------------

    def refresh_node_health(self):
        """
        Monitor structurally eligible workers and simulate
        quarantine/recovery.

        Never quarantine the last remaining eligible worker.
        Quarantine is in-memory only; no Kubernetes cordon
        or uncordon operation is performed.
        """

        self._ensure_pending_worker_state()

        try:
            response = self.v1.list_node(_request_timeout=KUBERNETES_API_TIMEOUT)

        except Exception as exc:
            print(
                f"NODE MONITOR: unable to list nodes: {exc}"
            )
            return

        eligible_workers = [
            node
            for node in response.items
            if self._is_schedulable_worker(node)
        ]

        eligible_worker_names = {
            node.metadata.name
            for node in eligible_workers
        }

        # Track currently usable workers dynamically.
        # This prevents multiple unhealthy workers from
        # all being quarantined in the same refresh cycle.
        with self.quarantine_lock:
            remaining_eligible = (
                eligible_worker_names - self.quarantined_nodes
            )

        for node in eligible_workers:

            name = node.metadata.name

            try:
                window = fetch_node_window(name)

            except MetricsUnavailable as exc:
                print(
                    f"NODE MONITOR: {name} health UNKNOWN "
                    f"({exc}); retaining current state."
                )
                continue

            score = self.check_health(name, window)

            if score is None:
                print(
                    f"NODE MONITOR: {name} health UNKNOWN; "
                    "retaining current state."
                )
                continue

            if score < HEALTH_THRESHOLD:
                with self.quarantine_lock:
                    already_quarantined = (
                        name in self.quarantined_nodes
                    )
                    protect_last_worker = (
                        not already_quarantined
                        and len(remaining_eligible) <= 1
                    )

                    if (
                        not already_quarantined
                        and not protect_last_worker
                    ):
                        self.quarantined_nodes.add(name)
                        remaining_eligible.discard(name)

                if already_quarantined:
                    continue

                if protect_last_worker:
                    print(
                        f"NODE PROTECTION: {name} is the last "
                        "eligible worker. Quarantine prevented."
                    )
                    continue

                print(
                    f"DRY-RUN CORDON: {name} "
                    f"(TCN={score:.3f}). "
                    "No Kubernetes changes made."
                )

            else:
                with self.quarantine_lock:
                    was_quarantined = (
                        name in self.quarantined_nodes
                    )
                    if was_quarantined:
                        self.quarantined_nodes.remove(name)
                        remaining_eligible.add(name)

                if was_quarantined:
                    print(
                        f"DRY-RUN RECOVERY: {name} "
                        f"(TCN={score:.3f}). "
                        "Node restored to scheduler candidates."
                    )

    # -----------------------------------------------------
    # Worker discovery and eligibility
    # -----------------------------------------------------

    def get_nodes(self):
        """Return Ready workers with verified Redis and Kubernetes site identity."""
        self._ensure_pending_worker_state()

        response = self.v1.list_node(_request_timeout=KUBERNETES_API_TIMEOUT)

        eligible_workers = [
            node
            for node in response.items
            if self._is_schedulable_worker(node)
        ]

        protect_only_eligible_worker = len(eligible_workers) <= 1

        try:
            raw_map = self.r.get(REDIS_KEYS["cluster_map"])

            if not raw_map:
                print(
                    "Worker mapping missing in Redis. "
                    "No placement candidates."
                )
                return []

            cluster_map = json.loads(raw_map)

            if not isinstance(cluster_map, dict):
                print("Invalid Redis worker mapping: expected a JSON object.")
                return []

        except (
            redis.exceptions.RedisError,
            TypeError,
            ValueError,
        ) as exc:
            print(f"Could not read worker mapping from Redis: {exc}")
            return []

        nodes = []

        for node in eligible_workers:
            name = node.metadata.name
            labels = node.metadata.labels or {}
            allocatable = node.status.allocatable or {}

            with self.quarantine_lock:
                is_quarantined = name in self.quarantined_nodes

            if not protect_only_eligible_worker and is_quarantined:
                continue

            redis_cluster = str(
                cluster_map.get(name, "")
            ).strip().lower()

            kube_cluster = str(
                labels.get(NODE_LABEL_KEY, "")
            ).strip().lower()

            site = str(
                labels.get(SITE_LABEL_KEY, "")
            ).strip().upper()

            expected_cluster = (
                "green" if site in GREEN_SITES
                else "brown" if site in BROWN_SITES
                else None
            )

            if redis_cluster not in ("green", "brown"):
                print(
                    f"{name}: missing or invalid Redis cluster mapping; "
                    "excluded."
                )
                continue

            if kube_cluster not in ("green", "brown"):
                print(
                    f"{name}: missing or invalid Kubernetes cluster label; "
                    "excluded."
                )
                continue

            if expected_cluster is None:
                print(
                    f"{name}: missing or unknown site label '{site}'; "
                    "excluded."
                )
                continue

            if not (
                redis_cluster == kube_cluster == expected_cluster
            ):
                print(
                    f"{name}: site/cluster identity mismatch "
                    f"(Redis={redis_cluster}, Kubernetes={kube_cluster}, "
                    f"site={site}); excluded."
                )
                continue

            if "cpu" not in allocatable or "memory" not in allocatable:
                print(f"{name}: allocatable CPU/memory missing; excluded.")
                continue

            nodes.append({
                "name": name,
                "cluster": redis_cluster,
                "site": site,
                "allocatable": {
                    "cpu": allocatable["cpu"],
                    "memory": allocatable["memory"],
                },
            })

        return nodes

    # -----------------------------------------------------
    # TCN health inference
    # -----------------------------------------------------

    def check_health(self, node_name, window=None):
        """Calculate TCN health from Prometheus CPU/RAM samples."""

        try:
            if window is None:
                window = fetch_node_window(node_name)

        except MetricsUnavailable as exc:
            print(
                f"{node_name}: telemetry unavailable ({exc})"
            )
            return None

        sample = torch.tensor(
            [window["cpu"], window["ram"]],
            dtype=torch.float32,
        ).unsqueeze(0)

        with torch.no_grad():
            return float(
                self.tcn(sample).item()
            )

    # -----------------------------------------------------
    # Redis carbon data
    # -----------------------------------------------------

    def read_carbon_from_redis(self):
        """Read a fresh carbon snapshot with validated forecast provenance."""

        from datetime import datetime, timezone, timedelta

        max_age = timedelta(hours=2)
        max_future_skew = timedelta(minutes=5)
        now = datetime.now(timezone.utc)

        try:
            values = self.r.mget([
                REDIS_KEYS["now_green"],
                REDIS_KEYS["now_brown"],
                REDIS_KEYS["fc_green"],
                REDIS_KEYS["fc_brown"],
                REDIS_KEYS["observation_timestamp"],
                REDIS_KEYS["published_at"],
                REDIS_KEYS["forecast_source"],
                REDIS_KEYS["allow_persistence_forecast"],
            ])

            if len(values) != 8 or any(
                value is None for value in values
            ):
                raise ValueError("Carbon snapshot or provenance is incomplete")

            (
                c_g_raw,
                c_b_raw,
                fc_g_raw,
                fc_b_raw,
                observation_raw,
                published_raw,
                forecast_source_raw,
                allow_persistence_raw,
            ) = values

            observation_time = datetime.fromisoformat(
                observation_raw.replace("Z", "+00:00")
            )
            published_time = datetime.fromisoformat(
                published_raw.replace("Z", "+00:00")
            )

            if (
                observation_time.tzinfo is None
                or published_time.tzinfo is None
            ):
                raise ValueError("Carbon timestamps must include timezone")

            observation_time = observation_time.astimezone(timezone.utc)
            published_time = published_time.astimezone(timezone.utc)

            if observation_time > now + max_future_skew:
                raise ValueError("Carbon observation timestamp is in the future")

            if published_time > now + max_future_skew:
                raise ValueError("Carbon publication timestamp is in the future")

            if published_time < observation_time:
                raise ValueError("Publication precedes observation")

            if now - observation_time > max_age:
                raise ValueError("Carbon observation is stale")

            if now - published_time > max_age:
                raise ValueError("Carbon publication is stale")

            forecast_source = str(forecast_source_raw).strip().upper()
            allow_value = str(allow_persistence_raw).strip().lower()

            if allow_value not in ("true", "false"):
                raise ValueError("Invalid persistence forecast permission")

            allow_persistence = allow_value == "true"

            if forecast_source == "PATCHTST":
                if allow_persistence:
                    raise ValueError(
                        "PATCHTST snapshot has inconsistent persistence permission"
                    )
            elif forecast_source == "PERSISTENCE":
                if not allow_persistence:
                    raise ValueError(
                        "PERSISTENCE forecast lacks explicit permission"
                    )
            else:
                raise ValueError(
                    f"Unsupported forecast source: {forecast_source}"
                )

            c_g = float(c_g_raw)
            c_b = float(c_b_raw)
            fc_g = json.loads(fc_g_raw)
            fc_b = json.loads(fc_b_raw)

            if (
                not isinstance(fc_g, list)
                or not isinstance(fc_b, list)
                or len(fc_g) != 24
                or len(fc_b) != 24
            ):
                raise ValueError("Carbon forecasts must contain 24 values")

            fc_g_values = [float(value) for value in fc_g]
            fc_b_values = [float(value) for value in fc_b]

            numeric_values = [c_g, c_b] + fc_g_values + fc_b_values

            if not all(
                np.isfinite(value) and value >= 0
                for value in numeric_values
            ):
                raise ValueError(
                    "Carbon snapshot contains non-finite or negative values"
                )

            return {
                "c_green": c_g / NORM,
                "c_brown": c_b / NORM,
                "fc_green": fc_g_values[0] / NORM,
                "fc_brown": fc_b_values[0] / NORM,
                "forecast_source": forecast_source,
                "allow_persistence_forecast": allow_persistence,
                "observation_timestamp": observation_time.isoformat(),
                "published_at": published_time.isoformat(),
            }

        except (
            redis.exceptions.RedisError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
        ) as exc:
            raise ValueError(
                f"Fresh carbon snapshot unavailable: {exc}"
            ) from exc

    # -----------------------------------------------------
    # -----------------------------------------------------
    # Live 11-state / 4-action policy adapter
    # -----------------------------------------------------

    @staticmethod
    def _pod_elapsed_seconds(pod):
        """Return elapsed pod age, or None if creation time is invalid."""

        created = getattr(pod.metadata, "creation_timestamp", None)

        if created is None:
            return None

        if isinstance(created, str):
            try:
                created = datetime.fromisoformat(
                    created.replace("Z", "+00:00")
                )
            except ValueError:
                return None

        if not isinstance(created, datetime):
            return None

        if created.tzinfo is None:
            return None

        return max(
            0.0,
            (datetime.now(timezone.utc) - created).total_seconds(),
        )

    @staticmethod
    def _clip01(value):
        value = float(value)

        if not np.isfinite(value):
            raise ValueError("Non-finite state feature")

        return float(np.clip(value, 0.0, 1.0))

    def build_live_state(
        self,
        carbon_data,
        queue_len,
        health_candidates,
        destination_records,
        health_score,
        deadline_slack,
        placement_inputs_valid,
        defer_valid,
    ):
        """Build the canonical 11-feature state for live workers."""

        green_records = [
            item for item in destination_records
            if item["cluster"] == "green"
        ]
        brown_records = [
            item for item in destination_records
            if item["cluster"] == "brown"
        ]

        green_net = min(
            (
                item["network_cost"]
                for item in green_records
            ),
            default=1.0,
        )
        brown_net = min(
            (
                item["network_cost"]
                for item in brown_records
            ),
            default=1.0,
        )

        cpu_headroom = max(
            (
                float(item.get("cpu_headroom", 0.0))
                for item in health_candidates
            ),
            default=0.0,
        )
        memory_headroom = max(
            (
                float(item.get("memory_headroom", 0.0))
                for item in health_candidates
            ),
            default=0.0,
        )

        # Missing carbon is represented conservatively in the numeric
        # state. Placement actions remain masked until carbon is valid.
        if carbon_data is None:
            carbon_features = (1.0, 1.0, 1.0, 1.0)
        else:
            carbon_features = (
                self._clip01(carbon_data["c_green"]),
                self._clip01(carbon_data["c_brown"]),
                self._clip01(carbon_data["fc_green"]),
                self._clip01(carbon_data["fc_brown"]),
            )

        state = np.asarray(
            [
                *carbon_features,
                self._clip01(green_net),
                self._clip01(brown_net),
                self._clip01(queue_len / 100.0),
                self._clip01(cpu_headroom),
                self._clip01(memory_headroom),
                self._clip01(health_score),
                self._clip01(deadline_slack),
            ],
            dtype=np.float32,
        )

        action_mask = np.asarray(
            [
                bool(placement_inputs_valid and green_records),
                bool(placement_inputs_valid and brown_records),
                bool(defer_valid),
                bool(placement_inputs_valid and destination_records),
            ],
            dtype=np.int64,
        )

        if state.shape != (11,):
            raise ValueError(
                f"Expected 11 state features, got {state.shape}"
            )

        if action_mask.shape != (4,) or not action_mask.any():
            raise ValueError(
                "No legal action available for this pod"
            )

        if not np.isfinite(state).all():
            raise ValueError("Live policy state contains non-finite values")

        return state, action_mask

    # Placement validation and Kubernetes binding
    # -----------------------------------------------------

    def validate_placement(self, node_name):
        """Refresh telemetry and recheck health/utilization before binding."""

        try:
            fresh_window = fetch_node_window(node_name)

            h_score = self.check_health(
                node_name,
                fresh_window,
            )

        except MetricsUnavailable as exc:
            print(
                f"FINAL SAFETY CHECK FAILED: {node_name}: "
                f"telemetry unavailable ({exc})"
            )
            return False

        except Exception as exc:
            print(
                f"FINAL SAFETY CHECK FAILED: {node_name}: "
                f"health inference error ({exc})"
            )
            return False

        if (
            h_score is None
            or not np.isfinite(h_score)
            or h_score < HEALTH_THRESHOLD
        ):
            print(
                f"FINAL SAFETY CHECK FAILED: {node_name}: "
                f"health={h_score}"
            )
            return False

        cpu_util = fresh_window["cpu"][-1]
        ram_util = fresh_window["ram"][-1]

        if max(cpu_util, ram_util) >= SAFETY_UTIL_LIMIT:
            print(
                f"FINAL SAFETY CHECK FAILED: {node_name} "
                f"CPU={cpu_util:.2f}, RAM={ram_util:.2f}"
            )
            return False

        print(
            f"Final safety check passed: {node_name} "
            f"health={h_score:.3f}, "
            f"CPU={cpu_util:.2f}, RAM={ram_util:.2f}"
        )

        return True

        return True

    def bind_pod_to_node(
        self,
        pod_name,
        namespace,
        node_name,
    ):
        """Bind a pod through the Kubernetes Binding subresource."""

        binding = {
            "apiVersion": "v1",
            "kind": "Binding",
            "metadata": {
                "name": pod_name,
            },
            "target": {
                "kind": "Node",
                "name": node_name,
                "apiVersion": "v1",
            },
        }

        cmd = [
            "kubectl",
            "create",
            "--raw",
            (
                f"/api/v1/namespaces/{namespace}/"
                f"pods/{pod_name}/binding"
            ),
            "-f",
            "-",
        ]

        try:
            result = subprocess.run(
                cmd,
                input=json.dumps(binding),
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode == 0:
                print(
                    f"Bound pod {pod_name} -> node {node_name}"
                )
                return True

            print(
                f"Binding failed: {result.stderr.strip()}"
            )
            return False

        except Exception as exc:
            print(f"Binding failed: {exc}")
            return False

    # -----------------------------------------------------
    # Main placement decision for one pod
    # -----------------------------------------------------

    def process_pending_pod(self, pod_event):
        """Process one Pending pod using the live 11-state / 4-action policy."""

        pod = pod_event["object"]
        pod_name = pod.metadata.name
        namespace = pod.metadata.namespace
        annotations = pod.metadata.annotations or {}

        print(f"\\n{'=' * 60}")
        print(f"Processing Pod: {pod_name}")
        print("=" * 60)

        # 1. Validate the explicit workload contract.
        containers = [
            {
                "name": container.name,
                "resources": {
                    "requests": dict(
                        container.resources.requests or {}
                    )
                },
            }
            for container in (pod.spec.containers or [])
        ]

        try:
            contract = validate_workload_contract(
                annotations,
                containers,
            )
        except (
            WorkloadContractError,
            ValueError,
            TypeError,
            AttributeError,
        ) as exc:
            print(
                f"INVALID WORKLOAD CONTRACT: {exc}. "
                "Pod remains Pending."
            )
            return

        # Deadline and defer calculations use the Kubernetes pod age.
        elapsed = self._pod_elapsed_seconds(pod)

        if elapsed is None:
            print(
                "POD CREATION TIME INVALID OR MISSING. "
                "Cannot verify deadline; pod remains Pending."
            )
            return

        deadline_seconds = float(contract["deadline_seconds"])
        max_wait_seconds = float(contract["max_wait_seconds"])

        remaining_deadline = deadline_seconds - elapsed
        remaining_wait = max_wait_seconds - elapsed

        if remaining_deadline <= 0:
            print(
                "WORKLOAD DEADLINE EXPIRED. "
                "No placement or defer action is permitted."
            )
            return

        deadline_slack = self._clip01(
            max(0.0, remaining_deadline) / deadline_seconds
        )

        defer_valid = (
            remaining_wait >= PENDING_RETRY_SECONDS
            and remaining_deadline >= PENDING_RETRY_SECONDS
        )

        print(
            f"Workload={contract['workload_class']} | "
            f"Data site={contract['data_site']} | "
            f"Deadline remaining={remaining_deadline:.1f}s | "
            f"Wait remaining={remaining_wait:.1f}s"
        )

        # 2. Discover actual labelled workers.
        try:
            nodes = self.get_nodes()
        except Exception as exc:
            print(f"WORKER DISCOVERY FAILED: {exc}. Pod remains Pending.")
            return

        if not nodes:
            print("NO ELIGIBLE WORKERS. Pod remains Pending.")
            return

        # 3. Resource admission against existing pod reservations.
        try:
            existing_pods = (
                self.v1.list_pod_for_all_namespaces(
                    watch=False,
                    _request_timeout=KUBERNETES_API_TIMEOUT,
                ).items
            )

            snapshots = resource_capacity_snapshot(
                pod,
                nodes,
                existing_pods,
            )
        except (
            ResourceAccountingError,
            ValueError,
            TypeError,
        ) as exc:
            print(
                f"RESOURCE ACCOUNTING FAILED: {exc}. "
                "Pod remains Pending."
            )
            return
        except Exception as exc:
            print(
                f"RESOURCE SNAPSHOT UNAVAILABLE: {exc}. "
                "Pod remains Pending."
            )
            return

        snapshots_by_name = {
            item["name"]: item
            for item in snapshots
        }

        # 4. Obtain live telemetry and run the existing TCN health gate.
        # A missing worker window makes placement globally fail-closed.
        telemetry_fresh = True
        telemetry_health_scores = []
        healthy_candidates = []

        for node in snapshots:
            node_name = node["name"]

            try:
                window = fetch_node_window(node_name)
            except MetricsUnavailable as exc:
                telemetry_fresh = False
                print(
                    f"{node_name}: telemetry unavailable; "
                    f"excluded ({exc})"
                )
                continue
            except Exception as exc:
                telemetry_fresh = False
                print(
                    f"{node_name}: telemetry error; "
                    f"excluded ({exc})"
                )
                continue

            try:
                h_score = self.check_health(node_name, window)
            except Exception as exc:
                print(
                    f"{node_name}: TCN inference failed; "
                    f"excluded ({exc})"
                )
                continue

            if h_score is None or not np.isfinite(float(h_score)):
                print(f"{node_name}: invalid health score; excluded")
                continue

            h_score = float(h_score)
            telemetry_health_scores.append(h_score)

            cpu_util = float(window["cpu"][-1])
            ram_util = float(window["ram"][-1])

            if (
                not np.isfinite(cpu_util)
                or not np.isfinite(ram_util)
                or not 0.0 <= cpu_util <= 1.0
                or not 0.0 <= ram_util <= 1.0
            ):
                print(f"{node_name}: invalid utilization; excluded")
                continue

            if h_score < HEALTH_THRESHOLD:
                print(
                    f"{node_name}: health={h_score:.3f}; "
                    "below threshold, excluded"
                )
                continue

            if max(cpu_util, ram_util) >= SAFETY_UTIL_LIMIT:
                print(
                    f"{node_name}: utilization >= 90%; excluded"
                )
                continue

            if not node.get("resource_fit", False):
                print(
                    f"{node_name}: CPU/memory request does not fit; "
                    "excluded"
                )
                continue

            healthy_candidates.append({
                **node,
                "health": h_score,
                "window": window,
                "load": max(cpu_util, ram_util),
            })

            print(
                f"{node_name}: health={h_score:.3f}, "
                f"CPU={cpu_util:.3f}, RAM={ram_util:.3f} -> ADMIT"
            )

        mean_health = (
            float(np.mean(telemetry_health_scores))
            if telemetry_health_scores
            else 0.0
        )

        # Profile only workers that passed health, utilization and
        # resource admission.
        if healthy_candidates:
            try:
                healthy_candidates = assign_worker_profiles(
                    healthy_candidates
                )
            except (ValueError, RuntimeError, TypeError) as exc:
                print(
                    f"WORKER PROFILING FAILED: {exc}. "
                    "Pod remains Pending."
                )
                return

        for candidate in healthy_candidates:
            print(
                f"Worker profile: {candidate['name']} -> "
                f"{candidate['profile_id']}"
            )

        # 5. Read carbon snapshot. Carbon failure disables all placement
        # actions, but a valid deadline-constrained DEFER may remain legal.
        carbon_data = None

        try:
            carbon_data = self.read_carbon_from_redis()
        except ValueError as exc:
            print(
                f"CARBON DATA UNAVAILABLE: {exc}. "
                "Placement actions disabled."
            )

        if carbon_data is not None:
            print(
                f"Carbon: Green={carbon_data['c_green']:.3f}, "
                f"Brown={carbon_data['c_brown']:.3f}, "
                f"Forecast source={carbon_data['forecast_source']}"
            )

        # 6. Read queue length from the existing resource snapshot.
        # Reusing the same API response avoids a second cluster-wide
        # Pod listing and keeps resource accounting and queue length
        # internally consistent for this scheduling attempt.
        try:
            pending_pods = [
                item
                for item in existing_pods
                if getattr(
                    getattr(item, "status", None),
                    "phase",
                    None,
                ) == "Pending"
            ]
            queue_len = len(pending_pods)
        except Exception as exc:
            print(
                f"QUEUE SNAPSHOT UNAVAILABLE: {exc}. "
                "Pod remains Pending."
            )
            return

        # 7. Estimate transfer feasibility for each admitted worker.
        destination_records = []
        latency_budget_seconds = (
            float(contract["latency_budget_ms"]) / 1000.0
        )

        if latency_budget_seconds <= 0:
            print("Invalid latency budget. Pod remains Pending.")
            return

        for candidate in healthy_candidates:
            destination_site = candidate["site"]

            if destination_site in GREEN_SITES:
                cluster = "green"
                carbon_value = (
                    carbon_data["c_green"]
                    if carbon_data is not None
                    else 1.0
                )
            elif destination_site in BROWN_SITES:
                cluster = "brown"
                carbon_value = (
                    carbon_data["c_brown"]
                    if carbon_data is not None
                    else 1.0
                )
            else:
                print(
                    f"{candidate['name']}: unknown site "
                    f"{destination_site}; excluded"
                )
                continue

            try:
                estimate = estimate_transfer(
                    contract["data_site"],
                    destination_site,
                    int(contract["data_size_bytes"]),
                )

                transfer_seconds = float(
                    estimate["estimated_transfer_seconds"]
                )

                if not np.isfinite(transfer_seconds) or transfer_seconds < 0:
                    raise ValueError("Invalid transfer-time estimate")

                # Local transfers need no remote bandwidth admission.
                if contract["data_site"] != destination_site:
                    effective_bandwidth = float(
                        estimate["effective_bandwidth_mbps"]
                    )
                    required_bandwidth = float(
                        contract["network_demand_mbps"]
                    )

                    if (
                        not np.isfinite(effective_bandwidth)
                        or effective_bandwidth <= 0
                        or required_bandwidth > effective_bandwidth
                    ):
                        print(
                            f"{candidate['name']}: network demand "
                            "exceeds effective link capacity; excluded"
                        )
                        continue

                if transfer_seconds > latency_budget_seconds:
                    print(
                        f"{candidate['name']}: transfer estimate "
                        f"{transfer_seconds:.4f}s exceeds latency "
                        f"budget {latency_budget_seconds:.4f}s"
                    )
                    continue

                network_cost = self._clip01(
                    transfer_seconds / latency_budget_seconds
                )

                destination_records.append({
                    "worker": candidate["name"],
                    "site": destination_site,
                    "cluster": cluster,
                    "carbon": float(carbon_value),
                    "transfer_seconds": transfer_seconds,
                    "network_cost": network_cost,
                    "provenance": estimate.get(
                        "provenance",
                        "UNKNOWN",
                    ),
                    "estimate_type": estimate.get(
                        "estimate_type",
                        "UNKNOWN",
                    ),
                })

            except (
                NetworkEstimateError,
                ValueError,
                TypeError,
                KeyError,
            ) as exc:
                print(
                    f"{candidate['name']}: network estimate "
                    f"unavailable; excluded ({exc})"
                )
                continue
            except Exception as exc:
                print(
                    f"{candidate['name']}: network check failed; "
                    f"excluded ({exc})"
                )
                continue

        # 8. Construct the exact canonical 11-feature state and 4-action mask.
        placement_inputs_valid = (
            carbon_data is not None
            and telemetry_fresh
            and bool(healthy_candidates)
            and elapsed is not None
        )

        try:
            state, action_mask = self.build_live_state(
                carbon_data=carbon_data,
                queue_len=queue_len,
                health_candidates=healthy_candidates,
                destination_records=destination_records,
                health_score=mean_health,
                deadline_slack=deadline_slack,
                placement_inputs_valid=placement_inputs_valid,
                defer_valid=defer_valid,
            )
        except ValueError as exc:
            print(
                f"POLICY STATE INVALID: {exc}. "
                "Pod remains Pending."
            )
            return

        print(f"Live state (11): {state.tolist()}")
        print(f"Legal action mask (4): {action_mask.tolist()}")

        # 9. Deterministic inference only. No epsilon exploration or training.
        try:
            action = self.policy_agent.choose_action(
                state,
                action_mask,
                training=False,
            )
        except Exception as exc:
            print(
                f"POLICY INFERENCE FAILED: {exc}. "
                "Pod remains Pending."
            )
            return

        action_names = {
            0: "PLACE_GREEN",
            1: "PLACE_BROWN",
            2: "DEFER",
            3: "NETWORK_FIRST",
        }

        if action not in action_names or not action_mask[action]:
            print(
                f"POLICY RETURNED ILLEGAL ACTION {action}. "
                "Pod remains Pending."
            )
            return

        print(
            f"Decision (CQL-initialised DQN inference): "
            f"{action_names[action]}"
        )

        # 10. DEFER leaves the pod Pending for the existing retry loop.
        if action == 2:
            print(
                "POD DEFERRED. Retry remains bounded by the "
                "workload max-wait and deadline contract."
            )
            return

        # 11. Select a feasible destination site according to the action.
        if action == 0:
            eligible_records = [
                item for item in destination_records
                if item["cluster"] == "green"
            ]
        elif action == 1:
            eligible_records = [
                item for item in destination_records
                if item["cluster"] == "brown"
            ]
        else:
            eligible_records = list(destination_records)

        if not eligible_records:
            print(
                "Selected action has no feasible destination. "
                "Pod remains Pending."
            )
            return

        if action == 3:
            eligible_records.sort(
                key=lambda item: (
                    item["transfer_seconds"],
                    item["carbon"],
                    item["site"],
                    item["worker"],
                )
            )
        else:
            eligible_records.sort(
                key=lambda item: (
                    item["carbon"],
                    item["transfer_seconds"],
                    item["site"],
                    item["worker"],
                )
            )

        selected_site = eligible_records[0]["site"]
        eligible_worker_names = {
            item["worker"]
            for item in eligible_records
            if item["site"] == selected_site
        }

        target_nodes = [
            candidate
            for candidate in healthy_candidates
            if (
                candidate["site"] == selected_site
                and candidate["name"] in eligible_worker_names
            )
        ]

        if not target_nodes:
            print(
                f"No eligible workers remain at site {selected_site}. "
                "Pod remains Pending."
            )
            return

        selected_estimate = eligible_records[0]

        print(
            f"Selected site={selected_site} | "
            f"cluster={selected_estimate['cluster']} | "
            f"transfer={selected_estimate['transfer_seconds']:.4f}s | "
            f"network provenance={selected_estimate['provenance']}"
        )

        # 12. Preserve deterministic profile-first, least-loaded selection.
        profile_loads = {}

        for node in target_nodes:
            profile_loads.setdefault(
                node["profile_id"],
                [],
            ).append(node["load"])

        selected_profile = min(
            profile_loads,
            key=lambda profile: (
                sum(profile_loads[profile])
                / len(profile_loads[profile]),
                profile,
            ),
        )

        target_nodes = [
            node
            for node in target_nodes
            if node["profile_id"] == selected_profile
        ]

        target_nodes.sort(
            key=lambda node: (
                node["load"],
                node["name"],
            )
        )

        print(f"Selected worker profile: {selected_profile}")

        # 13. Final fresh safety check immediately before binding.
        selected = None

        for candidate in target_nodes:
            if self.validate_placement(candidate["name"]):
                selected = candidate
                break

        if selected is None:
            print(
                "ALL DESTINATION WORKERS FAILED FINAL SAFETY CHECK. "
                "Aborting placement."
            )
            return

        selected_node = selected["name"]

        print(
            f"Selected worker: {selected_node} "
            f"(site={selected_site}, load={selected['load']:.3f})"
        )

        # 14. Bind through the existing Kubernetes binding implementation.
        success = self.bind_pod_to_node(
            pod_name,
            namespace,
            selected_node,
        )

        if success:
            print(
                f"SUCCESSFUL PLACEMENT: "
                f"{namespace}/{pod_name} -> {selected_node}"
            )
        else:
            print(
                f"PLACEMENT EXECUTION FAILED for {namespace}/{pod_name}"
            )
    def _ensure_pending_worker_state(self):
        """Initialise queue state, including objects created through __new__."""

        if not hasattr(self, "pending_pod_queue"):
            self.pending_pod_queue = queue.Queue(maxsize=1000)

        if not hasattr(self, "pending_queue_lock"):
            self.pending_queue_lock = threading.Lock()

        if not hasattr(self, "quarantine_lock"):
            self.quarantine_lock = threading.Lock()

        if not hasattr(self, "pending_pods_in_flight"):
            self.pending_pods_in_flight = set()

        if not hasattr(self, "pending_worker_started"):
            self.pending_worker_started = False

        if not hasattr(self, "last_pod_attempt"):
            self.last_pod_attempt = {}
    # Pending-pod retry helper
    # -----------------------------------------------------

    def pending_pod_worker(self):
        """Process queued Pending Pods serially outside the watch loop."""

        self._ensure_pending_worker_state()

        while True:
            key, pod = self.pending_pod_queue.get()

            try:
                if pod.status.phase == "Pending":
                    self.process_pending_pod({
                        "type": "RECONCILE",
                        "object": pod,
                    })

            except Exception as exc:
                print(
                    f"BACKGROUND POD PROCESSING ERROR "
                    f"for {key[0]}/{key[1]}: {exc}"
                )

            finally:
                with self.pending_queue_lock:
                    self.pending_pods_in_flight.discard(key)

                self.pending_pod_queue.task_done()

    def process_pending_if_due(self, pod):
        """Queue a Pending Pod once per retry interval."""

        self._ensure_pending_worker_state()

        if pod.status.phase != "Pending":
            return

        key = (
            pod.metadata.namespace,
            pod.metadata.name,
            getattr(pod.metadata, "uid", None),
        )

        now = time.monotonic()

        with self.pending_queue_lock:

            # Do not enqueue a Pod already queued or being processed.
            if key in self.pending_pods_in_flight:
                return

            last_attempt = self.last_pod_attempt.get(key, 0)

            if now - last_attempt < PENDING_RETRY_SECONDS:
                return

            try:
                self.pending_pod_queue.put_nowait((key, pod))
            except queue.Full:
                print(
                    "PENDING POD QUEUE FULL. "
                    f"Will retry {key[0]}/{key[1]} during reconciliation."
                )
                return

            # Record only after successful queue insertion.
            self.pending_pods_in_flight.add(key)
            self.last_pod_attempt[key] = now


    # -----------------------------------------------------
    # Main watch and reconciliation loop
    # -----------------------------------------------------

    def scheduler_maintenance_worker(self):
        """Run health refresh and Pending-Pod reconciliation off the watch loop."""

        self._ensure_pending_worker_state()

        next_health_refresh = 0.0
        next_pending_scan = 0.0

        print("MAINTENANCE: worker loop active.", flush=True)

        while True:
            now = time.monotonic()

            if now >= next_health_refresh:
                started = time.monotonic()
                print("MAINTENANCE: starting node-health refresh.", flush=True)

                try:
                    self.refresh_node_health()
                    elapsed = time.monotonic() - started
                    print(
                        f"MAINTENANCE: node-health refresh completed "
                        f"in {elapsed:.2f}s.",
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"BACKGROUND HEALTH REFRESH ERROR: {exc}",
                        flush=True,
                    )

                next_health_refresh = (
                    time.monotonic() + NODE_HEALTH_REFRESH_SECONDS
                )

            now = time.monotonic()

            if now >= next_pending_scan:
                started = time.monotonic()
                print("MAINTENANCE: starting Pending-Pod reconciliation.", flush=True)

                try:
                    pods = self.v1.list_pod_for_all_namespaces(
                        watch=False,
                        _request_timeout=KUBERNETES_API_TIMEOUT,
                    ).items

                    pending_count = 0
                    active_keys = set()

                    for pod in pods:
                        if pod.status.phase != "Pending":
                            continue

                        pending_count += 1
                        key = (
                            pod.metadata.namespace,
                            pod.metadata.name,
                            getattr(pod.metadata, "uid", None),
                        )
                        active_keys.add(key)
                        self.process_pending_if_due(pod)

                    with self.pending_queue_lock:
                        self.last_pod_attempt = {
                            key: timestamp
                            for key, timestamp in self.last_pod_attempt.items()
                            if key in active_keys
                        }

                    elapsed = time.monotonic() - started
                    print(
                        f"MAINTENANCE: reconciliation completed in "
                        f"{elapsed:.2f}s; Pending Pods={pending_count}.",
                        flush=True,
                    )

                except Exception as exc:
                    print(
                        f"BACKGROUND POD RECONCILIATION ERROR: {exc}",
                        flush=True,
                    )

                next_pending_scan = (
                    time.monotonic() + PENDING_RETRY_SECONDS
                )

            time.sleep(1)

    def run_forever(self):
        """Consume watch events while background workers handle maintenance."""

        print("\\nStarting scheduler watch loop...\\n")
        self._ensure_pending_worker_state()

        if not self.pending_worker_started:
            worker = threading.Thread(
                target=self.pending_pod_worker,
                name="pending-pod-worker",
                daemon=True,
            )
            worker.start()
            self.pending_worker_started = True
            print("Serial background Pending-Pod worker started.")

        if not getattr(self, "maintenance_worker_started", False):
            worker = threading.Thread(
                target=self.scheduler_maintenance_worker,
                name="scheduler-maintenance-worker",
                daemon=True,
            )
            worker.start()
            self.maintenance_worker_started = True
            print("Background health and reconciliation worker started.")

        while True:
            try:
                stream = self.watch.stream(
                    self.v1.list_pod_for_all_namespaces,
                    timeout_seconds=30,
                    _request_timeout=KUBERNETES_WATCH_TIMEOUT,
                )

                for event in stream:
                    pod = event["object"]

                    if (
                        event["type"] in ("ADDED", "MODIFIED")
                        and pod.status.phase == "Pending"
                    ):
                        self.process_pending_if_due(pod)

            except KeyboardInterrupt:
                print("\\nScheduler stopped by user.")
                break

            except Exception as exc:
                print(
                    f"Watch stream error: {exc}. "
                    "Reconnecting in 5s..."
                )
                time.sleep(5)


if __name__ == "__main__":
    scheduler = CarbonScheduler()
    scheduler.run_forever()
