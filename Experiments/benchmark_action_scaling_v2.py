"""Experiment A v2: fixed-action policy and scheduler candidate filtering.

Offline synthetic microbenchmark. Uses actual scheduler eligibility,
resource-admission and worker-profiling implementations.

Does NOT call Kubernetes, Redis, Prometheus or PostgreSQL.
Health scores and telemetry windows are synthetic; TCN inference is
not measured.
"""

import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_models.DQN.dqn_agent import DQNAgent
from Serving.scheduler_main import (
    CarbonScheduler,
    HEALTH_THRESHOLD,
    SAFETY_UTIL_LIMIT,
)
from INFRA.Monitoring.resource_admission import resource_capacity_snapshot
from INFRA.Monitoring.worker_profiles import assign_worker_profiles


CHECKPOINT = (
    ROOT / "Artifacts" / "dqn_online_11x4" / "cql_v2_initial_policy.pt"
)

OUTPUT_JSON = ROOT / "Experiments" / "action_scaling_results_v2.json"
OUTPUT_CSV = ROOT / "Experiments" / "action_scaling_results_v2.csv"
OUTPUT_PLOT = ROOT / "Experiments" / "action_scaling_results_v2.png"

SIZES = [10, 100, 500, 1000]
SEED = 20261201
FILTER_REPEATS = 7
FILTER_WARMUP = 1
POLICY_WARMUP = 100
POLICY_ITERATIONS = 2000

STATE = np.asarray(
    [
        0.30, 0.55, 0.29, 0.54,
        0.20, 0.35, 0.10, 0.65,
        0.60, 0.75, 0.80,
    ],
    dtype=np.float32,
)
ACTION_MASK = np.asarray([1, 1, 1, 1], dtype=np.int64)


def percentile(values, p):
    return float(np.percentile(np.asarray(values, dtype=float), p))


def make_node(name, rng, index):
    """Build a Kubernetes-like node object for the real eligibility test."""
    cpu = int(rng.integers(2, 17))
    memory_gib = int(rng.integers(4, 65))

    labels = {}

    # A deterministic mixture of eligible and ineligible node records.
    if index % 20 == 0:
        conditions = [
            SimpleNamespace(type="Ready", status="False")
        ]
    else:
        conditions = [
            SimpleNamespace(type="Ready", status="True")
        ]

    if index % 25 == 0:
        unschedulable = True
    else:
        unschedulable = False

    if index % 50 == 0:
        labels["node-role.kubernetes.io/control-plane"] = ""

    allocatable = {
        "cpu": str(cpu),
        "memory": f"{memory_gib}Gi",
    }

    node = SimpleNamespace(
        metadata=SimpleNamespace(
            name=name,
            labels=labels,
        ),
        status=SimpleNamespace(
            conditions=conditions,
            allocatable=allocatable,
        ),
        spec=SimpleNamespace(
            unschedulable=unschedulable,
        ),
    )

    return node


def make_existing_pod(node_name, index, rng):
    """Create a synthetic Running Pod reservation on one worker."""
    cpu_request = float(rng.uniform(0.25, 1.5))
    memory_request_gib = float(rng.uniform(0.25, 2.0))

    container = SimpleNamespace(
        resources=SimpleNamespace(
            requests={
                "cpu": f"{cpu_request:.3f}",
                "memory": f"{memory_request_gib:.3f}Gi",
            }
        )
    )

    return SimpleNamespace(
        metadata=SimpleNamespace(
            name=f"existing-{index}",
            namespace="benchmark",
            uid=f"existing-uid-{index}",
        ),
        status=SimpleNamespace(phase="Running"),
        spec=SimpleNamespace(
            node_name=node_name,
            containers=[container],
            init_containers=[],
            overhead={},
        ),
    )


def make_incoming_pod():
    """Fixed incoming workload used for CPU/memory fit evaluation."""
    container = SimpleNamespace(
        resources=SimpleNamespace(
            requests={
                "cpu": "1",
                "memory": "1Gi",
            }
        )
    )

    return SimpleNamespace(
        metadata=SimpleNamespace(
            name="benchmark-incoming",
            namespace="benchmark",
            uid="benchmark-incoming-uid",
        ),
        spec=SimpleNamespace(
            containers=[container],
            init_containers=[],
            overhead={},
        ),
    )


def make_dataset(count):
    """Generate deterministic node, telemetry and reservation records."""
    rng = np.random.default_rng(SEED + count)

    nodes = []
    telemetry_by_name = {}
    existing_pods = []

    for index in range(count):
        name = f"synthetic-worker-{index:04d}"
        node = make_node(name, rng, index)
        nodes.append(node)

        cpu_window = rng.uniform(0.05, 0.75, size=12)
        ram_window = rng.uniform(0.05, 0.75, size=12)

        # Some workers fail health or utilisation admission.
        health = float(rng.uniform(0.30, 0.95))

        if index % 17 == 0:
            health = 0.30

        if index % 19 == 0:
            cpu_window[-1] = 0.95

        if index % 23 == 0:
            ram_window[-1] = 0.95

        telemetry_by_name[name] = {
            "cpu": cpu_window.tolist(),
            "ram": ram_window.tolist(),
            "health": health,
        }

        existing_pods.append(
            make_existing_pod(name, index, rng)
        )

    return nodes, telemetry_by_name, existing_pods


def filter_candidates(nodes, telemetry_by_name, existing_pods, incoming_pod):
    """Run offline candidate filtering using real implementation helpers.

    Measured stages:
      1. CarbonScheduler._is_schedulable_worker()
      2. resource_capacity_snapshot()
      3. Scheduler-equivalent health/utilisation/resource-fit predicates
      4. assign_worker_profiles()

    Synthetic health values replace live TCN inference. The remaining
    external service calls in the production scheduler are not included.
    """
    eligible_nodes = [
        node
        for node in nodes
        if CarbonScheduler._is_schedulable_worker(node)
    ]

    candidates = [
        {
            "name": node.metadata.name,
            "allocatable": dict(node.status.allocatable),
            "window": telemetry_by_name[node.metadata.name],
        }
        for node in eligible_nodes
    ]

    snapshots = resource_capacity_snapshot(
        incoming_pod,
        candidates,
        existing_pods,
    )

    admitted = []

    for candidate in snapshots:
        telemetry = candidate["window"]
        health = float(telemetry["health"])
        cpu_util = float(telemetry["cpu"][-1])
        ram_util = float(telemetry["ram"][-1])

        if not np.isfinite(health):
            continue

        if not np.isfinite(cpu_util) or not np.isfinite(ram_util):
            continue

        if not 0.0 <= cpu_util <= 1.0:
            continue

        if not 0.0 <= ram_util <= 1.0:
            continue

        if health < HEALTH_THRESHOLD:
            continue

        if max(cpu_util, ram_util) >= SAFETY_UTIL_LIMIT:
            continue

        if not candidate.get("resource_fit", False):
            continue

        admitted.append(
            {
                **candidate,
                "health": health,
                "load": max(cpu_util, ram_util),
            }
        )

    profiled = assign_worker_profiles(admitted)

    return {
        "input_candidates": len(nodes),
        "schedulable_workers": len(eligible_nodes),
        "resource_snapshots": len(snapshots),
        "health_resource_admitted": len(admitted),
        "profiled_candidates": len(profiled),
    }


def benchmark_filtering(count, dataset, incoming_pod):
    nodes, telemetry, existing_pods = dataset

    # Warm-up is excluded from the measured repetitions.
    filter_candidates(nodes, telemetry, existing_pods, incoming_pod)

    timings_ms = []
    final_counts = None

    for _ in range(FILTER_REPEATS):
        start = time.perf_counter_ns()

        counts = filter_candidates(
            nodes,
            telemetry,
            existing_pods,
            incoming_pod,
        )

        elapsed = time.perf_counter_ns() - start
        timings_ms.append(elapsed / 1_000_000)
        final_counts = counts

    return {
        "candidate_count": count,
        "repeats": FILTER_REPEATS,
        "p50_ms": percentile(timings_ms, 50),
        "p95_ms": percentile(timings_ms, 95),
        "p99_ms": percentile(timings_ms, 99),
        "mean_ms": statistics.mean(timings_ms),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
        "counts": final_counts,
        "raw_ms": timings_ms,
    }


def benchmark_policy(agent):
    """Measure the actual loaded checkpoint through the actual agent API."""
    if agent.state_size != 11 or agent.action_size != 4:
        raise RuntimeError("Policy is not the canonical 11-state/4-action model")

    for _ in range(POLICY_WARMUP):
        agent.choose_action(
            STATE,
            ACTION_MASK,
            training=False,
        )

    timings_ms = []
    observed_actions = set()

    for _ in range(POLICY_ITERATIONS):
        start = time.perf_counter_ns()

        action = agent.choose_action(
            STATE,
            ACTION_MASK,
            training=False,
        )

        elapsed = time.perf_counter_ns() - start

        if action not in range(4):
            raise RuntimeError(f"Invalid policy action: {action}")

        if ACTION_MASK[action] != 1:
            raise RuntimeError(f"Policy selected masked action: {action}")

        observed_actions.add(int(action))
        timings_ms.append(elapsed / 1_000_000)

    return {
        "iterations": POLICY_ITERATIONS,
        "state_dimension": agent.state_size,
        "action_dimension": agent.action_size,
        "p50_ms": percentile(timings_ms, 50),
        "p95_ms": percentile(timings_ms, 95),
        "p99_ms": percentile(timings_ms, 99),
        "mean_ms": statistics.mean(timings_ms),
        "observed_actions": sorted(observed_actions),
        "raw_ms": timings_ms,
    }


def save_plot(results, policy_result):
    sizes = [item["candidate_count"] for item in results]
    filter_p50 = [item["p50_ms"] for item in results]
    filter_p95 = [item["p95_ms"] for item in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(sizes, filter_p50, marker="o", label="Filtering p50")
    axes[0].plot(sizes, filter_p95, marker="s", label="Filtering p95")
    axes[0].set_title("Candidate filtering")
    axes[0].set_xlabel("Synthetic input candidate count")
    axes[0].set_ylabel("Elapsed time (ms)")
    axes[0].set_xticks(sizes)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    policy_values = [
        policy_result["p50_ms"],
        policy_result["p95_ms"],
        policy_result["p99_ms"],
    ]

    axes[1].bar(
        ["p50", "p95", "p99"],
        policy_values,
    )
    axes[1].set_title("Policy inference")
    axes[1].set_ylabel("Elapsed time (ms)")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Experiment A v2 — Offline Action-Space and Candidate-Filtering Benchmark"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    torch.set_num_threads(4)

    agent = DQNAgent(device="cpu")
    checkpoint = agent.load(CHECKPOINT, load_optimizer=False)
    agent.policy_net.eval()

    policy_result = benchmark_policy(agent)

    print("===== EXPERIMENT A v2 CONFIGURATION =====")
    print(f"Checkpoint: {CHECKPOINT.relative_to(ROOT)}")
    print(f"Checkpoint format: {checkpoint.get('format')}")
    print(f"State dimension: {agent.state_size}")
    print(f"Action dimension: {agent.action_size}")
    print(f"Training steps: {agent.training_steps}")
    print(f"Device: {agent.device}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")

    print("\n===== POLICY INFERENCE =====")
    for key in ("iterations", "p50_ms", "p95_ms", "p99_ms", "mean_ms"):
        print(f"{key}: {policy_result[key]}")

    incoming_pod = make_incoming_pod()
    filter_results = []

    print("\n===== CANDIDATE FILTERING =====")

    for count in SIZES:
        dataset = make_dataset(count)

        # Separate one-time warm-up from measured repetitions.
        result = benchmark_filtering(count, dataset, incoming_pod)
        filter_results.append(result)

        print(
            f"N={count:4d} | "
            f"p50={result['p50_ms']:.3f} ms | "
            f"p95={result['p95_ms']:.3f} ms | "
            f"p99={result['p99_ms']:.3f} ms | "
            f"profiled={result['counts']['profiled_candidates']}"
        )

    report = {
        "experiment": "A_v2_fixed_action_policy_and_scheduler_candidate_filtering",
        "classification": "offline_synthetic_microbenchmark",
        "implementation_components_called": [
            "CarbonScheduler._is_schedulable_worker",
            "INFRA.Monitoring.resource_admission.resource_capacity_snapshot",
            "INFRA.Monitoring.worker_profiles.assign_worker_profiles",
            "ml_models.DQN.dqn_agent.DQNAgent.choose_action",
        ],
        "synthetic_inputs": [
            "Kubernetes-like node records",
            "existing Pod CPU/memory reservations",
            "12-sample CPU/RAM telemetry windows",
            "health scores",
        ],
        "not_measured": [
            "Kubernetes API or node-list latency",
            "Redis cluster/site identity lookup latency",
            "Prometheus telemetry collection latency",
            "real TCN inference latency",
            "PostgreSQL/network transfer estimation",
            "final live placement validation and Kubernetes binding",
            "full end-to-end scheduling latency",
            "live 1000-node cluster performance",
        ],
        "configuration": {
            "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "checkpoint_format": checkpoint.get("format"),
            "state_size": agent.state_size,
            "action_size": agent.action_size,
            "training_steps": agent.training_steps,
            "device": str(agent.device),
            "torch_threads": torch.get_num_threads(),
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "candidate_counts": SIZES,
            "filter_repeats": FILTER_REPEATS,
            "filter_warmup": FILTER_WARMUP,
            "policy_iterations": POLICY_ITERATIONS,
            "seed": SEED,
            "health_threshold": HEALTH_THRESHOLD,
            "safety_util_limit": SAFETY_UTIL_LIMIT,
            "incoming_cpu_request": "1",
            "incoming_memory_request": "1Gi",
        },
        "policy_inference": policy_result,
        "candidate_filtering": filter_results,
    }

    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "candidate_count",
                "filter_p50_ms",
                "filter_p95_ms",
                "filter_p99_ms",
                "filter_mean_ms",
                "schedulable_workers",
                "resource_snapshots",
                "health_resource_admitted",
                "profiled_candidates",
                "policy_p50_ms",
                "policy_p95_ms",
                "policy_p99_ms",
                "policy_action_dimension",
            ]
        )

        for result in filter_results:
            counts = result["counts"]
            writer.writerow(
                [
                    result["candidate_count"],
                    result["p50_ms"],
                    result["p95_ms"],
                    result["p99_ms"],
                    result["mean_ms"],
                    counts["schedulable_workers"],
                    counts["resource_snapshots"],
                    counts["health_resource_admitted"],
                    counts["profiled_candidates"],
                    policy_result["p50_ms"],
                    policy_result["p95_ms"],
                    policy_result["p99_ms"],
                    policy_result["action_dimension"],
                ]
            )

    save_plot(filter_results, policy_result)

    print("\n===== OUTPUTS =====")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)
    print(OUTPUT_PLOT)


if __name__ == "__main__":
    main()
