"""Benchmark fixed-action policy inference and worker-profile scaling.

This is an offline synthetic benchmark. It does not contact Kubernetes,
Redis, Prometheus, or any external service.
"""

import csv
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import sklearn
import torch

from ml_models.DQN.dqn_agent import DQNAgent
from INFRA.Monitoring.worker_profiles import assign_worker_profiles


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = (
    ROOT / "Artifacts" / "dqn_online_11x4" / "cql_v2_initial_policy.pt"
)
OUTPUT_CSV = ROOT / "Experiments" / "action_scaling_results.csv"
OUTPUT_JSON = ROOT / "Experiments" / "action_scaling_results.json"

SIZES = [10, 100, 500, 1000]
PROFILE_REPEATS = 5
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
    return float(np.percentile(np.asarray(values), p))


def make_candidates(count):
    """Create deterministic synthetic worker records."""
    rng = np.random.default_rng(20261201)
    candidates = []

    for index in range(count):
        cpu = rng.uniform(0.05, 0.75, size=12)
        ram = rng.uniform(0.05, 0.75, size=12)

        candidates.append(
            {
                "name": f"synthetic-worker-{index:04d}",
                "allocatable": {
                    "cpu": f"{rng.integers(2, 17)}",
                    "memory": f"{rng.integers(4, 65)}Gi",
                },
                "window": {
                    "cpu": cpu.tolist(),
                    "ram": ram.tolist(),
                },
            }
        )

    return candidates


def benchmark_policy(agent):
    """Measure deterministic inference using the real loaded checkpoint."""
    for _ in range(POLICY_WARMUP):
        agent.choose_action(STATE, ACTION_MASK, training=False)

    timings_ms = []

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

        timings_ms.append(elapsed / 1_000_000)

    return {
        "iterations": POLICY_ITERATIONS,
        "p50_ms": percentile(timings_ms, 50),
        "p95_ms": percentile(timings_ms, 95),
        "p99_ms": percentile(timings_ms, 99),
        "mean_ms": statistics.mean(timings_ms),
        "raw_ms": timings_ms,
    }


def benchmark_profiles(count):
    """Measure the actual worker-profile function on synthetic records."""
    candidates = make_candidates(count)

    # Warm-up separately; do not include it in measured repetitions.
    assign_worker_profiles(candidates)

    timings_ms = []
    output_count = None

    for _ in range(PROFILE_REPEATS):
        start = time.perf_counter_ns()
        profiled = assign_worker_profiles(candidates)
        elapsed = time.perf_counter_ns() - start

        if len(profiled) != count:
            raise RuntimeError("Worker profiling changed candidate count")

        if any("profile_id" not in item for item in profiled):
            raise RuntimeError("A candidate has no assigned profile")

        output_count = len(profiled)
        timings_ms.append(elapsed / 1_000_000)

    return {
        "candidate_count": count,
        "repeats": PROFILE_REPEATS,
        "median_ms": percentile(timings_ms, 50),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
        "profiled_candidates": output_count,
        "raw_ms": timings_ms,
    }


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    # The serving scheduler uses CPU inference on this Mac.
    agent = DQNAgent(device="cpu")
    checkpoint = agent.load(CHECKPOINT, load_optimizer=False)
    agent.policy_net.eval()

    print("===== BENCHMARK CONFIGURATION =====")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Checkpoint format: {checkpoint['format']}")
    print(f"State size: {agent.state_size}")
    print(f"Action size: {agent.action_size}")
    print(f"Training steps: {agent.training_steps}")
    print(f"Inference device: {agent.device}")
    print(f"PyTorch threads: {torch.get_num_threads()}")
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")

    print("\n===== POLICY INFERENCE =====")
    policy_result = benchmark_policy(agent)

    print(f"Iterations: {policy_result['iterations']}")
    print(f"p50: {policy_result['p50_ms']:.6f} ms")
    print(f"p95: {policy_result['p95_ms']:.6f} ms")
    print(f"p99: {policy_result['p99_ms']:.6f} ms")
    print(f"Mean: {policy_result['mean_ms']:.6f} ms")

    print("\n===== WORKER PROFILE SCALING =====")
    profile_results = []

    for count in SIZES:
        result = benchmark_profiles(count)
        profile_results.append(result)

        print(
            f"N={count:4d} | "
            f"median={result['median_ms']:.3f} ms | "
            f"min={result['min_ms']:.3f} ms | "
            f"max={result['max_ms']:.3f} ms"
        )

    report = {
        "experiment": "fixed_action_policy_and_worker_profile_scaling",
        "classification": "synthetic_offline_microbenchmark",
        "does_not_measure": [
            "Kubernetes API latency",
            "Redis latency",
            "Prometheus telemetry fetch latency",
            "TCN inference per real worker",
            "full end-to-end pod scheduling latency",
            "live 1000-node cluster performance",
        ],
        "configuration": {
            "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "state_size": agent.state_size,
            "action_size": agent.action_size,
            "training_steps": agent.training_steps,
            "device": str(agent.device),
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "policy_inference": policy_result,
        "worker_profile_scaling": profile_results,
    }

    OUTPUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "candidate_count",
                "policy_p50_ms",
                "policy_p95_ms",
                "policy_p99_ms",
                "profile_median_ms",
                "profile_min_ms",
                "profile_max_ms",
                "profile_repeats",
            ]
        )

        for result in profile_results:
            writer.writerow(
                [
                    result["candidate_count"],
                    policy_result["p50_ms"],
                    policy_result["p95_ms"],
                    policy_result["p99_ms"],
                    result["median_ms"],
                    result["min_ms"],
                    result["max_ms"],
                    result["repeats"],
                ]
            )

    print("\n===== SAVED RESULTS =====")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
