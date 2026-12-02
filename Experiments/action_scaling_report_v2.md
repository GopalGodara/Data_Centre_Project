# Policy Inference and Candidate Filtering

**Experiment A · Carbon-Aware Data Centre Scheduler**  
**Classification:** Offline synthetic microbenchmark

## Abstract

This experiment measures inference time for the saved 11-state/4-action policy and the cost of an offline candidate-filtering pipeline. The policy was evaluated over 2,000 CPU calls. Candidate pools of 10, 100, 500 and 1,000 synthetic workers were processed using the scheduler's worker-eligibility, resource-accounting and worker-profiling components. The results are component-level measurements, not end-to-end or live-cluster performance.

## 1. Policy inference

- State dimension: 11
- Action dimension: 4
- Calls: 2000
- p50: 0.04617 ms
- p95: 0.05546 ms
- p99: 0.07333 ms
- Checkpoint training steps: 0

The checkpoint reports zero training steps. The measurements therefore describe inference using the saved checkpoint, not online training.

## 2. Candidate filtering

| Input pool | p50 (ms) | p95 (ms) | Schedulable | Passed health/resource gates | Profiled |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.566 | 0.816 | 9 | 5 | 5 |
| 100 | 2.481 | 2.655 | 92 | 55 | 55 |
| 500 | 10.232 | 10.803 | 460 | 269 | 269 |
| 1000 | 20.223 | 22.088 | 920 | 531 | 531 |

The measured sequence used the actual scheduler worker-eligibility predicate, `resource_capacity_snapshot()`, scheduler-equivalent health/utilisation/resource-fit conditions, and `assign_worker_profiles()`. Health and telemetry inputs were synthetic.

## 3. Discussion

Filtering p50 increased from 0.566 ms at 10 candidates to 20.223 ms at 1000 candidates. The policy output dimension remained four as the candidate pool increased.

The filtering p95 values are based on seven repetitions and should be treated as descriptive rather than robust tail-latency estimates.

## 4. Scope and limitations

This was an offline microbenchmark using synthetic node records, resource reservations, health scores and telemetry windows. It did not measure Kubernetes API calls, Redis lookups, Prometheus collection, real TCN inference, PostgreSQL network estimation, final placement validation, Kubernetes binding or end-to-end scheduling latency. The 1,000-candidate case was not a live 1,000-node cluster.

## 5. Reproducibility

- Python: 3.9.6
- PyTorch: 2.8.0
- NumPy: 2.0.2
- scikit-learn: 1.6.1
- PyTorch threads: 4
- Random seed: 20261201

Benchmark script: `benchmark_action_scaling_v2.py`. Raw results are stored in `action_scaling_results_v2.json` and `action_scaling_results_v2.csv`.
