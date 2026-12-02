# Implementation Closure Record

## Overall outcome

The project has implemented and tested a research prototype for
carbon-aware, infrastructure-aware Kubernetes workload scheduling.

The active implementation is `Serving/scheduler_main.py`. The completed
engineering work is organised around three research gaps:

1. Action-space scalability and hierarchical placement.
2. Control-plane blocking and background processing.
3. Sim-to-real safety and constrained serving-time policy inference.

Experiments A, B, and C are closed at the implementation and
component-evidence level. Their limitations remain part of the research
record.

## Experiment A — Action-space scalability

**Status: Implementation closed; component benchmark completed.**

- The policy operates over a fixed four-action abstract placement
  interface rather than selecting directly from every physical worker.
- Deterministic filtering and worker-profile assignment reduce the
  candidate set before physical placement.
- The synthetic component benchmark evaluated 10, 100, 500, and
  1,000 candidates.
- Candidate-filtering median latency ranged from 0.566 ms at 10
  candidates to 20.223 ms at 1,000 candidates.
- Policy inference median latency was approximately 0.0462 ms.

**Evidence:**
- `Experiments/benchmark_action_scaling_v2.py`
- `Experiments/action_scaling_report_v2.md`
- `Experiments/action_scaling_results_v2.json`
- `Experiments/action_scaling_results_v2.csv`

**Limitations:** This is a local synthetic component benchmark, not a
full live-cluster scheduling benchmark. It does not establish
production-scale throughput or prove a physical-cluster crash was
reproduced and eliminated.

## Experiment B — Control-plane latency and background processing

**Status: Implementation closed; component benchmark and local runtime
checks completed.**

- Pending-Pod processing runs in a separate serial worker.
- Node-health refresh and Pending-Pod reconciliation run in a
  background maintenance worker, separate from watch-event
  consumption.
- Kubernetes API calls have explicit timeout boundaries.
- Shared quarantine state is protected against concurrent access.
- Component benchmarks measured Kubernetes API, Prometheus telemetry,
  and synthetic Pod snapshot operations.
- The network estimator rejected stale input rather than accepting an
  outdated network snapshot.

**Evidence:**
- `Experiments/control_plane_report.md`
- `Experiments/control_plane_benchmark_output.txt`
- `Experiments/evidence/scheduler_maintenance_test_output.txt`

**Limitations:** The benchmark does not establish end-to-end scheduling
latency improvement or successful live Pod binding under load. The
watch stream remains a synchronous process, and API calls within the
background workers remain synchronous operations with timeout bounds.

## Experiment C — Sim-to-real safety

**Status: Implementation closed; regression coverage completed.**

- Serving uses the 11-state, four-action policy interface.
- The offline CQL-initialised policy is used for serving inference;
  this does not imply online DQN training.
- Serving inference uses `training=False`, disabling epsilon
  exploration.
- Legal-action masks constrain policy choices.
- Invalid state, missing or stale inputs, unavailable telemetry,
  failed health inference, resource-admission failures, network
  constraints, and deadline conditions are handled conservatively.
- A final pre-binding check revalidates fresh telemetry, TCN health,
  and CPU/RAM utilisation.
- Three dedicated tests cover deterministic serving inference,
  legal-action selection, and rejection of an empty action mask.

**Evidence:**
- `Serving/scheduler_main.py`
- `ml_models/DQN/dqn_agent.py`
- `tests/test_dqn_serving_safety.py`
- `Experiments/evidence/final_verification_output.txt`

**Limitations:** TCN labels remain synthetic and require calibration
against real operational condition labels. There is no full production
multisite validation or calibrated real-world SLA-violation study.
These controls mitigate risk; they do not prove zero SLA violations.

## Cross-project evidence

- Measured carbon forecasting uses the 2025 Electricity Maps dataset
  and is reported separately from simulated network and workload data.
- The CQL experiment is an offline policy experiment; it is not
  evidence of online DQN training or production deployment.
- Network topology and network-cost inputs used in simulation are
  simulated, not measured physical WAN performance.
- The infrastructure demonstration uses local Minikube workers, not
  a production multisite cluster.
- Component benchmarks and automated tests must not be presented as
  full end-to-end production performance.

## Final automated verification

The final active test scope is:

- `INFRA/Monitoring/tests`
- `INFRA/Network/tests`
- `INFRA/Simulation/tests`
- `integration/tests`
- `tests`

Final result: **107 passed, 1 environment warning**.

Python compilation and `git diff --check` also completed successfully.

Full output:
`Experiments/evidence/final_verification_output.txt`

## Final conclusion

The implementation work for Experiments A, B, and C is closed at the
research-prototype level. The project has a tested hierarchical
placement path, separated background processing with bounded API
waits, and safety-constrained deterministic policy inference.

The evidence supports a working research prototype and component-level
evaluation. It does not support claims of production readiness,
production multisite validation, guaranteed SLA compliance, or
measured physical WAN optimisation.
