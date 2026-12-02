# APPENDIX D: PROOF OF PROJECT OUTCOME

The project produced a working research prototype for carbon-aware,
infrastructure-aware Kubernetes workload scheduling. The implementation
integrates carbon-intensity inputs, health-aware worker selection,
resource-admission checks, policy-based placement decisions, and
Pending-Pod processing.

## D.1 Working prototype and implementation

- The active scheduler implementation is maintained in
  `Serving/scheduler_main.py`.
- The scheduler includes carbon-data retrieval, health-based worker
  filtering, resource-admission checks, worker-profile assignment,
  placement decision logic, and Kubernetes scheduling operations.
- Per-Pod processing has been moved to a bounded, serial background
  worker queue so that the watch loop can enqueue work without waiting
  for the complete per-Pod processing path.
- Kubernetes API request timeouts are configured to bound individual
  API waits.

## D.2 Automated verification

- The final active Python test scope completed with 107 passing tests.
- Python compilation of the active scheduler, DQN agent, and serving
  safety test module succeeded.
- `git diff --check` completed without errors.
- The test run emitted one environment warning concerning urllib3 and
  the Python LibreSSL build. No test failures were reported.

Supporting evidence:
- `Experiments/evidence/final_verification_output.txt`
- `Experiments/evidence/active_test_suite_100_passed.txt`
  (earlier historical test run)

## D.3 Carbon forecasting evidence

- A measured 2025 carbon-intensity dataset was prepared for five Indian
  grid zones.
- The dataset contains 43,054 records, with no duplicate
  timestamp-zone pairs.
- Green-group PatchTST test MAE: 10.2393 gCO2/kWh, compared with
  65.5313 for persistence.
- Brown-group PatchTST test MAE: 6.9137 gCO2/kWh, compared with
  36.2119 for persistence.

These results demonstrate the measured-data forecasting experiment;
they do not establish live forecasting accuracy for future operating
periods.

## D.4 Reinforcement-learning experiment

- An 11-state, 4-action placement-policy experiment was conducted.
- The v2 dataset contains 1,119 transitions from 1,000 workload
  episodes, with 11 state features and 4 actions.
- Episode split: 800 training, 100 validation, and 100 test episodes.
- Transition split: 899 training, 111 validation, and 109 test
  transitions.
- The selected checkpoint was obtained at epoch 131, with validation
  loss 0.7966 and test loss 0.8508.

The checkpoint and offline experiment are research artifacts. They
should not be interpreted as evidence of online DQN training or
production deployment.

## D.5 Action-space scalability experiment

- An offline synthetic component benchmark evaluated candidate sets
  of 10, 100, 500, and 1,000 workers.
- The policy retained a fixed 4-action space at every candidate size.
- Candidate-filtering median latency increased from 0.566 ms for
  10 candidates to 20.223 ms for 1,000 candidates.
- The policy inference benchmark measured a median of approximately
  0.0462 ms across 2,000 calls.

The experiment uses synthetic inputs and does not include the full
live Kubernetes, Redis, Prometheus, or network-estimation pipeline.

Supporting artifacts:
- `Experiments/action_scaling_report_v2.pdf`
- `Experiments/action_scaling_report_v2.md`
- `Experiments/action_scaling_results_v2.json`
- `Experiments/action_scaling_results_v2.csv`
- `Experiments/action_scaling_results_v2.png`

## D.6 Control-plane component benchmark

- Kubernetes node-list and Pod-list median latencies were 8.106 ms
  and 71.409 ms, respectively.
- Prometheus telemetry median latencies were 15.345 ms and 31.567 ms
  for the two eligible Minikube workers.
- Synthetic Pod snapshot and resource-accounting median latency
  increased from 0.052 ms at 10 records to 3.326 ms at 1,000.
- These component measurements used 10 repetitions; percentile values
  are descriptive, not production latency guarantees.
- The network-estimator freshness check rejected stale input rather
  than accepting an outdated network snapshot.

Supporting artifacts:
- `Experiments/control_plane_report.md`
- `Experiments/control_plane_benchmark_output.txt`

## D.7 Limitations and work not claimed as achieved

- The infrastructure demonstration used a local Minikube environment
  with two eligible worker nodes, not a production multi-site cluster.
- Network topology and related network-cost inputs are simulated.
- The control-plane benchmark did not measure complete end-to-end
  scheduling or successful Pod binding.
- Node-health refresh and reconciliation API reads remain synchronous.
- The TCN health model still requires calibration against real
  operational condition labels.
- The network-estimator benchmark did not produce a successful
  fresh-snapshot measurement.
- A production deployment and real multi-site validation have not
  been established by the evidence listed here.

The achieved outcome is a tested research prototype, supported by
forecasting and offline policy experiments, automated tests, and
component-level performance measurements. It is not claimed to be
a production-ready multi-site scheduling platform.

### D.8 Background control-plane maintenance

- Node-health refresh and periodic Pending-Pod reconciliation execute in
  a dedicated background maintenance worker, separate from the Pod watch
  event-consumption loop.
- Pending-Pod scheduling remains handled by its separate serial worker.
- The watch loop maintains the Kubernetes watch stream and enqueues
  eligible Pending-Pod events; maintenance is not performed synchronously
  in the watch event-consumption path.
- Shared in-memory quarantine state is protected by a lock when health
  refresh updates it and candidate discovery reads it.
- Kubernetes API timeout coverage includes node listing, Pod resource
  listing, background reconciliation, and the watch stream.
- The scheduler compiled successfully. The subsequent final active
  regression suite passed 107 tests, including maintenance-worker,
  watch-loop delegation, timeout regression coverage, and
  quarantine-lock/last-worker protection.
- Live local three-node Minikube execution confirmed a node-health refresh
  and repeated Pending-Pod reconciliation scans while the watch loop
  remained active. The observed scans found zero Pending Pods.
- This verifies background execution and the tested timeout boundaries;
  it does not establish an end-to-end scheduling latency improvement
  under live cluster load.


## D.9 Sim-to-real safety and serving-time policy controls

- The active serving policy uses the canonical 11-feature state and
  4-action interface.
- Serving-time policy inference is deterministic and invokes the policy
  with `training=False`; epsilon exploration is not used for live
  placement decisions.
- The scheduler constructs a legal-action mask and validates the
  selected action before proceeding.
- Placement admission uses carbon availability, worker health,
  resource fit, telemetry freshness, network-transfer constraints,
  and workload deadline checks. Invalid or unavailable inputs cause
  placement to be rejected or deferred rather than guessed.
- A final pre-binding validation checks fresh node telemetry, TCN health,
  and CPU/RAM utilisation before the Kubernetes binding operation.
- Three dedicated regression tests verify that serving inference does
  not invoke epsilon exploration, selects only legal actions, and
  rejects an empty action mask.
- The final active test suite passed 107 tests.

Supporting evidence:
- `tests/test_dqn_serving_safety.py`
- `Experiments/evidence/final_verification_output.txt`

Limitations:
- The TCN health model still relies on synthetic training labels and
  requires calibration against real operational condition labels.
- The offline CQL policy experiment does not establish online DQN
  training or production policy improvement.
- No full production multisite deployment or calibrated real-world
  SLA-violation study has been established.
- These safeguards reduce unsafe placement risk; they do not prove
  that SLA violations are impossible.
