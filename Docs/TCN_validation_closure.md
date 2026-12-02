# TCN Evidence Collection and Validation Closure

**Closure date:** 2026-12-01
**Status:** Evidence collection complete; real-world model validation pending.

## 1. Purpose

Collect timestamped Prometheus CPU and RAM telemetry and independent Kubernetes node-condition and Lease evidence for the TCN health-monitoring work.

The purpose was to establish whether the required operational evidence could be collected reliably. This exercise does not establish that the TCN predicts real node failures.

## 2. Evidence retained

The following artifacts are preserved:

- `Data/tcn_evidence/node_evidence.jsonl` — original append-only evidence records.
- `Data/tcn_evidence/deduplicated_observations.csv` — deduplicated CPU/RAM observations.
- `INFRA/Monitoring/collect_tcn_evidence.py` — evidence collection implementation.
- `INFRA/Monitoring/tests/test_collect_tcn_evidence.py` — collector tests.

The JSONL contains 16 records: 6 earlier v1 records and 10 v2 records. The v2 records cover both Minikube nodes, with five records per node. All ten v2 records report collection status `COMPLETE`.

`COMPLETE` describes evidence collection completeness only. It is not a node-health classification or a TCN validation result.

## 3. Telemetry findings

The v2 records contain timestamped CPU and RAM telemetry for both nodes.

The reviewed telemetry windows have:
- 12 samples per metric per window.
- CPU and RAM timestamps aligned within each window.
- 60-second sample cadence.
- Finite utilization values in the expected [0, 1] range.
- Fresh latest samples at collection time.

The deduplicated dataset contains 34 unique timestamped observations: 17 per node. Repeated observations across overlapping collection windows were deduplicated. The audit found no conflicting values for duplicate timestamps.

The original JSONL was retained unchanged.

## 4. Independent Kubernetes evidence

The collector also recorded node conditions, Lease information, and node events.

During the reviewed v2 collection:
- Both nodes reported Ready=True.
- MemoryPressure, DiskPressure, and PIDPressure were False.
- Node Leases were available and fresh in the reviewed records.
- Event queries were available and returned no node events.

Condition heartbeat timestamps were not consistently refreshed on every observation. This is recorded as diagnostic evidence, not treated by itself as proof of node failure. Lease freshness provides a separate liveness signal.

No adverse node incident was captured in this collection. Absence of events is not proof that a node is healthy.

## 5. TCN model limitations

The existing TCN checkpoint was trained using synthetic telemetry and synthetic target labels. Its training performance therefore demonstrates fit to that synthetic training setup only.

The serving path can obtain real Prometheus telemetry and run TCN inference, but this evidence collection did not produce independently labelled real incidents or a ground-truth dataset suitable for calibration.

Consequently:
- The current checkpoint is not validated against real operational incidents.
- The serving threshold of 0.5 is not calibrated against independently labelled real-world outcomes.
- The collected Kubernetes conditions and Lease snapshots must not be retroactively presented as TCN training labels.
- No claim of real-world failure-prediction accuracy is made.

## 6. Test status

At the time of this closure, the focused collector tests passed (25 tests), and the full Monitoring test suite passed (62 tests, with one environment-related warning).

These tests establish software behavior for the collector and its evidence-handling logic. They do not establish predictive validity of the TCN.

## 7. Final disposition

**Evidence collection: COMPLETE.**

**Real-world TCN validation: PENDING.**

The evidence artifacts are preserved. No further collection run, synthetic relabelling, checkpoint retraining, or threshold adjustment is part of this closure.

Further validation requires independently labelled operational incidents or other defensible ground-truth outcomes, followed by a separate calibration and evaluation protocol. Until then, the TCN should be described as a synthetic-trained model evaluated on live telemetry for inference-path integration, not as a real-world validated node-failure predictor.
