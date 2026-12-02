# Experiment B: Control-Plane Latency and Component Scaling

## Objective

Evaluate the latency of selected Kubernetes API and Prometheus operations,
and measure the scaling behaviour of the scheduler's in-process Pod snapshot
and resource-accounting operations.

This experiment is a component-level benchmark. It does not measure
end-to-end scheduling latency or successful Pod placement.

## Experimental scope

- Local Minikube environment with two eligible Ready workers.
- Ten repetitions for Kubernetes API and Prometheus operations.
- Ten repetitions for synthetic Pod snapshot scaling.
- Read-only Kubernetes API operations.
- No Pod scheduling or binding during the benchmark.
- Kubernetes API request timeouts: 3 seconds connect and 10 seconds read.
- Synthetic snapshot records contain equal numbers of bound Running Pods
  and unbound Pending Pods, each requesting 10m CPU and 8Mi memory.

## Kubernetes API and Prometheus latency

| Operation | Median (ms) | P95 (ms) | P99 (ms) |
|---|---:|---:|---:|
| List nodes | 8.106 | 17.808 | 23.150 |
| List all Pods | 71.409 | 89.752 | 92.153 |
| Prometheus telemetry: minikube-m02 | 15.345 | 31.691 | 37.199 |
| Prometheus telemetry: minikube-m03 | 31.567 | 53.130 | 53.824 |

All ten Kubernetes API requests for each operation succeeded. All ten
Prometheus telemetry requests for each worker succeeded.

The percentile values are descriptive estimates from ten observations;
they are not statistically robust production tail-latency guarantees.

## Synthetic Pod snapshot scaling

| Snapshot size | Bound Running | Unbound Pending | Median (ms) | P95 (ms) | P99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 10 | 5 | 5 | 0.052 | 0.077 | 0.092 |
| 100 | 50 | 50 | 0.458 | 0.607 | 0.658 |
| 500 | 250 | 250 | 1.624 | 1.960 | 2.021 |
| 1,000 | 500 | 500 | 3.326 | 4.480 | 4.691 |

The measured operation combines resource reservation accounting using
`resource_capacity_snapshot()` with Pending-queue counting. It uses synthetic
Pod records and two candidate workers. It does not include Kubernetes API
latency, Prometheus collection, policy inference, or final Pod binding.

## Network-estimator freshness check

The PostgreSQL-backed network transfer estimator was attempted twice for
IN-NE to IN-EA with a 10,000,000-byte transfer.

Both attempts were rejected because the network snapshot was approximately
107,207 seconds old, exceeding the configured maximum age of 600 seconds.

The observed 72.028 ms and 26.748 ms are failure-path timings only.
They must not be reported as successful network-estimation latency.
The freshness rejection is the expected fail-safe behaviour; the freshness
threshold was not weakened to obtain a successful benchmark result.

## Control-plane mitigation

Explicit Kubernetes API request timeouts bound the waiting time for
individual API operations.

Per-Pod processing has also been moved to a bounded, serial background
worker queue. This allows the watch loop to enqueue Pending Pods without
waiting for the full per-Pod placement process to finish.

However, node-health refreshes and reconciliation API reads remain
synchronous. Therefore, the implementation does not eliminate all
control-plane blocking.

## Interpretation

The benchmark identifies measurable latency in Kubernetes API reads and
Prometheus telemetry collection. The synthetic snapshot experiment shows
that the measured in-process resource-accounting and queue-counting
operation scales from 0.052 ms median at 10 records to 3.326 ms median
at 1,000 records in this environment.

These measurements do not establish end-to-end scheduling latency,
latency reduction against a previous implementation, or performance on
a production multi-site cluster.

## Limitations

- Only two eligible worker nodes were available.
- The environment was a local Minikube deployment.
- Kubernetes and Prometheus measurements used ten repetitions.
- Snapshot scaling used synthetic Pod records.
- No actual Pod scheduling or binding was performed by this benchmark.
- No successful network-estimator latency was obtained because the
  available network snapshot failed the freshness check.
- End-to-end scheduling latency and production-scale behaviour remain
  unmeasured.
