# Project Results and Evidence

This folder contains selected research outputs, source metrics, generated
visualisations, architecture diagrams, and local Kubernetes demonstration
evidence for the carbon-aware scheduling project.

## 01 — Architecture
- Offline research and model development diagram.
- Online scheduling and local Kubernetes diagram.
- Experimental evaluation diagram.
- Editable system architecture PowerPoint source.

## 02 — PatchTST Carbon Forecasting
- Measured 2025 carbon dataset.
- GREEN and BROWN test metrics.
- Combined training summary.
- Forecasting uses a 168-hour context and 24-hour horizon.
- GREEN and BROWN represent grid-carbon groupings, not worker clusters.

## 03 — WGAN-GP
- 1,000 generated 24-hour regional trajectories.
- Regional labels.
- Evaluation metrics covering distribution, diurnal profile,
  autocorrelation, and physical validity.

WGAN-GP is a separate generative-modelling experiment. Its generated
trajectories are not claimed to have trained or improved the later CQL policy.

## 04 — Kubernetes Demonstration
- Scheduler placement screenshot.
- Pod running verification.
- Redis outage fallback test.

These are local prototype demonstrations, not evidence of a production
multi-site deployment.

## 05 — Testing and Benchmarks
- Contract conformance test evidence.
- Redis versus recomputation latency.
- Action-scaling results.
- Benchmark output.

## 06 — Carbon Data and Monitoring
- Historical carbon data seeding evidence.
- TCN training log.
- Carbon-routing environment smoke test.
- Regional clustering zone means.

A TCN training log is not proof of calibrated live health classification.

## 07 — Source Metrics
Reference copies of selected PatchTST and WGAN-GP metric files.
The primary experiment-specific files are in folders 02 and 03.

## 08 — Generated Visualisations
- PatchTST GREEN and BROWN actual-versus-predicted examples.
- PatchTST versus persistence MAE comparison.
- WGAN-GP regional real-versus-synthetic profile comparison.
- WGAN-GP regional distribution comparison.

These plots were generated from existing checkpoints, datasets, metrics,
and saved synthetic trajectories. The plotting script does not retrain
the models or regenerate synthetic trajectories.

## Evidence and interpretation notes
- Distinguish measured carbon data from generated synthetic trajectories.
- Distinguish simulated network conditions from physical network measurements.
- Distinguish local Kubernetes prototype results from multi-site deployment.
- Forecasting accuracy does not by itself establish carbon savings.
- Synthetic-data evaluation does not establish downstream policy improvement.
- Do not describe offline CQL training as online DQN training.

## Remaining evidence gap
A dedicated screenshot of live Prometheus CPU/RAM metrics has not yet
been added to this folder. Do not treat the TCN training log or a
Prometheus-related source script as a substitute for that screenshot.
