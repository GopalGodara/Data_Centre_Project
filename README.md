# Carbon-Aware Data Centre Workload Scheduling

A research prototype for carbon-aware workload placement across geographically distributed data-centre sites, integrating carbon-intensity forecasting, infrastructure health assessment, network-cost simulation, and reinforcement-learning-based scheduling.

## 1. Project Overview

This project investigates how workload placement decisions can account for multiple infrastructure and sustainability factors:

- Electricity carbon intensity.
- Forecast carbon intensity.
- Network transfer cost.
- Worker CPU and memory headroom.
- Worker health.
- Workload queue and deadline constraints.

The implementation combines measured historical electricity-carbon data, simulated network and workload environments, machine-learning models, and a Kubernetes-based scheduling prototype.

The repository contains research experiments, model checkpoints, infrastructure simulations, serving code, automated tests, and experimental evidence.

**Research scope:** This is a research prototype tested in a local Minikube environment. It is not a production-ready multi-region cloud scheduler, and no measured physical carbon savings are claimed.

## 2. System Architecture

The project follows two connected workflows.

### Offline research and model development

1. Historical electricity-carbon data preparation.
2. Carbon forecasting using PatchTST.
3. Synthetic workload and network scenario generation.
4. MDP construction for placement decisions.
5. Conservative Q-Learning (CQL) policy training.
6. Model evaluation and experimental analysis.

### Online scheduling prototype

The active serving implementation is `Serving/scheduler_main.py`.

Its scheduling workflow is:

1. Detect pending Kubernetes Pods.
2. Retrieve carbon information from Redis.
3. Evaluate worker health using the TCN model.
4. Identify eligible worker profiles.
5. Construct the 11-dimensional scheduling state.
6. Evaluate placement actions using the loaded policy.
7. Apply resource and safety checks.
8. Bind eligible Pods to Kubernetes workers.
9. Retry pending workloads and periodically reconcile infrastructure state.

The scheduler uses a deterministic, CQL-initialised policy for inference. It does not perform online reinforcement-learning training.

Cordon operations are configured for dry-run behaviour.

## 3. Placement State and Actions

The active placement policy uses an 11-dimensional state:

| State feature | Description |
|---|---|
| `carbon_green_current` | Current green-site carbon intensity |
| `carbon_brown_current` | Current brown-site carbon intensity |
| `carbon_green_forecast` | Green-site forecast carbon intensity |
| `carbon_brown_forecast` | Brown-site forecast carbon intensity |
| `network_green_cost` | Network cost associated with green placement |
| `network_brown_cost` | Network cost associated with brown placement |
| `queue_norm` | Normalised workload queue |
| `cpu_headroom` | Available CPU capacity |
| `memory_headroom` | Available memory capacity |
| `health_score` | Worker health assessment |
| `deadline_slack` | Remaining workload deadline allowance |

The policy supports four actions:

- `PLACE_GREEN`
- `PLACE_BROWN`
- `DEFER`
- `NETWORK_FIRST`

The green and brown groupings represent electricity-grid carbon characteristics, not worker-cluster health classifications.

## 4. Repository Structure

```text
.
├── Artifacts/
│   ├── dqn_online_11x4/
│   ├── patchtst_brown/
│   ├── patchtst_green/
│   ├── patchtst_measured_2025/
│   └── evidence/
├── Data/
├── Docs/
├── environment/
├── Experiments/
├── INFRA/
│   ├── Monitoring/
│   ├── Network/
│   ├── Simulation/
│   └── Workload/
├── integration/
├── ml_models/
│   ├── DQN/
│   ├── patchtst/
│   └── tcn/
├── Results/
├── Serving/
├── tests/
├── Contracts.md
├── requirements.txt
└── requirements-serving.txt
```

### Important directories

| Directory | Purpose |
|---|---|
| `Artifacts/` | Trained model checkpoints, metrics and evidence |
| `Docs/` | Technical closure and model documentation |
| `environment/` | Carbon-routing and data-centre simulation environments |
| `Experiments/` | Experimental scripts, reports and evaluation evidence |
| `INFRA/Monitoring/` | Infrastructure telemetry, health assessment and resource admission |
| `INFRA/Network/` | Network simulation and path-cost estimation |
| `INFRA/Simulation/` | MDP construction, transition simulation and CQL experiments |
| `INFRA/Workload/` | Workload generation and dataset preparation |
| `integration/` | Carbon data and Redis integration |
| `ml_models/` | DQN, PatchTST and TCN implementations |
| `Results/` | Figures, benchmark outputs and experimental results |
| `Serving/` | Active Kubernetes scheduler and Redis utilities |
| `tests/` | Automated contract, safety and scheduler tests |

## 5. Requirements

### Software prerequisites

- Python 3.12 recommended for the tested release environment.
- Redis server.
- Kubernetes cluster.
- Minikube for the local scheduler demonstration.
- Prometheus-compatible node telemetry for infrastructure monitoring.

The scheduler currently expects local Minikube kubeconfig and CA-certificate configuration.

### Python installation

Clone the repository and enter its root directory.

Create a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the complete project dependencies:

```bash
python -m pip install -r requirements.txt
```

For the scheduler's core Python dependencies only:

```bash
python -m pip install -r requirements-serving.txt
```

The requirements files specify package names but do not pin exact versions. They are not a fully locked, reproducible environment specification.

## 6. Model Checkpoints

The repository includes the following model artifacts.

| Model | Location | Purpose |
|---|---|---|
| PatchTST green | `Artifacts/patchtst_measured_2025/patchtst_green/` | Green-group carbon forecasting |
| PatchTST brown | `Artifacts/patchtst_measured_2025/patchtst_brown/` | Brown-group carbon forecasting |
| TCN health model | `Artifacts/tcn_health_model.pth` | Worker health inference |
| CQL-initialised placement policy | `Artifacts/dqn_online_11x4/cql_v2_initial_policy.pt` | Deterministic 11-state/4-action placement inference |

The active scheduler loads the TCN and placement-policy checkpoints from `Artifacts/`.

The PatchTST models belong to the carbon-forecasting workflow. The active scheduler consumes carbon observations and forecasts through Redis; it does not directly load the PatchTST model checkpoints.

The CQL-initialised placement policy is used for inference. The presence of DQN implementation and training code does not imply that online training is active in the serving scheduler.

## 7. Running Automated Tests

From the repository root, with the virtual environment activated:

```bash
python -m pytest -q
```

### Verified release result

The cleaned GitHub release copy was tested on 2 December 2026.

```text
107 passed
```

The test suite covers contract behaviour, placement safety, scheduler maintenance, monitoring, network-cost estimation, MDP functionality and integration components.

The test result demonstrates automated test success in the tested local environment. It does not establish production-scale deployment reliability.

## 8. Running the Kubernetes Scheduler

The active scheduler entry point is:

```text
Serving/scheduler_main.py
```

Before starting it, the environment must provide:

1. A running Kubernetes cluster accessible through the local kubeconfig.
2. The Minikube CA certificate at `~/.minikube/ca.crt`.
3. Redis accessible at `localhost:6379`.
4. The required Redis carbon and cluster-mapping keys.
5. Correctly configured worker labels and site mappings.
6. Available CPU and memory telemetry for worker-health assessment.
7. The TCN and placement-policy checkpoints included in `Artifacts/`.

Start the scheduler from the repository root:

```bash
python Serving/scheduler_main.py
```

The scheduler is currently configured for local Minikube access. It does not automatically configure itself for in-cluster Kubernetes execution.

Redis and Kubernetes must be configured independently. Installing Python requirements does not start either service.

### Redis utilities

`Serving/seed_redis.py` is included as a historical Redis-seeding utility.

It currently expects a local historical CSV at `data/carbon_train_data.csv`, which is not included in the public release. Its example cluster mapping and persistence-based forecast should not be treated as a validated multi-site deployment configuration.

Configure the Redis data source, forecast values and cluster mapping for the target environment before using this utility.

## 9. Experimental Work

### Carbon forecasting

PatchTST experiments use historical measured electricity-carbon data from five Indian grid zones:

- IN-NE
- IN-NO
- IN-SO
- IN-EA
- IN-WE

The green grouping comprises IN-NE, IN-NO and IN-SO.

The brown grouping comprises IN-EA and IN-WE.

The forecasting setup uses:

- 168-hour historical context.
- 24-hour forecast horizon.
- Patch length of 24.
- Stride of 12.
- Model dimension of 64.
- Four attention heads.
- Three model layers.

The repository contains trained checkpoints, evaluation metrics and generated figures.

### Network simulation

The network simulator models five sites and twenty directed links.

The network dataset is simulated, not measured production-network telemetry.

### Workload simulation

Synthetic workload generators produce latency-sensitive and batch workload scenarios.

These workloads are used for controlled placement experiments and MDP construction.

### CQL placement experiments

The offline placement experiments use an 11-state/4-action MDP.

The second-generation CQL experiment contains 1,119 transitions, with training, validation and test partitions.

The serving policy checkpoint is CQL-initialised and used for deterministic inference.

## 10. Data and Reproducibility

The public repository does not include the raw measured Electricity Maps dataset or certain measured-data-derived intermediate datasets.

This is intentional. Access and redistribution conditions must be respected.

The repository retains relevant model checkpoints, evaluation summaries, manifests and experimental evidence where suitable for redistribution.

To reproduce measured-data experiments, obtain the underlying dataset through an appropriately authorised source and follow its applicable licensing and access terms.

The project distinguishes:

- Measured historical carbon observations.
- Simulated network conditions.
- Synthetic workload traces.
- Model-generated predictions.
- Automated test results.
- Local Kubernetes integration evidence.

These categories should not be interpreted as interchangeable evidence.

## 11. Limitations

The following limitations apply to the current implementation:

1. The Kubernetes serving implementation is designed around local Minikube configuration.
2. Redis currently uses a localhost connection configuration.
3. The TCN health model uses synthetic training labels and requires further operational calibration.
4. Network conditions and workload traces are simulated.
5. The scheduler's policy performs deterministic inference rather than online reinforcement-learning updates.
6. Cordon operations are dry-run only.
7. Production multi-region deployment and physical carbon savings have not been demonstrated.
8. Dependency versions are not fully pinned.
9. The Redis seeding utility requires configuration and an authorised local carbon dataset before use.

## 12. Research Scope

The project investigates the feasibility of combining carbon-aware placement, infrastructure health, network-cost awareness and workload constraints within a hierarchical data-centre scheduling framework.

Its experimental results provide evidence from measured datasets, simulation, model evaluation, automated tests and local Kubernetes integration.

The results should be interpreted within the scope of those evidence sources. They do not establish production deployment performance or independently measured reductions in data-centre emissions.

## 13. License and Data Attribution

No general open-source software licence is implied by this repository unless a separate `LICENSE` file is provided.

Third-party datasets, model dependencies and external resources remain subject to their respective terms and licences.

Measured electricity-carbon data should be obtained and used only in accordance with the applicable provider access and redistribution conditions.

---

**Project status:** Research prototype — implementation and local verification completed for the included release scope; production deployment and real-world carbon-impact validation remain future work.

## Data Attribution and Academic Permission

Historical electricity carbon-intensity data used in this research was obtained through the Electricity Maps Academic Access programme.

**Attribution:** Source: ElectricityMaps.com

Electricity Maps provided written approval on 26 October 2026 for the academic research use case involving WGAN-GP training on historical carbon-intensity data and the use of generated synthetic trajectories for offline reinforcement-learning research.

The underlying Electricity Maps dataset is not included in this repository. Users must obtain their own access and comply with the applicable Electricity Maps terms and conditions.

The presence of trained models, metrics, plots or other research outputs does not grant permission to redistribute the underlying source dataset.

