# CQL v2 to DQN Policy Transfer Record

**Date:** 1 December 2026
**Status:** TRANSFER VERIFIED
**Training performed during transfer:** No

## 1. Purpose

This document records the verified transfer of the selected offline CQL v2 policy weights into the canonical 11-state/4-action DQN implementation.

The operation converts the checkpoint format and maps the CQL policy weights into the DQN agent. It does not train, fine-tune, or otherwise update the learned weights.

## 2. Source and destination

| Item | Path |
|---|---|
| Canonical project root | `Data_Centre_Project/` |
| Canonical DQN implementation | `ml_models/DQN/dqn_agent.py` |
| CQL source checkpoint | `INFRA/Workload/placement_cql_v2_run/best_checkpoint.pt` |
| Transferred DQN checkpoint | `Artifacts/dqn_online_11x4/cql_v2_initial_policy.pt` |

Source checkpoint format: `placement_cql_11x4_v2`
Destination checkpoint format: `masked_double_dqn_11x4_v1`

The original CQL checkpoint was retained unchanged.

## 3. State and action contract

Both checkpoints use 11 state features and 4 actions.

Canonical DQN feature order:

1. `carbon_green_current`
2. `carbon_brown_current`
3. `carbon_green_forecast`
4. `carbon_brown_forecast`
5. `network_green_cost`
6. `network_brown_cost`
7. `queue_norm`
8. `cpu_headroom`
9. `memory_headroom`
10. `health_score`
11. `deadline_slack`

The CQL checkpoint's abbreviated feature names were mapped to the canonical DQN names in the same order.

Action mapping:

| Action ID | Meaning |
|---:|---|
| 0 | `PLACE_GREEN` |
| 1 | `PLACE_BROWN` |
| 2 | `DEFER` |
| 3 | `NETWORK_FIRST` |

The state dimension, action dimension, feature order, and action mapping are compatible.

## 4. Source experiment provenance

The selected source is the CQL v2 checkpoint.

Recorded source metadata:

- Format: `placement_cql_11x4_v2`
- State size: 11
- Action size: 4
- Seed: 20261130
- Conservative coefficient (`alpha`): 1.0
- Discount factor (`gamma`): 0.99
- Selected epoch: 131
- Validation loss: 0.7966090441
- Validation TD loss: 0.0418432243
- Validation conservative gap: 0.7547658086

These are source experiment metrics, not results of DQN training or online evaluation.

## 5. Transfer and verification results

The transfer loaded the CQL policy into the canonical DQN agent and saved the resulting DQN-format checkpoint.

Recorded verification:

| Check | Result |
|---|---|
| CQL source checkpoint loaded | PASS |
| 11-state / 4-action dimensions | PASS |
| Canonical feature order | PASS |
| Action mapping | PASS |
| Policy parameter count | 5,188 |
| Target parameter count | 5,188 |
| Destination checkpoint saved | PASS |
| Destination checkpoint reload | PASS |
| Policy weights compared after reload | PASS |
| Target weights compared after reload | PASS |
| Original CQL checkpoint retained | PASS |

The policy and target state dictionaries were compared tensor-by-tensor after saving and reloading. Both comparisons passed using exact tensor equality.

Destination checkpoint size: 47,547 bytes.

## 6. DQN initialization state

The transferred checkpoint reports:

- `epsilon = 1.0`
- `training_steps = 0`
- `gamma = 0.99`

This is expected for a newly initialized DQN agent whose policy and target networks have been initialized from the CQL weights.

**Interpretation:** this is a CQL-initialized DQN checkpoint. It is not evidence of completed DQN online training or fine-tuning.

The DQN implementation's separate smoke tests exercised action masking, replay storage, a training step, target-network update, and checkpoint save/load using synthetic test transitions. Those tests verify mechanics; they do not constitute a trained DQN experiment.

## 7. Architecture and integration boundary

The intended research contract is:

- CQL provides offline policy initialization.
- DQN provides the online learning mechanism in the simulator.
- Any future online training must use the same 11-state/4-action contract.
- The RL action selects a placement objective.
- Deterministic downstream logic selects the site, eligible worker profile, and physical node.

The transferred checkpoint is currently an offline artifact. It has **not** been integrated into the active Kubernetes serving scheduler.

At the time of this record, `Serving/scheduler_main.py` still uses its existing 6-state/3-action carbon-routing contract. It must not be described as loading or executing this 11-state/4-action checkpoint.

The inherited `Aradhya_DataCenter_DQN_Dashboard` implementation and its older `integration/scheduler_main.py` are not evidence of integration into the canonical serving path.

## 8. Claims supported by this record

Supported:

- The selected CQL v2 policy weights were transferred into the canonical DQN checkpoint format.
- The destination checkpoint reloads successfully.
- Policy and target weights match exactly after reload.
- The transferred artifact uses the canonical 11-state/4-action contract.
- No training was performed during the transfer.

Not supported:

- That DQN online training has been completed.
- That the transferred policy has passed a new held-out evaluation.
- That the policy has been deployed in Kubernetes.
- That the active serving scheduler consumes the transferred checkpoint.
- That the policy has demonstrated production performance or physical carbon savings.

## 9. Final status

**CQL v2 → DQN checkpoint transfer: COMPLETE AND VERIFIED.**

**DQN online training: NOT PERFORMED.**

**Active serving integration: NOT YET COMPLETED.**

The transferred checkpoint is retained at:

`Artifacts/dqn_online_11x4/cql_v2_initial_policy.pt`
