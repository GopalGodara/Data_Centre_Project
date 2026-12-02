# CONTRACT.md 
## §0 FORBIDDEN (these caused past bugs — never use again)

- Training input filename: ONLY `data/carbon_train_data.csv`.
  DEAD names: carbon_real_data.csv, india_regional_actual.csv, neso_regional_actual.csv,
  merge-csv\*.csv. (NESO/UK + merge-csv = backup/ablation ONLY, never the training path.)
- Zone→green/brown: ONLY via `cluster_zones()` (agglomerative).
  DEAD methods: argmin/argmax on the mean; hardcoding IN-KA/IN-MH; the *0.7 / *1.3 scaling hack.
- Redis key prefix: ONLY `ci:`. DEAD: carbon_now:, carbon_forecast:, now:, forecast:.
- Node label key: ONLY `carbon-aware.io/cluster`. DEAD: region=, zone=, topology=.
- Normalization divisor: ONLY 1000.0. DEAD: 800.0, any per-file constant.
- State dim: ALWAYS 6. `renewable_pct` is in the CSV but NOT in the state (reserved).
  Never add a 7th channel to the state vector.
- The live DQN on Tuesday is FROZEN inference. It does not learn at runtime.

## §1 DATA SOURCE

Path: data/carbon_train_data.csv (Anushka's merged EM-India regional file; license = Olivier email)
Columns (exact order, exact names): timestamp, zone, carbon_intensity, renewable_pct

- timestamp: ISO8601, parse with pd.to_datetime(..., utc=True). All zones share the same hourly grid.
- zone: EM region codes (IN-\*). Distinct values = the regions to be clustered. NO national/IN row.
- carbon_intensity: float, gCO2/kWh. Coerce with pd.to_numeric(errors='coerce'), then dropna.
- renewable_pct: float, present but UNUSED in state (§0).
  Drop duplicate (zone,timestamp) rows. Resample half-hourly->hourly only if a zone is sub-hourly.

## §2 ZONE -> CLUSTER MAP (the only thing that may produce green/brown)

Method: environment/cluster_zones.py -> AgglomerativeClustering(ward) on each zone's
[24h diurnal profile + mean + std + renewable_share], standardized. n_clusters=2.
Lower-carbon cluster = GREEN, higher = BROWN. K is a parameter; demo runs at K=2.

GREEN = ['IN-NE', 'IN-NO', 'IN-SO']
BROWN = ['IN-EA', 'IN-WE']
CONTRAST = 217.6 gCO2/kWh

Live mapping: a node belongs to a cluster by its label (§8). The cluster map written to Redis
(`cluster:map`) is {node*name: "green"|"brown"} derived from labels, NOT recomputed per pod.
Clustering of \_nodes* happens on the 15-min cycle over HEALTHY nodes only (§8 cordon).

## §3 NORMALIZATION CONSTANTS (identical in train env AND live scheduler)

NORM = 1000.0 # divide every carbon value by this, then clip to [0,1]. EVERY file.
QUEUE_CAP = 10 # live queue_norm = min(pending_pods / QUEUE_CAP, 1.0) # (training env SAMPLES queue ~ U(0,1); live COMPUTES it as above. # Both stay in [0,1] so the policy sees in-distribution values.)
POD_CLASS: 0.0 = latency-sensitive, 1.0 = batch. Read from pod annotation
carbon-aware.io/class ("latency"->0.0, "batch"->1.0, missing->0.0).

## §4 STATE VECTOR (shape (6,), dtype np.float32, THIS order, no exceptions)

idx 0 c_green = ci:now:green / NORM, clipped
idx 1 c_brown = ci:now:brown / NORM, clipped
idx 2 fc_green = forecast_window_green[0] / NORM, clipped # 1h-AHEAD head of the window
idx 3 fc_brown = forecast_window_brown[0] / NORM, clipped # (matches env's "next row";
idx 4 queue_norm = per §3 the other 23 values are for
idx 5 pod_class = per §3 defer/display only, NOT state)
RULE: fc slot = window[0] in BOTH simulator and live. Never swap to a 6h-mean in one and 1h in the
other — that is a silent distribution shift and the #1 thing this contract exists to prevent.

## §5 REDIS KEYS (Redis stores strings; writer does str(float)/json.dumps, reader does float()/json.loads)

ci:now:green -> str(float) # current green CI (gCO2/kWh, RAW, not normalized)
ci:now:brown -> str(float) # current brown CI
ci:fc:green -> json list[24] # PatchTST/persistence 24h window, RAW floats
ci:fc:brown -> json list[24] # reader takes [0] for state idx2/3
cluster:map -> json dict # {node_name: "green"|"brown"}
ci:last:green -> str(float) # resilience: last-good value, rewritten every refresh
ci:last:brown -> str(float) # read ONLY when ci:now:\* missing / API down
Serialization is part of the contract. A float stored as "350.0" and read with float() is correct;
a list stored comma-joined and read with split(",") is WRONG (use json).

## §6 FILE PATHS (canonical; trainers SAVE here, scheduler LOADS from here — must match exactly)

data/carbon_train_data.csv
environment/cluster_zones.py
environment/carbon_routing_env.py
ml_models/tcn/model.py ml_models/tcn/train.py
ml_models/dqn/dqn_agent.py ml_models/dqn/train_dqn.py
ml_models/patchtst/train_patchtst.py ml_models/patchtst/serve_patchtst.py
serving/cache_forecast.py serving/scheduler_main.py
serving/get_metrics.py
artifacts/tcn_health_model.pth # TCN weights (train.py output)
artifacts/policy.pt # DQN/CQL weights (train_dqn.py output) <-- Aradhya/Kirti
artifacts/patchtst_green/ # HF PatchTSTForPrediction dir (save_pretrained)
artifacts/patchtst_brown/
NEVER rename an artifact path to "make it work" — fix the loader to match this table.

## §7 decide() CONTRACT (serving/scheduler_main.py)

Input : state np.float32 (6,) per §4 ; cluster_map dict ; pending_count int ; pod_class float
Output: int action in {0,1,2} = {route green, route brown, defer}
Fallback ladder (try -> except -> next), in THIS order:

1. if artifacts/policy.pt loaded: action = argmax(policy(state)) # frozen inference
2. except / not loaded -> greedy: action = 0 if c_green<=c_brown else 1
   with defer rule: if pod_class==1.0 (batch) and min(c_green,c_brown) > DEFER_CARBON_THRESH
   -> action = 2
3. except / Redis dead -> static default action = 0 (and log "RESILIENCE: static fallback")
   DEFER_CARBON_THRESH = 0.7 # i.e. 700 gCO2/kWh normalized; batch waits only when both zones dirty
   Node binding (after action): pick the LEAST-LOADED healthy node whose label == chosen cluster
   (best-fit heuristic, O(cluster size)); if none healthy in that cluster, fall to other cluster.

## §8 THRESHOLDS & CADENCES (the two independent clocks + the fast reflex)

TCN health gate threshold : 0.5 (score < 0.5 -> node unhealthy)
Safety check (post-placement) : util < 0.90 AND (temp OK if a temp metric exists; else skip+log)
CLOCK 1 carbon refresh : every 15 min (EM/PatchTST -> ci:now:_, ci:fc:_, ci:last:\*)
CLOCK 2 cluster refresh : every 15 min (cluster healthy nodes -> cluster:map)
REFLEX (event-driven, O(1)) : on Prometheus/K8s event, if node unhealthy -> kubectl cordon,
remove from cluster:map candidates BETWEEN CLOCK-2 ticks.
CLOCK 1 and CLOCK 2 are SEPARATE loops. Never merge them on a slide or in code.
Node labels (set once, read by §7 binding):
kubectl label node <name> carbon-aware.io/cluster=green
kubectl label node <name> carbon-aware.io/cluster=brown

## §9 TUESDAY: WHAT IS REAL vs RESERVED (demo-naming anchor — say the LEFT column only if the

thing is actually in the running path; otherwise say the RIGHT column)
EM live -> Redis REAL (Anushka) -> say "live EM feed"
Forecaster in ci:fc:_ persistence baseline -> say "persistence baseline"
(PatchTST trained but not in path = "PatchTST interface,
persistence instantiated; transformer drop-in")
PatchTST in ci:fc:_ RESERVED until §Block2 green -> only then say "PatchTST"
TCN health (cpu,ram) REAL (Kirti, 2-ch) -> say "TCN health monitor"
TCN temp channel RESERVED (no sensor) -> say "util-only gate; thermal reserved"
Agglomerative clustering K=2 REAL (cluster_zones) -> say "agglomerative clustering (K=2)"
Event-driven cordon VERIFY in code -> if wired: "O(1) cordon reflex"; else "specified"
DQN live O(K)+best-fit bind REAL once policy.pt exists -> else "greedy lowest-carbon"
Reward Carbon - a*SLA - b*Hops PARTIAL (carbon only) -> say "carbon term live; SLA/hops reserved"
CQL safe-fallback RESERVED (greedy stands in)-> say "greedy standing in for CQL baseline"
Redis-dead resilience REAL (try/except + ci:last\*) -> say "cached-state fallback"
