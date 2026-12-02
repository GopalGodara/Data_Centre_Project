"""
CONTRACT §2 — the ONLY thing allowed to produce a green/brown pair.
Agglomerative (Ward) clustering on each zone's standardized
[24h diurnal CI profile + mean + std + renewable_share].
Lower-carbon cluster = GREEN, higher = BROWN.  No argmin/argmax. No hardcoded zones.
Run:  python environment/cluster_zones.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parent.parent          # .../Major_Project
DEFAULT_CSV = ROOT / "data" / "carbon_train_data.csv"


def _zone_features(df):
    """One row per zone: 24-dim hour-of-day profile ++ [mean, std, renewable_mean]."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["carbon_intensity"] = pd.to_numeric(df["carbon_intensity"], errors="coerce")
    df = df.dropna(subset=["timestamp", "carbon_intensity"])
    df["hour"] = df["timestamp"].dt.hour
    feats, names = [], []
    for zone, g in df.groupby("zone"):
        diurnal = (g.groupby("hour")["carbon_intensity"].mean()
                     .reindex(range(24))
                     .fillna(g["carbon_intensity"].mean())
                     .values.astype(float))
        mean = float(g["carbon_intensity"].mean())
        std = float(g["carbon_intensity"].std() or 0.0)
        ren = float(g["renewable_pct"].mean()) if "renewable_pct" in g else 0.0
        feats.append(np.concatenate([diurnal, [mean, std, ren]]))
        names.append(str(zone))
    return np.array(feats, dtype=float), names


def cluster_zones(csv_path=None, n_clusters=2, exclude_zones=None, seed=42):
    csv_path = Path(csv_path) if csv_path else DEFAULT_CSV
    df = pd.read_csv(csv_path)
    for col in ("timestamp", "zone", "carbon_intensity"):
        if col not in df.columns:
            raise ValueError(f"CSV missing column '{col}'; got {list(df.columns)}")

    # CONTRACT §0 safety net: a bare national/aggregate row must never enter training.
    zones_found = sorted(df["zone"].astype(str).unique())
    auto_drop = [z for z in zones_found if z.strip().upper() in {"IN", "NATIONAL", "MAINLAND"}]
    if auto_drop:
        print(f"WARN: dropping national/aggregate zone(s) {auto_drop} per CONTRACT §0")
    exclude = set(exclude_zones or []) | set(auto_drop)
    if exclude:
        df = df[~df["zone"].astype(str).isin(exclude)]

    X, names = _zone_features(df)
    if len(names) < n_clusters:
        raise ValueError(f"need >= {n_clusters} zones after exclusions, got {names}")

    zone_means = df.groupby("zone")["carbon_intensity"].mean()

    Xs = StandardScaler().fit_transform(X)
    labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(Xs)

    # cluster mean = unweighted mean of its member zones' means (consistent w/ ordering below)
    cluster_mean = {}
    for c in range(n_clusters):
        members = [names[i] for i in range(len(names)) if labels[i] == c]
        cluster_mean[c] = float(np.mean([zone_means[m] for m in members]))
    order = sorted(cluster_mean, key=lambda c: cluster_mean[c])      # ascending carbon
    gc, bc = order[0], order[-1]
    green = [names[i] for i in range(len(names)) if labels[i] == gc]
    brown = [names[i] for i in range(len(names)) if labels[i] == bc]
    contrast = cluster_mean[bc] - cluster_mean[gc]

    # ---- human-readable table (eyeball: green members < brown members) ----
    print("\nPer-zone mean CI (gCO2/kWh) and assigned meta-zone:")
    for n in sorted(names, key=lambda z: zone_means[z]):
        tag = "GREEN" if labels[names.index(n)] == gc else "BROWN"
        print(f"  {n:8s} mean={zone_means[n]:7.1f}  -> {tag}")
    try:
        sil = silhouette_score(Xs, labels) if len(set(labels)) > 1 else float("nan")
        print(f"\n[sanity] silhouette={sil:.3f}  (>=0.20 = the 2-way split is meaningful; "
              f"near 0 = zones are too similar, contrast will be weak)")
    except Exception:
        pass

    # ---- PASTE-READY lines for CONTRACT §2 (exact format of the blank) ----
    print("\n----- COPY THESE THREE LINES INTO CONTRACT.md §2 -----")
    print(f"GREEN = {green}")
    print(f"BROWN = {brown}")
    print(f"CONTRAST = {contrast:.1f} gCO2/kWh")
    print("------------------------------------------------------\n")
    return green, brown, contrast


if __name__ == "__main__":
    cluster_zones()