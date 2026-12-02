import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Results" / "08_Generated_Visuals"
PATCH_OUT = OUT / "PatchTST"
WGAN_OUT = OUT / "WGAN_GP"

PATCH_OUT.mkdir(parents=True, exist_ok=True)
WGAN_OUT.mkdir(parents=True, exist_ok=True)

# ---------------- PATCHTST: ACTUAL VS PREDICTED ----------------
from ml_models.patchtst.patchtst_model import PatchTST
from ml_models.patchtst.train_patchtst import load_cluster_series, make_windows

csv_path = ROOT / "Data" / "carbon_train_measured_2025.csv"
clusters, _ = load_cluster_series(csv_path)

for name in ("green", "brown"):
    cluster = clusters[name]
    values = cluster["values"]
    timestamps = cluster["timestamps"]

    train_end = int(len(values) * 0.70)
    val_end = int(len(values) * 0.85)

    test_x, test_y = make_windows(values, val_end, len(values))

    checkpoint_path = (
        ROOT / "Artifacts" / "patchtst_measured_2025"
        / f"patchtst_{name}" / "best_model.pt"
    )
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )

    model = PatchTST(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        prediction = model(test_x[:1]).numpy().reshape(-1)

    actual = test_y[0].numpy().reshape(-1)
    start = timestamps[val_end]

    hours = pd.date_range(start=start, periods=24, freq="h")

    plt.figure(figsize=(11, 5))
    plt.plot(hours, actual, marker="o", label="Actual measured")
    plt.plot(hours, prediction, marker="s", linestyle="--", label="PatchTST forecast")
    plt.title(f"{name.upper()} PatchTST: 24-hour forecast example")
    plt.xlabel("Target time (UTC)")
    plt.ylabel("Carbon intensity (gCO2/kWh)")
    plt.xticks(rotation=35)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PATCH_OUT / f"{name}_actual_vs_predicted.png", dpi=180)
    plt.close()

# ---------------- PATCHTST: MAE BASELINE COMPARISON ----------------
metrics = {
    "GREEN": json.loads(
        (ROOT / "Results/02_PatchTST/green_metrics.json").read_text()
    ),
    "BROWN": json.loads(
        (ROOT / "Results/02_PatchTST/brown_metrics.json").read_text()
    ),
}

labels = list(metrics)
patch_mae = [metrics[k]["test_mae_gco2_kwh"] for k in labels]
baseline_mae = [metrics[k]["persistence_test_mae_gco2_kwh"] for k in labels]

x = np.arange(len(labels))
width = 0.34

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, patch_mae, width, label="PatchTST")
plt.bar(x + width/2, baseline_mae, width, label="Persistence")
plt.xticks(x, labels)
plt.ylabel("Test MAE (gCO2/kWh)")
plt.title("PatchTST vs Persistence Baseline")
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.savefig(PATCH_OUT / "patchtst_vs_persistence_mae.png", dpi=180)
plt.close()

# ---------------- WGAN-GP: REGIONAL DIURNAL PROFILE ----------------
real_path = ROOT / "Data" / "carbon_train_data.csv"
fake_path = ROOT / "Results/03_WGAN_GP/13_WGAN_Synthetic_Trajectories_1000.csv"

real = pd.read_csv(real_path)
fake = pd.read_csv(fake_path)

real["timestamp"] = pd.to_datetime(real["timestamp"], utc=True)
hour_cols = [f"hour_{i:02d}" for i in range(24)]

fig, axes = plt.subplots(1, 5, figsize=(19, 4), sharey=True)

zones = ["IN-EA", "IN-NE", "IN-NO", "IN-SO", "IN-WE"]

for ax, zone in zip(axes, zones):
    r = real[real["zone"] == zone].copy()
    f = fake[fake["region"] == zone]

    # Generated sequence position 0 is conditioned at noon.
    r["sequence_hour"] = (r["timestamp"].dt.hour - 12) % 24
    real_profile = r.groupby("sequence_hour")["carbon_intensity"].mean()
    fake_profile = f[hour_cols].mean(axis=0).to_numpy()

    ax.plot(real_profile.index, real_profile.values, label="Real", marker=".")
    ax.plot(range(24), fake_profile, label="Synthetic", linestyle="--")
    ax.set_title(zone)
    ax.set_xlabel("Hours from noon")
    ax.grid(alpha=0.2)

axes[0].set_ylabel("Carbon intensity (gCO2/kWh)")
axes[0].legend()
fig.suptitle("WGAN-GP: Real vs Synthetic Regional Mean Profiles")
fig.tight_layout()
fig.savefig(WGAN_OUT / "regional_real_vs_synthetic_profiles.png", dpi=180)
plt.close(fig)

# ---------------- WGAN-GP: REGIONAL DISTRIBUTION COMPARISON ----------------
fig, axes = plt.subplots(1, 5, figsize=(19, 4), sharey=True)

for ax, zone in zip(axes, zones):
    r = real.loc[real["zone"] == zone, "carbon_intensity"].dropna()
    f = fake.loc[fake["region"] == zone, hour_cols].to_numpy().ravel()
    ax.hist(r, bins=35, density=True, alpha=0.5, label="Real")
    ax.hist(f, bins=35, density=True, alpha=0.5, label="Synthetic")
    ax.set_title(zone)
    ax.set_xlabel("gCO2/kWh")
    ax.grid(alpha=0.2)

axes[0].set_ylabel("Density")
axes[0].legend()
fig.suptitle("WGAN-GP: Regional Carbon-Intensity Distributions")
fig.tight_layout()
fig.savefig(WGAN_OUT / "regional_real_vs_synthetic_distributions.png", dpi=180)
plt.close(fig)

print("Plots created:")
for path in sorted(OUT.rglob("*.png")):
    print(path.relative_to(ROOT))
