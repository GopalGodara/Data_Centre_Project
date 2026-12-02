
import json
import torch
from pathlib import Path

from model import TCNHealthModel

# Project paths
project_dir = Path(__file__).resolve().parent.parent
json_path = project_dir / "data" / "Sample_metrics.json"
model_path = project_dir / "tcn" / "tcn_health_model.pth"

# Load the three test windows
with open(json_path, "r", encoding="utf-8") as file:
    windows = json.load(file)

# Load the trained TCN
model = TCNHealthModel(num_metrics=2)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

print("Testing TCN on teammate's sample metrics...\n")

with torch.no_grad():
    for index, window in enumerate(windows, start=1):
        cpu = window["cpu"]
        ram = window["ram"]

        if len(cpu) != 12 or len(ram) != 12:
            raise ValueError(
                f"Window {index} must contain 12 CPU and 12 RAM values."
            )

        # Shape: batch, metrics, time steps
        sample = torch.tensor(
            [[cpu, ram]],
            dtype=torch.float32
        )

        health_score = model(sample).item()

        print(f"Window {index}: Health score = {health_score:.4f}")

print("\nTesting complete.")
