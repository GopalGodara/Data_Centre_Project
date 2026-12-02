import json
import redis
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "carbon_train_data.csv"

GREEN_ZONES = ['IN-NE', 'IN-NO', 'IN-SO']
BROWN_ZONES = ['IN-EA', 'IN-WE']

def seed():
    print("Reading real historical data...")
    df = pd.read_csv(CSV_PATH)
    
    last_ts = df['timestamp'].max()
    latest_data = df[df['timestamp'] == last_ts]
    
    green_ci = latest_data[latest_data['zone'].isin(GREEN_ZONES)]['carbon_intensity'].mean()
    brown_ci = latest_data[latest_data['zone'].isin(BROWN_ZONES)]['carbon_intensity'].mean()
    
    if pd.isna(green_ci): green_ci = 400.0
    if pd.isna(brown_ci): brown_ci = 600.0
    
    print(f"Calculated Real-Time Values:")
    print(f"  Green Cluster Avg CI: {green_ci:.2f} gCO2/kWh")
    print(f"  Brown Cluster Avg CI: {brown_ci:.2f} gCO2/kWh")
    
    r = redis.Redis(host='localhost', port=6379, decode_responses=True)
    
    r.set("ci:now:green", str(round(green_ci, 2)))
    r.set("ci:now:brown", str(round(brown_ci, 2)))
    
    fc_green = [round(green_ci, 2)] * 24
    fc_brown = [round(brown_ci, 2)] * 24
    
    r.set("ci:fc:green", json.dumps(fc_green))
    r.set("ci:fc:brown", json.dumps(fc_brown))
    r.set("cluster:map", json.dumps({"minikube": "green"}))
    
    print("Redis seeded with REAL calculated values.")

if __name__ == "__main__":
    seed()