import json
import time
import statistics
from pathlib import Path
import pandas as pd
import redis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "carbon_train_data.csv"
GREEN = ["IN-NE", "IN-NO", "IN-SO"]
BROWN = ["IN-EA", "IN-WE"]
N = 200


def redis_read(r):
    t0 = time.perf_counter()
    cg = float(r.get("ci:now:green"))
    cb = float(r.get("ci:now:brown"))
    fg = json.loads(r.get("ci:fc:green"))[0]
    fb = json.loads(r.get("ci:fc:brown"))[0]
    return (time.perf_counter() - t0) * 1000.0, (cg, cb, fg, fb)


def default_read(df):
    t0 = time.perf_counter()
    latest = df[df.timestamp == df.timestamp.max()]
    cg = latest[latest.zone.isin(GREEN)].carbon_intensity.mean()
    cb = latest[latest.zone.isin(BROWN)].carbon_intensity.mean()
    return (time.perf_counter() - t0) * 1000.0, (cg, cb)


def main():
    out = ROOT / "artifacts" / "evidence"
    out.mkdir(parents=True, exist_ok=True)
    r = redis.Redis(host="localhost", port=6379, decode_responses=True)
    r.ping()
    df = pd.read_csv(CSV)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    redis_times = []
    default_times = []
    for _ in range(N):
        rt, _ = redis_read(r)
        redis_times.append(rt)
    for _ in range(N):
        dt, _ = default_read(df)
        default_times.append(dt)

    rows = []
    for name, times in [("redis_cache", redis_times), ("recompute_no_cache", default_times)]:
        rows.append((name, statistics.mean(times), statistics.stdev(times), min(times), max(times)))
        print(f"{name}: mean={statistics.mean(times):.3f} ms  std={statistics.stdev(times):.3f}  "
              f"min={min(times):.3f}  max={max(times):.3f}")

    pd.DataFrame(rows, columns=["path", "mean_ms", "std_ms", "min_ms", "max_ms"]).to_csv(
        out / "11_latency_bench.csv", index=False)

    means = [rows[0][1], rows[1][1]]
    stds = [rows[0][2], rows[1][2]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Redis cache read", "Recompute from dataset (no cache)"],
           means, yerr=stds, capsize=6, color=["#2e7d32", "#c62828"])
    ax.set_ylabel("Latency per scheduling read (ms)")
    ax.set_title(f"Carbon-read latency: Redis cache vs uncached recompute (N={N}, local)")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s, f"{m:.2f} ms", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "11_fig_redis_vs_default_latency.png", dpi=150)
    print("saved", out / "11_fig_redis_vs_default_latency.png")


if __name__ == "__main__":
    main()