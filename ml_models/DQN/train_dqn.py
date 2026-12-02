import sys, os, random
from pathlib import Path
import numpy as np
import torch

# Make project root importable no matter where this is launched from
ROOT = Path(__file__).resolve().parent.parent.parent   # .../Major_Project
sys.path.insert(0, str(ROOT))

from ml_models.dqn.dqn_agent import DQNAgent
from environment.carbon_routing_env import CarbonRoutingEnv


def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    DATA_CSV = ROOT / "data" / "carbon_train_data.csv"     # ← Anushka's real file
    EPISODES = 500
    BATCH_SIZE = 64

    if not DATA_CSV.exists():
        print(f"ERROR: training data not found at {DATA_CSV}")
        print("       Put carbon_train_data.csv under data/ and re-run.")
        return

    print("=" * 60)
    print("Carbon-Aware DQN Training  (auto green/brown from real zones)")
    print("=" * 60)

    env = CarbonRoutingEnv(csv_path=str(DATA_CSV))         # auto-detect zones
    agent = DQNAgent(state_size=6, action_size=3)          # matches env contract

    hist = []
    for ep in range(1, EPISODES + 1):
        s, _ = env.reset()
        total, last_loss = 0.0, None
        while True:
            a = agent.choose_action(s, training=True)
            ns, r, term, trunc, _ = env.step(a)
            done = term or trunc
            agent.remember(s, a, r, ns, done)
            last_loss = agent.train_step()
            s = ns
            total += r
            if done:
                break
        hist.append(total)

        if ep % 10 == 0:
            agent.update_target_network()
        if ep % 50 == 0:
            ls = f"{last_loss:.4f}" if last_loss is not None else "n/a"
            print(f"Ep {ep:>3}/{EPISODES} | AvgReward {np.mean(hist[-50:]):+.3f} "
                  f"| eps {agent.epsilon:.3f} | loss {ls}")

    out_dir = ROOT / "artifacts"
    out_dir.mkdir(exist_ok=True)                          # you already made it; safe no-op
    policy_path = out_dir / "policy.pt"
    agent.save(str(policy_path))

    print("\n" + "=" * 60)
    print("DONE. Policy saved ->", policy_path)
    print(f"Best 50-ep avg reward: {max(np.mean(hist[i:i+50]) for i in range(len(hist)-49)):+.3f}" if len(hist) >= 50 else "")
    print("=" * 60)
    env.close()


if __name__ == "__main__":
    main()