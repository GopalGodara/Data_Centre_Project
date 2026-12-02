import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

NORM = 1000.0


class CarbonRoutingEnv(gym.Env):
    """
    CONTRACT §2-compliant Environment.
    State (6): [c_green, c_brown, fc_green, fc_brown, queue_norm, pod_class]
    Actions (3): 0=Route Green, 1=Route Brown, 2=Defer

    CRITICAL: green_zone and brown_zone MUST be provided as LISTS of zone codes.
    There is NO argmin/argmax fallback. If you don't pass them, it crashes.
    This forces the pipeline to use cluster_zones() output exclusively.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, csv_path="data/carbon_train_data.csv",
                 green_zone=None, brown_zone=None, max_steps_per_episode=24):
        super().__init__()

        if not isinstance(green_zone, list) or not isinstance(brown_zone, list):
            raise TypeError(
                f"green_zone and brown_zone must be LISTS of strings. "
                f"Got green={type(green_zone)}, brown={type(brown_zone)}. "
                f"Use output from cluster_zones()."
            )
        if len(green_zone) == 0 or len(brown_zone) == 0:
            raise ValueError("Zone lists cannot be empty.")

        self.max_steps_per_episode = max_steps_per_episode
        self.green_zone = green_zone
        self.brown_zone = brown_zone

        df = pd.read_csv(csv_path)
        needed_cols = {'timestamp', 'zone', 'carbon_intensity'}
        if not needed_cols.issubset(df.columns):
            raise ValueError(f"CSV missing columns. Need {needed_cols}, got {list(df.columns)}")

        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
        df['carbon_intensity'] = pd.to_numeric(df['carbon_intensity'], errors='coerce')
        df = df.dropna(subset=['timestamp', 'carbon_intensity'])
        df = df.drop_duplicates(subset=['zone', 'timestamp'])

        available_zones = set(df['zone'].unique())
        missing_g = [z for z in green_zone if z not in available_zones]
        missing_b = [z for z in brown_zone if z not in available_zones]
        if missing_g or missing_b:
            raise ValueError(f"Zones not found in CSV.\nMissing Green: {missing_g}\nMissing Brown: {missing_b}")

        all_target_zones = list(set(green_zone + brown_zone))
        filtered_df = df[df['zone'].isin(all_target_zones)]

        piv = filtered_df.pivot_table(index='timestamp', columns='zone',
                                      values='carbon_intensity', aggfunc='mean')

        g_cols = [z for z in green_zone if z in piv.columns]
        b_cols = [z for z in brown_zone if z in piv.columns]
        if not g_cols or not b_cols:
            raise ValueError(f"No overlap after filtering. green={g_cols} brown={b_cols} cols={list(piv.columns)}")

        merged = pd.DataFrame({
            'ci_g': piv[g_cols].mean(axis=1),
            'ci_b': piv[b_cols].mean(axis=1)
        }).dropna().sort_index().reset_index()

        if len(merged) < self.max_steps_per_episode + 2:
            raise ValueError(f"Not enough aligned data points ({len(merged)}) for episodes.")

        self.merged = merged
        self.n = len(merged)

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

        self.idx = 0
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        hi = max(0, self.n - self.max_steps_per_episode - 2)
        self.idx = int(self.np_random.integers(0, hi + 1)) if hi > 0 else 0
        self.steps = 0
        return self._state(), {}

    def _state(self):
        row_curr = self.merged.iloc[self.idx]
        next_idx = min(self.idx + 1, self.n - 1)
        row_next = self.merged.iloc[next_idx]

        c_g = float(np.clip(row_curr['ci_g'] / NORM, 0.0, 1.0))
        c_b = float(np.clip(row_curr['ci_b'] / NORM, 0.0, 1.0))
        f_g = float(np.clip(row_next['ci_g'] / NORM, 0.0, 1.0))
        f_b = float(np.clip(row_next['ci_b'] / NORM, 0.0, 1.0))

        q = float(self.np_random.uniform(0.0, 1.0))
        cls = float(self.np_random.integers(0, 2))

        return np.array([c_g, c_b, f_g, f_b, q, cls], dtype=np.float32)

    def step(self, action):
        s = self._state()
        c_g, c_b, _, _, _, cls = s

        reward = 0.0
        if action == 0:
            reward = -c_g
        elif action == 1:
            reward = -c_b
        elif action == 2:
            if cls == 1.0:
                reward = -0.5 * min(c_g, c_b)
            else:
                reward = -10.0

        self.idx += 1
        self.steps += 1

        terminated = self.idx >= self.n - 1
        truncated = self.steps >= self.max_steps_per_episode

        return self._state(), float(reward), terminated, truncated, {'action': int(action)}

    def render(self, mode='human'):
        pass


if __name__ == "__main__":
    print("Testing CarbonRoutingEnv with Contract Zones...")
    try:
        env = CarbonRoutingEnv(
            green_zone=['IN-NE', 'IN-NO', 'IN-SO'],
            brown_zone=['IN-EA', 'IN-WE']
        )
        s, _ = env.reset(seed=42)
        print(f"OK Env Initialized. State shape: {s.shape}")
        print(f"Sample State: {s}")

        ns, r, te, tr, info = env.step(0)
        print(f"OK Step. Action 0 (Green). Reward: {r:.4f}")
        print(f"Next State: {ns}")

        try:
            bad_env = CarbonRoutingEnv(green_zone="IN-NE", brown_zone=["IN-EA"])
        except TypeError as e:
            print(f"OK Correctly rejected non-list input: {e}")

    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()