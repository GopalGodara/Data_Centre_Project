import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class CarbonRoutingEnv(gym.Env):
    """
    RL Environment for Carbon-Aware Pod Routing.
    State: [c_green, c_brown, fc_green, fc_brown, queue_norm, pod_class]
    Actions: 0=Green, 1=Brown, 2=Defer
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, csv_path="data/india_regional_actual.csv", green_zone="IN-KA", brown_zone="IN-MH"):
        super().__init__()
        
        # Load real Indian regional data
        try:
            self.df = pd.read_csv(csv_path)
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        except FileNotFoundError:
            raise ValueError(f"Data file not found: {csv_path}. Ensure Anushka has uploaded it.")
            
        # Filter zones dynamically based on column names or 'zone' column
        if 'zone' in self.df.columns:
            self.green_data = self.df[self.df['zone'].str.contains(green_zone, case=False)].sort_values('timestamp')
            self.brown_data = self.df[self.df['zone'].str.contains(brown_zone, case=False)].sort_values('timestamp')
        else:
            # Fallback for wide-format CSVs (if needed later)
            self.green_data = self.df[['timestamp', green_zone]].rename(columns={green_zone: 'ci'})
            self.brown_data = self.df[['timestamp', brown_zone]].rename(columns={brown_zone: 'ci'})
            
        # Align timestamps for paired lookup
        merged = pd.merge(self.green_data, self.brown_data, on='timestamp', suffixes=('_g', '_b'))
        self.merged_df = merged.dropna(subset=['ci_g', 'ci_b']).reset_index(drop=True)
        
        if len(self.merged_df) < 24:
            raise ValueError("Insufficient aligned data points (<24 hours). Check zone names.")

        # Spaces
        self.observation_space = spaces.Box(low=0, high=1, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)
        
        self.current_idx = 0
        self.episode_steps = 0
        self.max_steps_per_episode = 24 # One day simulation

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Random start index ensuring we have room for forecast lookahead (+1 hour)
        max_start = len(self.merged_df) - 2 
        self.current_idx = np.random.randint(0, max_start) if max_start > 0 else 0
        self.episode_steps = 0
        return self._get_state(), {}

    def _get_state(self):
        row_curr = self.merged_df.iloc[self.current_idx]
        row_next = self.merged_df.iloc[min(self.current_idx + 1, len(self.merged_df)-1)]
        
        # Normalize carbon intensity (assume max ~800 gCO2/kWh for India grid safety margin)
        norm_factor = 800.0
        c_g = float(row_curr['ci_g']) / norm_factor
        c_b = float(row_curr['ci_b']) / norm_factor
        fc_g = float(row_next['ci_g']) / norm_factor
        fc_b = float(row_next['ci_b']) / norm_factor
        
        # Simulated workload features (randomized per step for variety during training)
        queue_len = np.random.uniform(0, 1)      
        pod_class = np.random.choice([0.0, 1.0]) # 0=Latency-Sensitive, 1=Batch
        
        return np.array([c_g, c_b, fc_g, fc_b, queue_len, pod_class], dtype=np.float32)

    def step(self, action):
        state = self._get_state()
        c_g, c_b, _, _, _, cls = state
        
        reward = 0.0
        terminated = False
        
        if action == 0:   # Route Green
            reward = -c_g  
        elif action == 1: # Route Brown
            reward = -c_b
        elif action == 2: # Defer
            if cls == 1.0: # Batch job -> OK to defer
                reward = -0.5 * min(c_g, c_b) # Small penalty for waiting
            else:          # Latency-sensitive -> BAD to defer
                reward = -10.0                 # Heavy penalty
                
        self.current_idx += 1
        self.episode_steps += 1
        
        # Episode ends after 24 steps (simulating one day) or end of data
        truncated = self.episode_steps >= self.max_steps_per_episode
        if self.current_idx >= len(self.merged_df) - 1:
            terminated = True
            
        info = {"action": int(action), "step_in_ep": self.episode_steps}
        
        return self._get_state(), reward, terminated, truncated, info

    def render(self, mode='human'):
        pass