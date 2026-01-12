from __future__ import annotations

"""
Offline RL sandbox trainer.
Tries to use stable-baselines3 DQN; falls back to a no-op if dependencies are missing.
"""

from pathlib import Path
from typing import Any, Tuple

import numpy as np

from backtest.rl_sandbox.env import make_env

try:  # Optional dependencies
    import gym
    from gym import spaces
    from stable_baselines3 import DQN
except Exception:  # pragma: no cover - optional
    gym = None
    spaces = None
    DQN = None

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "history" / "EURUSD" / "EURUSD_M1_dataset_v2.csv"


if gym:

    class RLPriceEnv(gym.Env):
        metadata = {"render.modes": ["human"]}

        def __init__(self, csv_path: Path, window: int = 50):
            super().__init__()
            self.env = make_env(csv_path, window=window)
            self.action_space = spaces.Discrete(3)  # -1,0,1 mapped to {0,1,2}
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(window * 2,), dtype=np.float32)

        def reset(self) -> Tuple[np.ndarray, dict]:
            obs = self.env.reset()
            return obs.flatten(), {}

        def step(self, action_idx: int):
            action = {-1: -1, 0: 0, 1: 1}.get(action_idx - 1, 0)
            obs, reward, done, info = self.env.step(action)
            return obs.flatten(), reward, done, info


def train_dqn(total_timesteps: int = 5_000, window: int = 50) -> None:
    if not DQN or not gym:
        print("stable-baselines3 or gym not installed; skipping RL training.")
        return

    env = RLPriceEnv(DATA_PATH, window=window)
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=10_000,
        batch_size=64,
        gamma=0.99,
        verbose=1,
    )
    model.learn(total_timesteps=total_timesteps)
    out_path = Path(__file__).resolve().parent / "dqn_eurusd.zip"
    model.save(out_path)
    print(f"Saved DQN agent to {out_path}")


if __name__ == "__main__":
    train_dqn()
