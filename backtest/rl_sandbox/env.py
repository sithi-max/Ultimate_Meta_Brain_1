from __future__ import annotations

"""
Simple gym-like environment for EURUSD M1 bars.
Action space: {-1, 0, +1} = {short, flat, long}
Observation: last N bars of normalized OHLCV-derived features.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


class PriceEnv:
    def __init__(self, csv_path: Path, window: int = 50, fee_perc: float = 0.00002):
        self.csv_path = csv_path
        self.window = window
        self.fee_perc = fee_perc
        self.data = self._load_data(csv_path)
        self.ptr = window
        self.position = 0  # -1 short, 0 flat, 1 long
        self.last_price = None

    def _load_data(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Data not found at {path}")
        df = pd.read_csv(path, parse_dates=["time"])
        needed = {"open", "high", "low", "close"}
        if not needed.issubset(df.columns):
            raise ValueError("Dataset missing OHLC columns for RL env.")
        df = df.sort_values("time").reset_index(drop=True)
        df["ret"] = df["close"].pct_change().fillna(0.0)
        df["vol"] = df["ret"].rolling(20).std().fillna(0.0)
        return df

    def reset(self) -> np.ndarray:
        self.ptr = self.window
        self.position = 0
        self.last_price = None
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        window_df = self.data.iloc[self.ptr - self.window : self.ptr]
        feats = window_df[["ret", "vol"]].values
        return feats.astype("float32")

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        action: -1, 0, or 1
        """
        if action not in (-1, 0, 1):
            action = 0
        prev_price = float(self.data.loc[self.ptr - 1, "close"])
        self.ptr += 1
        done = self.ptr >= len(self.data)
        current_price = float(self.data.loc[self.ptr - 1, "close"])
        pnl = 0.0

        if self.position != 0:
            direction = self.position
            move = (current_price - prev_price) / prev_price
            pnl = direction * move - self.fee_perc

        # Update position after computing pnl to mimic next-step entry
        self.position = action
        reward = pnl
        obs = self._get_obs()
        info = {"ptr": self.ptr, "position": self.position}
        return obs, reward, done, info


def make_env(csv_path: Path | str, window: int = 50) -> PriceEnv:
    return PriceEnv(Path(csv_path), window=window)
