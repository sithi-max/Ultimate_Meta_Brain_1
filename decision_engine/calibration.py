from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=1, keepdims=True)

def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    eps = 1e-12
    logits = np.log(np.clip(P, eps, 1.0))
    logits = logits / max(float(T), 1e-6)
    return _softmax(logits)

@dataclass
class TempCalibrator:
    tf: str
    horizon: int
    threshold: float
    base_dir: Path = Path("models/indicator_behavior/pooled_calibration")

    def load_T(self) -> float | None:
        p = self.base_dir / f"{self.tf}_h{self.horizon}_th{self.threshold}_temp.npy"
        if not p.exists():
            return None
        return float(np.load(p)[0])
