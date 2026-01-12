# decision_engine/engine.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np

from .config import ModelPaths, DecisionThresholds


def _unwrap_estimator(obj):
    """
    Some joblib files may store a dict like {"model": estimator, ...}.
    This helper extracts the first sklearn-like estimator it can find.
    """
    if isinstance(obj, dict):
        for k in ("model", "estimator", "clf", "classifier", "pipeline"):
            if k in obj and hasattr(obj[k], "predict"):
                return obj[k]
        for v in obj.values():
            if hasattr(v, "predict"):
                return v
    return obj


@dataclass
class Decision:
    action: str
    allowed: bool
    reason: str
    probs_m15: Dict[str, float]
    probs_h1: Dict[str, float]
    meta: Optional[Dict[str, Any]] = None

    @property
    def probs(self) -> Dict[str, Dict[str, float]]:
        """
        Backward compatibility for older scripts expecting:
          d.probs["m15"], d.probs["h1"]
        """
        return {"m15": self.probs_m15, "h1": self.probs_h1}


def _prob_dict(p012: np.ndarray) -> Dict[str, float]:
    # class index: 0=down, 1=flat, 2=up
    return {"down": float(p012[0]), "flat": float(p012[1]), "up": float(p012[2])}


def _argmax_class(p012: np.ndarray) -> int:
    return int(np.argmax(p012))


def _top2_margin(p012: np.ndarray) -> float:
    s = np.sort(p012)
    return float(s[-1] - s[-2])


class DecisionEngine:
    """
    Minimal/safe engine:
    - Accepts ModelPaths with indicator_m15/indicator_h1 (and other common names)
    - Optional temperature scaling if a temp .npy exists
    - Simple gating/threshold logic compatible with your scripts
    """

    def __init__(self, paths: ModelPaths, thr: DecisionThresholds):
        self.paths = paths
        self.thr = thr

        m15_path, h1_path = self._resolve_paths(paths)

        self.model_m15 = _unwrap_estimator(joblib.load(m15_path))
        self.model_h1 = _unwrap_estimator(joblib.load(h1_path))

        self._reorder_m15 = self._build_reorder(self.model_m15)
        self._reorder_h1 = self._build_reorder(self.model_h1)

        self._temp_m15 = self._try_load_temp("m15")
        self._temp_h1 = self._try_load_temp("h1")

    # ---------- path handling ----------

    @staticmethod
    def _resolve_paths(paths: ModelPaths) -> Tuple[str, str]:
        candidates_m15 = ["m15", "model_m15", "indicator_m15", "indicator_m15_path", "path_m15"]
        candidates_h1 = ["h1", "model_h1", "indicator_h1", "indicator_h1_path", "path_h1"]

        m15_path = None
        for k in candidates_m15:
            if hasattr(paths, k):
                v = getattr(paths, k)
                if isinstance(v, str) and v.strip():
                    m15_path = v
                    break

        h1_path = None
        for k in candidates_h1:
            if hasattr(paths, k):
                v = getattr(paths, k)
                if isinstance(v, str) and v.strip():
                    h1_path = v
                    break

        if not m15_path or not h1_path:
            raise ValueError(
                "ModelPaths must provide m15/h1 paths. Supported attrs: "
                "m15/model_m15/indicator_m15/indicator_m15_path and "
                "h1/model_h1/indicator_h1/indicator_h1_path."
            )

        if not os.path.exists(m15_path):
            raise FileNotFoundError(f"Missing M15 model file: {m15_path}")
        if not os.path.exists(h1_path):
            raise FileNotFoundError(f"Missing H1 model file: {h1_path}")

        return m15_path, h1_path

    def _try_load_temp(self, tf: str) -> Optional[float]:
        """
        Loads pooled temperature calibration (if present):
          models/indicator_behavior/pooled_calibration/{tf}_h{H}_th{TH}_temp.npy
        """
        if tf == "m15":
            h, th = 10, 0.0006
        elif tf == "h1":
            h, th = 10, 0.0024
        else:
            return None

        p = os.path.join(
            "models",
            "indicator_behavior",
            "pooled_calibration",
            f"{tf}_h{h}_th{th}_temp.npy",
        )

        if not os.path.exists(p):
            return None

        try:
            t = float(np.load(p).reshape(-1)[0])
            if not np.isfinite(t) or t <= 0:
                return None
            return t
        except Exception:
            return None

    # ---------- probability helpers ----------

    @staticmethod
    def _build_reorder(model) -> np.ndarray:
        """
        Map model.classes_ to our [0,1,2] order.
        If missing, assume already [0,1,2].
        """
        cls = getattr(model, "classes_", None)
        if cls is None:
            return np.array([0, 1, 2], dtype=int)

        cls = np.array(cls, dtype=int).tolist()
        idx = []
        for c in [0, 1, 2]:
            idx.append(cls.index(c) if c in cls else -1)
        return np.array(idx, dtype=int)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - np.max(z)
        e = np.exp(z)
        s = e.sum()
        if s <= 0 or not np.isfinite(s):
            return np.array([1 / len(z)] * len(z), dtype=float)
        return e / s

    def _predict_proba_012(
        self,
        model,
        reorder: np.ndarray,
        x: np.ndarray,
        temp: Optional[float],
    ) -> np.ndarray:
        """
        Predict p(class) and return in fixed [down, flat, up] order.
        Uses predict_proba if available; optionally applies temperature scaling
        if decision_function exists.
        """
        model = _unwrap_estimator(model)
        x2 = np.asarray(x, dtype=float).reshape(1, -1)

        # base proba
        if hasattr(model, "predict_proba"):
            p = np.asarray(model.predict_proba(x2)[0], dtype=float)
        else:
            pred = int(model.predict(x2)[0])
            p = np.zeros(3, dtype=float)
            if pred in (0, 1, 2):
                p[pred] = 1.0

        # reorder into [0,1,2]
        out = np.zeros(3, dtype=float)
        for out_i, src_i in enumerate(reorder):
            if 0 <= src_i < len(p):
                out[out_i] = float(p[src_i])

        # optional temperature scaling (best effort)
        if temp is not None and hasattr(model, "decision_function"):
            try:
                logits = np.asarray(model.decision_function(x2), dtype=float).reshape(-1)
                if logits.size == len(p) and np.all(np.isfinite(logits)):
                    logits = logits / float(temp)
                    p2 = self._softmax(logits)

                    out2 = np.zeros(3, dtype=float)
                    for out_i, src_i in enumerate(reorder):
                        if 0 <= src_i < len(p2):
                            out2[out_i] = float(p2[src_i])
                    out = out2
            except Exception:
                pass

        # renormalize
        s = out.sum()
        if s > 0 and np.isfinite(s):
            out = out / s
        else:
            out = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)

        return out

    # ---------- decision logic ----------

    def decide(
        self,
        x_m15: np.ndarray,
        x_h1: np.ndarray,
        *,
        symbol: str = "",
        ts: Any = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Decision:
        p_m15 = self._predict_proba_012(self.model_m15, self._reorder_m15, x_m15, self._temp_m15)
        p_h1 = self._predict_proba_012(self.model_h1, self._reorder_h1, x_h1, self._temp_h1)

        m15 = _prob_dict(p_m15)
        h1 = _prob_dict(p_h1)

        # --- H1 flat gate (CONFIGURABLE) ---
        # default 0.99 so it doesn't block everything when H1 is mostly "flat"
        h1_flat_block = getattr(self.thr, "h1_flat_block", 0.99)
        if h1_flat_block and float(h1_flat_block) > 0:
            if h1["flat"] >= float(h1_flat_block):
                return Decision(
                    action="BLOCK",
                    allowed=False,
                    reason=f"H1 flat gate: p_flat={h1['flat']:.3f} >= {float(h1_flat_block):.2f}",
                    probs_m15=m15,
                    probs_h1=h1,
                    meta=extra_meta,
                )

        # --- optional ATR percentile floor (if provided by caller) ---
        if extra_meta and "h1_atr_percentile" in extra_meta:
            q = float(extra_meta["h1_atr_percentile"])
            if q < float(self.thr.h1_atr_percentile_floor):
                return Decision(
                    action="BLOCK",
                    allowed=False,
                    reason=f"H1 vol gate: atr_q={q:.3f} < {self.thr.h1_atr_percentile_floor:.2f}",
                    probs_m15=m15,
                    probs_h1=h1,
                    meta=extra_meta,
                )

        # --- M15 flat block (optional) ---
        if p_m15[1] >= float(self.thr.m15_flat_block):
            if (not self.thr.m15_flat_must_not_be_top) or (_argmax_class(p_m15) == 1):
                return Decision(
                    action="NO_TRADE",
                    allowed=False,
                    reason=f"M15 flat block: p_flat={p_m15[1]:.3f} >= {self.thr.m15_flat_block:.2f}",
                    probs_m15=m15,
                    probs_h1=h1,
                    meta=extra_meta,
                )

        # --- confidence/margin gate ---
        margin = _top2_margin(p_m15)
        if margin < float(self.thr.min_class_margin):
            return Decision(
                action="NO_TRADE",
                allowed=False,
                reason=f"Low margin: {margin:.4f} < {self.thr.min_class_margin:.4f}",
                probs_m15=m15,
                probs_h1=h1,
                meta=extra_meta,
            )

        # --- directional decision using diff thresholds ---
        diff_up = float(p_m15[2] - p_m15[0])
        diff_down = float(p_m15[0] - p_m15[2])

        if diff_up >= float(self.thr.m15_diff_long):
            return Decision(
                action="LONG",
                allowed=True,
                reason=f"LONG: diff_up={diff_up:.4f} >= {self.thr.m15_diff_long:.4f}",
                probs_m15=m15,
                probs_h1=h1,
                meta=extra_meta,
            )

        if diff_down >= float(self.thr.m15_diff_short):
            return Decision(
                action="SHORT",
                allowed=True,
                reason=f"SHORT: diff_down={diff_down:.4f} >= {self.thr.m15_diff_short:.4f}",
                probs_m15=m15,
                probs_h1=h1,
                meta=extra_meta,
            )

        return Decision(
            action="NO_TRADE",
            allowed=False,
            reason=f"No edge: diff_up={diff_up:.4f}, diff_down={diff_down:.4f}",
            probs_m15=m15,
            probs_h1=h1,
            meta=extra_meta,
        )
