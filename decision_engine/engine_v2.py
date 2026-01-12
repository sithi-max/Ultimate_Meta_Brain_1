from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np


def _unwrap_estimator(obj):
    if isinstance(obj, dict):
        for k in ("model", "estimator", "clf", "classifier", "pipeline"):
            if k in obj and hasattr(obj[k], "predict"):
                return obj[k]
        for v in obj.values():
            if hasattr(v, "predict"):
                return v
    return obj


def _prob_dict(p012: np.ndarray) -> Dict[str, float]:
    return {"down": float(p012[0]), "flat": float(p012[1]), "up": float(p012[2])}


def _top2_margin(p012: np.ndarray) -> float:
    s = np.sort(p012)
    return float(s[-1] - s[-2])


def _safe_normalize(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 0.0, np.inf)
    s = float(p.sum())
    if s > 0 and np.isfinite(s):
        return p / s
    return np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)


@dataclass
class Decision:
    action: str
    allowed: bool
    reason: str
    scores: Dict[str, float]
    probs: Dict[str, Dict[str, float]]
    meta: Optional[Dict[str, Any]] = None


class DecisionEngineV2:
    """
    Multi-TF decision engine:

      M15 = main setup + direction
      H1  = permission/regime confirmation
      H4  = macro regime
      D1  = slow bias
      M5/M1 = timing + micro veto/confirmation

    Improvements in this version:
      - Much less over-blocking from H1 opposite veto
      - Soft-gate need_gap dynamically reduced when M15 strength is high
      - Keeps protection only for extreme H1 opposite confidence
    """

    def __init__(
        self,
        *,
        model_paths: Dict[str, str],

        # weights
        w_m15: float = 2.0,
        w_h1: float = 0.9,
        w_h4: float = 0.7,
        w_d1: float = 0.5,
        w_m5: float = 0.5,
        w_m1: float = 0.25,

        # entry gating
        min_gap: float = 0.30,
        min_m15_margin: float = 0.02,
        m15_edge_min: float = 0.15,

        # H1 flat gate
        h1_flat_block: float = 0.95,

        # micro veto behavior
        micro_flat_veto: float = 0.93,
        micro_opp_veto: float = 0.70,

        # macro bias conflict
        bias_strong: float = 0.70,

        # IMPORTANT CHANGE: make H1 opposite veto stricter (less blocking)
        h1_opp_veto: float = 0.995,

        # allow strong M15 to override more often
        m15_override: float = 0.60,

        # H1 opposite soft gating
        h1_opp_soft: bool = True,
        h1_opp_gap_mult: float = 1.8,
        h1_opp_gap_min: float = 0.60,

        # new: extreme opposite threshold (hard protection)
        h1_opp_extreme: float = 0.998,

        # temperature calibration folder
        temp_dir: str = os.path.join("models", "indicator_behavior", "pooled_calibration"),
    ):
        self.model_paths = model_paths
        self.temp_dir = temp_dir

        self.w_m15 = float(w_m15)
        self.w_h1 = float(w_h1)
        self.w_h4 = float(w_h4)
        self.w_d1 = float(w_d1)
        self.w_m5 = float(w_m5)
        self.w_m1 = float(w_m1)

        self.min_gap = float(min_gap)
        self.min_m15_margin = float(min_m15_margin)
        self.m15_edge_min = float(m15_edge_min)

        self.h1_flat_block = float(h1_flat_block)
        self.micro_flat_veto = float(micro_flat_veto)
        self.micro_opp_veto = float(micro_opp_veto)

        self.bias_strong = float(bias_strong)
        self.h1_opp_veto = float(h1_opp_veto)
        self.m15_override = float(m15_override)

        self.h1_opp_soft = bool(h1_opp_soft)
        self.h1_opp_gap_mult = float(h1_opp_gap_mult)
        self.h1_opp_gap_min = float(h1_opp_gap_min)

        self.h1_opp_extreme = float(h1_opp_extreme)

        # load models
        self.models: Dict[str, Any] = {}
        self.reorder: Dict[str, np.ndarray] = {}
        self.temp: Dict[str, Optional[float]] = {}

        for tf, path in self.model_paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing model for {tf}: {path}")
            obj = joblib.load(path)
            est = _unwrap_estimator(obj)
            self.models[tf] = est
            self.reorder[tf] = self._build_reorder(est)
            self.temp[tf] = self._try_load_temp(tf)

    def _try_load_temp(self, tf: str) -> Optional[float]:
        if tf in ("m1", "m5", "m15", "m30"):
            h, th = 10, 0.0006
        elif tf in ("h1", "h4", "d1"):
            h, th = 10, 0.0024
        elif tf in ("w1", "mn1"):
            h, th = 6, 0.0024
        else:
            return None

        fname = f"{tf}_h{h}_th{th}_temp.npy"
        p = os.path.join(self.temp_dir, fname)
        if not os.path.exists(p):
            return None

        try:
            t = float(np.load(p).reshape(-1)[0])
            if not np.isfinite(t) or t <= 0:
                return None
            return t
        except Exception:
            return None

    @staticmethod
    def _build_reorder(model) -> np.ndarray:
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
        s = float(e.sum())
        if s <= 0 or not np.isfinite(s):
            return np.array([1 / len(z)] * len(z), dtype=float)
        return e / s

    @staticmethod
    def _temp_scale_probs(p: np.ndarray, temp: float) -> np.ndarray:
        p = _safe_normalize(p)
        if temp is None:
            return p
        t = float(temp)
        if not np.isfinite(t) or t <= 0:
            return p
        q = np.power(np.clip(p, 1e-12, 1.0), 1.0 / t)
        return _safe_normalize(q)

    def _predict_proba_012(self, tf: str, x: np.ndarray) -> np.ndarray:
        model = self.models[tf]
        reorder = self.reorder[tf]
        temp = self.temp.get(tf, None)

        x2 = np.asarray(x, dtype=float).reshape(1, -1)

        if hasattr(model, "predict_proba"):
            raw = np.asarray(model.predict_proba(x2)[0], dtype=float)
        else:
            pred = int(model.predict(x2)[0])
            raw = np.zeros(3, dtype=float)
            if pred in (0, 1, 2):
                raw[pred] = 1.0

        out = np.zeros(3, dtype=float)
        for out_i, src_i in enumerate(reorder):
            if 0 <= src_i < len(raw):
                out[out_i] = float(raw[src_i])

        out = _safe_normalize(out)

        if temp is not None:
            if hasattr(model, "decision_function"):
                try:
                    logits = np.asarray(model.decision_function(x2), dtype=float).reshape(-1)
                    if logits.size == len(raw) and np.all(np.isfinite(logits)):
                        logits = logits / float(temp)
                        p2 = self._softmax(logits)
                        out2 = np.zeros(3, dtype=float)
                        for out_i, src_i in enumerate(reorder):
                            if 0 <= src_i < len(p2):
                                out2[out_i] = float(p2[src_i])
                        out = _safe_normalize(out2)
                    else:
                        out = self._temp_scale_probs(out, float(temp))
                except Exception:
                    out = self._temp_scale_probs(out, float(temp))
            else:
                out = self._temp_scale_probs(out, float(temp))

        return out

    @staticmethod
    def _dir_scores(p012: np.ndarray) -> Tuple[float, float]:
        up = float(p012[2])
        dn = float(p012[0])
        return (up - dn), (dn - up)

    def _micro_opposite_veto(self, probs_tf: Dict[str, float], direction: str) -> Optional[str]:
        if direction == "LONG" and probs_tf["down"] >= self.micro_opp_veto:
            return f"micro veto: opp_down={probs_tf['down']:.3f} >= {self.micro_opp_veto:.2f}"
        if direction == "SHORT" and probs_tf["up"] >= self.micro_opp_veto:
            return f"micro veto: opp_up={probs_tf['up']:.3f} >= {self.micro_opp_veto:.2f}"
        return None

    @staticmethod
    def _strong_dir(probs: Dict[str, float], strong: float) -> Optional[str]:
        if probs.get("up", 0.0) >= strong:
            return "LONG"
        if probs.get("down", 0.0) >= strong:
            return "SHORT"
        return None

    def _dynamic_need_gap(self, *, base_need: float, m15_strength: float) -> float:
        """
        If M15 is strong, reduce the required gap so we don't over-block good moves.
        - At/under override: keep base_need
        - Above override: reduce down to ~65% of base_need
        """
        ms = float(m15_strength)
        if ms <= self.m15_override:
            return float(base_need)

        # strength in [override..1] -> factor in [1..0.65]
        t = (ms - self.m15_override) / max(1e-9, (1.0 - self.m15_override))
        t = max(0.0, min(1.0, t))
        factor = 1.0 - 0.35 * t
        return float(base_need) * float(factor)

    def decide(
        self,
        *,
        x_by_tf: Dict[str, np.ndarray],
        symbol: str = "",
        ts: Any = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Decision:
        probs: Dict[str, Dict[str, float]] = {}
        meta = dict(extra_meta or {})
        meta["symbol"] = symbol
        meta["ts"] = ts

        for must in ("m15", "h1"):
            if must not in x_by_tf:
                meta["tfs_used"] = sorted(list(x_by_tf.keys()))
                return Decision(
                    action="NO_TRADE",
                    allowed=False,
                    reason=f"Missing features for {must}",
                    scores={"long": 0.0, "short": 0.0, "gap": 0.0},
                    probs=probs,
                    meta=meta,
                )

        p012: Dict[str, np.ndarray] = {}
        for tf, x in x_by_tf.items():
            if tf in self.models:
                p = self._predict_proba_012(tf, x)
                p012[tf] = p
                probs[tf] = _prob_dict(p)

        meta["tfs_used"] = sorted(list(p012.keys()))

        # H1 flat block
        if "h1" in probs and probs["h1"]["flat"] >= self.h1_flat_block:
            meta["contrib"] = {}
            return Decision(
                action="NO_TRADE",
                allowed=False,
                reason=f"NO_TRADE (h1) flat block: flat={probs['h1']['flat']:.3f} >= {self.h1_flat_block:.2f}",
                scores={"long": 0.0, "short": 0.0, "gap": 0.0},
                probs=probs,
                meta=meta,
            )

        # M15 gates
        p_m15 = p012["m15"]
        m15_margin = _top2_margin(p_m15)
        if m15_margin < self.min_m15_margin:
            meta["contrib"] = {}
            return Decision(
                action="NO_TRADE",
                allowed=False,
                reason=f"NO_TRADE (m15) low margin: {m15_margin:.4f} < {self.min_m15_margin:.4f}",
                scores={"long": 0.0, "short": 0.0, "gap": 0.0},
                probs=probs,
                meta=meta,
            )

        m15_dir_edge = abs(probs["m15"]["up"] - probs["m15"]["down"])
        if m15_dir_edge < self.m15_edge_min:
            meta["contrib"] = {}
            return Decision(
                action="NO_TRADE",
                allowed=False,
                reason=f"NO_TRADE (m15) weak directional edge: |up-down|={m15_dir_edge:.3f} < {self.m15_edge_min:.2f}",
                scores={"long": 0.0, "short": 0.0, "gap": 0.0},
                probs=probs,
                meta=meta,
            )

        # ----- weighted scoring + contribution breakdown -----
        contrib: Dict[str, Dict[str, float]] = {}
        score_long = 0.0
        score_short = 0.0

        def add_tf(tf: str, w: float):
            nonlocal score_long, score_short
            if tf not in p012:
                return
            dl, ds = self._dir_scores(p012[tf])
            cl = float(w * dl)
            cs = float(w * ds)
            score_long += cl
            score_short += cs
            contrib[tf] = {"w": float(w), "long": cl, "short": cs}

        add_tf("m15", self.w_m15)
        add_tf("h1", self.w_h1)
        add_tf("h4", self.w_h4)
        add_tf("d1", self.w_d1)
        add_tf("m5", self.w_m5)
        add_tf("m1", self.w_m1)

        gap = float(abs(score_long - score_short))

        if score_long > score_short:
            action = "LONG"
        elif score_short > score_long:
            action = "SHORT"
        else:
            action = "NO_TRADE"

        scores = {"long": float(score_long), "short": float(score_short), "gap": float(gap)}
        meta["contrib"] = contrib

        if action == "NO_TRADE" or gap < self.min_gap:
            return Decision(
                action="NO_TRADE",
                allowed=False,
                reason=f"NO_TRADE score gap: {gap:.3f} < {self.min_gap:.2f} | tfs={meta['tfs_used']}",
                scores=scores,
                probs=probs,
                meta=meta,
            )

        # ----- Macro bias conflict (D1+H4 agree strongly) -----
        bias = None
        if "d1" in probs and "h4" in probs:
            d1_dir = self._strong_dir(probs["d1"], self.bias_strong)
            h4_dir = self._strong_dir(probs["h4"], self.bias_strong)
            if d1_dir is not None and h4_dir is not None and d1_dir == h4_dir:
                bias = d1_dir

        if bias is not None and action != bias:
            m15_strength = probs["m15"]["up"] if action == "LONG" else probs["m15"]["down"]
            if m15_strength < self.m15_override:
                return Decision(
                    action="NO_TRADE",
                    allowed=False,
                    reason=f"NO_TRADE bias conflict: bias={bias} vs action={action} | m15_strength={m15_strength:.3f} < {self.m15_override:.2f}",
                    scores=scores,
                    probs=probs,
                    meta=meta,
                )

        # ----- H1 strong opposite handling (soft or hard) -----
        if "h1" in probs:
            if action == "LONG":
                opp_conf = probs["h1"]["down"]
                m15_strength = probs["m15"]["up"]

                # Extreme protection: if H1 is almost certain opposite AND M15 isn't extremely strong -> block
                if opp_conf >= self.h1_opp_extreme and m15_strength < (self.m15_override + 0.10):
                    return Decision(
                        action="NO_TRADE",
                        allowed=False,
                        reason=f"NO_TRADE (h1) extreme opp: h1_down={opp_conf:.3f} >= {self.h1_opp_extreme:.3f}",
                        scores=scores,
                        probs=probs,
                        meta=meta,
                    )

                if opp_conf >= self.h1_opp_veto and m15_strength < self.m15_override:
                    if self.h1_opp_soft:
                        base_need = max(self.h1_opp_gap_min, self.min_gap * self.h1_opp_gap_mult)
                        need = self._dynamic_need_gap(base_need=base_need, m15_strength=m15_strength)
                        if gap < need:
                            return Decision(
                                action="NO_TRADE",
                                allowed=False,
                                reason=f"NO_TRADE (h1) opp soft-gate: h1_down={opp_conf:.3f} >= {self.h1_opp_veto:.3f} -> need_gap={need:.2f}, got={gap:.3f}",
                                scores=scores,
                                probs=probs,
                                meta=meta,
                            )
                    else:
                        return Decision(
                            action="NO_TRADE",
                            allowed=False,
                            reason=f"NO_TRADE (h1) regime opp veto: h1_down={opp_conf:.3f} >= {self.h1_opp_veto:.3f}",
                            scores=scores,
                            probs=probs,
                            meta=meta,
                        )

            if action == "SHORT":
                opp_conf = probs["h1"]["up"]
                m15_strength = probs["m15"]["down"]

                if opp_conf >= self.h1_opp_extreme and m15_strength < (self.m15_override + 0.10):
                    return Decision(
                        action="NO_TRADE",
                        allowed=False,
                        reason=f"NO_TRADE (h1) extreme opp: h1_up={opp_conf:.3f} >= {self.h1_opp_extreme:.3f}",
                        scores=scores,
                        probs=probs,
                        meta=meta,
                    )

                if opp_conf >= self.h1_opp_veto and m15_strength < self.m15_override:
                    if self.h1_opp_soft:
                        base_need = max(self.h1_opp_gap_min, self.min_gap * self.h1_opp_gap_mult)
                        need = self._dynamic_need_gap(base_need=base_need, m15_strength=m15_strength)
                        if gap < need:
                            return Decision(
                                action="NO_TRADE",
                                allowed=False,
                                reason=f"NO_TRADE (h1) opp soft-gate: h1_up={opp_conf:.3f} >= {self.h1_opp_veto:.3f} -> need_gap={need:.2f}, got={gap:.3f}",
                                scores=scores,
                                probs=probs,
                                meta=meta,
                            )
                    else:
                        return Decision(
                            action="NO_TRADE",
                            allowed=False,
                            reason=f"NO_TRADE (h1) regime opp veto: h1_up={opp_conf:.3f} >= {self.h1_opp_veto:.3f}",
                            scores=scores,
                            probs=probs,
                            meta=meta,
                        )

        # ----- Micro vetoes (m5/m1) -----
        for tf in ("m5", "m1"):
            if tf in probs:
                veto = self._micro_opposite_veto(probs[tf], action)
                if veto is not None:
                    return Decision(
                        action="NO_TRADE",
                        allowed=False,
                        reason=f"NO_TRADE ({tf}) {veto}",
                        scores=scores,
                        probs=probs,
                        meta=meta,
                    )

        if ("m5" in probs) and ("m1" in probs):
            m5_flat = probs["m5"]["flat"]
            m1_flat = probs["m1"]["flat"]
            if (m5_flat >= self.micro_flat_veto) and (m1_flat >= self.micro_flat_veto):
                return Decision(
                    action="NO_TRADE",
                    allowed=False,
                    reason=f"NO_TRADE (micro) both-flat: m5_flat={m5_flat:.3f}, m1_flat={m1_flat:.3f}",
                    scores=scores,
                    probs=probs,
                    meta=meta,
                )

        return Decision(
            action=action,
            allowed=True,
            reason=f"{action} gap={gap:.3f} >= {self.min_gap:.2f} | tfs={meta['tfs_used']}",
            scores=scores,
            probs=probs,
            meta=meta,
        )
