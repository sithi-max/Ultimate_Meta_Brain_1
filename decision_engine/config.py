from dataclasses import dataclass

@dataclass(frozen=True)
class DecisionThresholds:
    # M15 relative decision rules (NOT absolute thresholds)
    m15_diff_long: float = 0.015      # require (p_up - p_down) >= this
    m15_diff_short: float = 0.015     # require (p_down - p_up) >= this
    min_class_margin: float = 0.02    # separation between top-2 classes

    # M15 flat blocking
    m15_flat_block: float = 0.36
    m15_flat_must_not_be_top: bool = True  # if flat is argmax => block/no-trade

    # H1 volatility gate is applied in scan/backtest loop (not inside engine)
    h1_atr_percentile_floor: float = 0.60

    # Optional cooldown
    cooldown_bars: int = 0


@dataclass(frozen=True)
class ModelPaths:
    indicator_m15: str
    indicator_h1: str
