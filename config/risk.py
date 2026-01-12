# config/risk.py

# --- Existing risk controls (keep as you like) ---
RISK_PER_TRADE = 0.0025      # 0.25%
MAX_DAILY_LOSS = 0.50        # demo: high to avoid stopping early
MAX_WEEKLY_DD = 0.90         # demo: high

MAX_TRADES_PER_DAY = 9999
MAX_TRADES_PER_SYMBOL = 9999

MAX_USD_EXPOSURE = 9999
MAX_OPEN_TRADES_TOTAL = 9999

# --- Anti-overtrade controls ---
COOLDOWN_AFTER_OPEN_MIN = 30

REENTRY_MIN_GAP_ABS = 0.35
REENTRY_GAP_DELTA = 0.10

ENABLE_ONE_TRADE_PER_REGIME = True

# ---------------------------------------------------------
# ✅ Multi-TF Entry Config (NEW)
# ---------------------------------------------------------
# How much each TF influences direction scoring.
# (Higher = more influence)
MTF_WEIGHTS = {
    "m15": 2.0,   # main setup
    "h1":  0.9,   # permission/regime confirmation
    "h4":  0.7,   # macro regime
    "d1":  0.5,   # long bias
    "m5":  0.5,   # timing
    "m1":  0.25,  # execution micro
}

# Minimum score gap to allow a trade
MTF_MIN_GAP = 0.30

# M15 must not be ambiguous:
MTF_MIN_M15_MARGIN = 0.02     # top2 prob margin
MTF_M15_EDGE_MIN = 0.15       # |up-down| must exceed this

# If H1 is too flat, do not trade (chop detector)
MTF_H1_FLAT_BLOCK = 0.95

# Micro vetoes (m1/m5):
MTF_MICRO_FLAT_VETO = 0.93
MTF_MICRO_OPP_VETO = 0.70

# Macro bias: if both D1 + H4 strongly agree, going against them requires strong M15
MTF_BIAS_STRONG = 0.70
MTF_M15_OVERRIDE = 0.60

# H1 strong opposite handling:
# If soft=True => require stronger gap instead of hard veto
MTF_H1_OPP_VETO = 0.97
MTF_H1_OPP_SOFT = True
MTF_H1_OPP_GAP_MULT = 1.8
MTF_H1_OPP_GAP_MIN = 0.60
