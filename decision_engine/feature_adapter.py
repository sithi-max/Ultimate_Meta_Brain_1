import numpy as np
import pandas as pd
from typing import List, Tuple

def row_from_df(df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """
    Takes the LAST row from df and returns a (9,) float vector in the exact feature order.
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    x = df.iloc[-1][feature_cols].to_numpy(dtype=float)
    if x.shape[0] != len(feature_cols):
        raise ValueError(f"Feature vector length mismatch: got {x.shape[0]}, expected {len(feature_cols)}")
    return x
