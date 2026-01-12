from __future__ import annotations

"""
Utilities for sanitizing LightGBM parameter dictionaries.
"""

import logging
from typing import Any, Dict, Mapping, Tuple

_LGBM_ALIAS_MAP = {
    "min_data_in_leaf": "min_child_samples",
    "feature_fraction": "colsample_bytree",
    "bagging_fraction": "subsample",
    "bagging_freq": "subsample_freq",
}

# Log-once cache to avoid repeating the same warning over and over
_LOGGED: set[Tuple[str, ...]] = set()


def sanitize_lgbm_params(params: Mapping[str, Any] | None) -> Dict[str, Any]:
    """
    Drop conflicting LightGBM parameter aliases and prefer canonical names.
    If only an alias is provided, remap it to the canonical key to keep intent.
    Logs a warning once per unique alias-set when any alias is stripped.
    """
    clean: Dict[str, Any] = dict(params or {})
    removed_keys: list[str] = []

    for alias, canonical in _LGBM_ALIAS_MAP.items():
        if alias not in clean:
            continue

        # If canonical missing, keep intent by remapping
        if canonical not in clean:
            clean[canonical] = clean[alias]

        # Drop alias to prevent LightGBM "ignored" warnings
        clean.pop(alias, None)
        removed_keys.append(alias)

    if removed_keys:
        key = tuple(sorted(removed_keys))
        if key not in _LOGGED:
            _LOGGED.add(key)
            logging.getLogger(__name__).warning(
                "Sanitized LightGBM params by dropping aliases in favor of canonical keys: %s",
                list(key),
            )

    return clean
