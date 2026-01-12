from __future__ import annotations

import argparse
import json
from pathlib import Path

from umb.features.common import FEATURE_COLUMNS, FEATURE_VERSION
from umb.registry.registry import ModelRegistry, build_metadata


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Offline training stub.")
    ap.add_argument("--name", required=True, help="Model name")
    ap.add_argument("--version", required=True, help="Semantic version for artifact")
    ap.add_argument("--dataset-version", required=True, help="Dataset version identifier")
    ap.add_argument("--root", default="data/models", help="Registry root")
    ap.add_argument("--pooled", action="store_true", help="Train pooled across symbols with symbol_id feature")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    registry = ModelRegistry(root=args.root)

    # Placeholder model object; replace with actual training pipeline
    model = {"name": args.name, "pooled": args.pooled, "feature_columns": FEATURE_COLUMNS}
    metrics = {"auc": 0.5, "pr_auc": 0.5}
    calibration = {"method": "none"}
    feature_cols = FEATURE_COLUMNS + (["symbol_id"] if args.pooled else [])
    metadata = build_metadata(
        name=args.name,
        version=args.version,
        dataset_version=args.dataset_version,
        metrics=metrics,
        calibration=calibration,
        feature_columns=feature_cols,
    )

    entry = registry.save_model(name=args.name, version=args.version, model=model, metadata=metadata, stage="staging")
    print(json.dumps({"saved": entry.__dict__}, indent=2))


if __name__ == "__main__":
    main()
