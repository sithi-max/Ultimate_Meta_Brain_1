from __future__ import annotations

import argparse
import json

from umb.registry.registry import ModelRegistry


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate a staged model.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", default="staging", choices=["staging", "production"])
    ap.add_argument("--root", default="data/models")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    registry = ModelRegistry(root=args.root)
    model, metadata = registry.load_model(args.name, stage=args.stage)
    # Stub evaluation: just echo metadata
    print(json.dumps({"metadata": metadata}, indent=2))


if __name__ == "__main__":
    main()
