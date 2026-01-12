from __future__ import annotations

import argparse
import json

from umb.registry.registry import ModelRegistry


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="List models in registry.")
    ap.add_argument("--name", help="Optional model name filter")
    ap.add_argument("--stage", choices=["staging", "production"], help="Optional stage filter")
    ap.add_argument("--root", default="data/models")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    registry = ModelRegistry(root=args.root)
    entries = registry.list_models(name=args.name, stage=args.stage)
    print(json.dumps([e.__dict__ for e in entries], indent=2))


if __name__ == "__main__":
    main()
