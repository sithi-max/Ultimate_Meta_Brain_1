from __future__ import annotations

import argparse
import json

from umb.registry.registry import ModelRegistry


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Rollback production model to previous version.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default="data/models")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    registry = ModelRegistry(root=args.root)
    entry = registry.rollback(args.name)
    print(json.dumps({"rolled_back": entry.__dict__}, indent=2))


if __name__ == "__main__":
    main()
