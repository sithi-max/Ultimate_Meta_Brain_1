import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, Tuple


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "history"
MODELS_DIR = BASE_DIR / "ml_models"
REGISTRY_PATH = MODELS_DIR / "model_registry.json"


def validate_artifacts(symbol: str) -> Tuple[bool, str]:
    """
    Validate tick folder, dataset, registry entry, and model files for the symbol.
    Returns (ok, message). If ok is False, message explains why.
    """
    symbol_lower = symbol.lower()
    tick_dir = DATA_DIR / symbol / "ticks"
    m1_dataset = DATA_DIR / symbol / "m1_dataset.csv"

    if not tick_dir.exists() or not tick_dir.is_dir():
        return False, f"Tick directory not found: {tick_dir}"

    tick_files = glob.glob(str(tick_dir / "*.csv"))
    if not tick_files:
        return False, f"No tick CSV files found in {tick_dir}"

    if not m1_dataset.exists():
        return False, f"M1 dataset missing: {m1_dataset}"

    if not REGISTRY_PATH.exists():
        return False, f"Model registry not found: {REGISTRY_PATH}"

    try:
        with REGISTRY_PATH.open("r", encoding="utf-8") as f:
            registry: Dict[str, Dict[str, str]] = json.load(f) or {}
    except Exception as exc:
        return False, f"Failed to read registry {REGISTRY_PATH}: {exc}"

    if symbol_lower not in registry:
        return False, f"Registry has no entry for symbol '{symbol_lower}'"

    model_entry = registry.get(symbol_lower, {})
    if not isinstance(model_entry, dict) or not model_entry:
        return False, f"Registry entry for '{symbol_lower}' is malformed or empty."

    missing_models = []
    for tf, filename in model_entry.items():
        model_path = MODELS_DIR / filename
        if not model_path.exists():
            missing_models.append((tf, model_path))

    if missing_models:
        detail = "; ".join([f"{tf}:{path}" for tf, path in missing_models])
        return False, f"Missing model files for '{symbol_lower}': {detail}"

    return True, "All artifacts verified."


def delete_tick_files(symbol: str) -> None:
    """
    Delete only CSV files inside the tick directory for the symbol.
    Never deletes folders.
    """
    symbol_lower = symbol.lower()
    tick_dir = DATA_DIR / symbol / "ticks"
    tick_files = glob.glob(str(tick_dir / "*.csv"))

    if not tick_files:
        print(f"No tick files to delete in {tick_dir}.")
        return

    print(f"Found {len(tick_files)} tick file(s) in {tick_dir}.")
    confirm = input("Type YES to permanently delete tick history: ").strip()
    if confirm != "YES":
        print("Confirmation not received. Aborting delete.")
        return

    deleted = 0
    for file_path in tick_files:
        try:
            os.remove(file_path)
            deleted += 1
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Failed to delete {file_path}: {exc}")

    print(f"Tick cleanup complete for {symbol_upper(symbol_lower)}. Deleted {deleted} file(s).")


def symbol_upper(symbol_lower: str) -> str:
    """Helper to present symbol in upper-case without altering logic."""
    return symbol_lower.upper()


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely delete tick CSVs after verifying model artifacts.")
    parser.add_argument("--symbol", required=True, help="Symbol to clean up, e.g., EURUSD")
    args = parser.parse_args()

    symbol_input = args.symbol
    symbol_lower = symbol_input.lower()

    ok, msg = validate_artifacts(symbol_input)
    if not ok:
        print(f"[CLEANUP] Validation failed for {symbol_upper(symbol_lower)}: {msg}")
        print("[CLEANUP] No files were deleted.")
        return

    print(f"[CLEANUP] All model artifacts verified. Ready to delete tick files for {symbol_upper(symbol_lower)}.")
    delete_tick_files(symbol_input)


if __name__ == "__main__":
    main()
