import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/history/EURUSD/m1/raw")
OUT_FILE = Path("data/history/EURUSD/m1/EURUSD_m1.csv")

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

first = True

for csv in sorted(RAW_DIR.glob("*.csv")):
    print(f"Merging {csv.name}")
    for chunk in pd.read_csv(csv, chunksize=500_000):
        chunk.to_csv(
            OUT_FILE,
            mode="w" if first else "a",
            header=first,
            index=False
        )
        first = False

print("EURUSD merge completed.")
