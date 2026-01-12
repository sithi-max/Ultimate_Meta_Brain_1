import os
import pandas as pd

SYMBOLS = ["EURUSD","GBPUSD","USDJPY","USDCHF","AUDUSD","NZDUSD","USDCAD","USDSEK"]

BASE = os.path.join("data", "history")

# common header variants -> normalized
MAPS = [
    {"Time":"time","time":"time","datetime":"time","Date":"time","DATE":"time","Timestamp":"time","timestamp":"time"},
    {"Open":"open","OPEN":"open","open":"open","o":"open","bid_open":"open","ask_open":"open"},
    {"High":"high","HIGH":"high","high":"high","h":"high","bid_high":"high","ask_high":"high"},
    {"Low":"low","LOW":"low","low":"low","l":"low","bid_low":"low","ask_low":"low"},
    {"Close":"close","CLOSE":"close","close":"close","c":"close","bid_close":"close","ask_close":"close"},
    {"Volume":"volume","VOLUME":"volume","volume":"volume","tick_volume":"volume","vol":"volume"},
]

def normalize_columns(cols):
    out = {}
    for col in cols:
        new = col
        for m in MAPS:
            if col in m:
                new = m[col]
                break
        out[col] = new
    return out

def fix_one(symbol):
    path = os.path.join(BASE, symbol, "m1", f"{symbol}_m1.csv")
    if not os.path.exists(path):
        print(f"[fix] Missing: {path}")
        return

    df = pd.read_csv(path)

    # strip spaces
    df.columns = [c.strip() for c in df.columns]

    # rename
    df = df.rename(columns=normalize_columns(df.columns))

    # if time column still missing, try first column as time
    if "time" not in df.columns:
        df = df.rename(columns={df.columns[0]: "time"})

    # keep only useful columns if extras exist
    keep = [c for c in ["time","open","high","low","close","volume"] if c in df.columns]
    df = df[keep]

    # make sure time parses
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])

    missing = {"open","high","low","close"} - set(df.columns)
    if missing:
        raise ValueError(f"{symbol} still missing columns after rename: {missing}. Columns now: {list(df.columns)}")

    # sort + drop duplicates
    df = df.sort_values("time").drop_duplicates("time")

    df.to_csv(path, index=False)
    print(f"[fix] OK: {symbol} -> {path} | cols={list(df.columns)} rows={len(df)}")

def main():
    for s in SYMBOLS:
        try:
            fix_one(s)
        except Exception as e:
            print(f"[fix] ERROR {s}: {e}")

if __name__ == "__main__":
    main()
