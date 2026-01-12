from __future__ import annotations

import os
from collections import Counter, defaultdict

import pandas as pd


EVENTS = os.path.join("journal", "events.csv")


def main() -> None:
    if not os.path.exists(EVENTS):
        raise SystemExit(f"Missing {EVENTS}. Run live/demo first so it generates.")

    df = pd.read_csv(EVENTS)
    if df.empty:
        print("events.csv is empty")
        return

    # normalize columns that often exist
    et = df.get("event_type", pd.Series([""] * len(df))).astype(str)
    sym = df.get("symbol", pd.Series([""] * len(df))).astype(str)
    reason = df.get("reason", pd.Series([""] * len(df))).astype(str)

    total = len(df)
    skips = (et == "SKIP_TRADE").sum()
    print(f"Total events: {total}")
    print(f"SKIP_TRADE:   {int(skips)} ({(skips/total*100.0):.1f}%)")

    # reasons (top)
    rc = Counter()
    for r in reason[et == "SKIP_TRADE"]:
        r0 = (r or "").split("|")[0].strip()
        rc[r0] += 1

    print("\nTop skip reasons:")
    for k, v in rc.most_common(15):
        print(f"  {v:6d}  {k}")

    # per-symbol skip
    sym_skips = defaultdict(int)
    sym_total = defaultdict(int)
    for s, e in zip(sym, et):
        sym_total[s] += 1
        if e == "SKIP_TRADE":
            sym_skips[s] += 1

    rows = []
    for s in sorted(sym_total.keys()):
        t = sym_total[s]
        sk = sym_skips.get(s, 0)
        rows.append((s, t, sk, sk / max(t, 1)))

    rows.sort(key=lambda x: (-x[3], -x[2]))
    print("\nWorst symbols by skip rate:")
    for s, t, sk, rate in rows[:15]:
        print(f"  {s:10s} total={t:6d} skips={sk:6d} skip_rate={rate*100:6.2f}%")

    print("\nTip: Compare this report before/after tweaks (spread cap, micro rules).")


if __name__ == "__main__":
    main()
