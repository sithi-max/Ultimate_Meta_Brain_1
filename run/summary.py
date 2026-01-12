import pandas as pd

def main():
    df = pd.read_csv("journal/events.csv")
    if df.empty:
        print("No events yet.")
        return

    # Basic counts
    print("\n=== EVENTS ===")
    print(df["event_type"].value_counts())

    # Trades opened
    opened = df[df["event_type"] == "OPENED"].copy()
    print("\n=== OPENED TRADES ===")
    print("count:", len(opened))

    blocked = df[df["event_type"] == "BLOCKED"]
    print("\n=== TOP BLOCK REASONS ===")
    print(blocked["reason"].value_counts().head(10))

    print("\nDone.")

if __name__ == "__main__":
    main()
