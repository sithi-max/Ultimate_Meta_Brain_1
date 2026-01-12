import os
import pandas as pd
import csv

SYMBOL = "AUDUSD"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "data", "history", SYMBOL, "m1")
TEMP_OUTPUT = os.path.join(BASE_DIR, "data", "history", SYMBOL, f"{SYMBOL}_m1_temp.csv")
FINAL_OUTPUT = os.path.join(BASE_DIR, "data", "history", SYMBOL, f"{SYMBOL}_m1_merged.csv")

CHUNK_SIZE = 200_000   # Adjust if needed for weaker machines


def find_time_column(cols):
    candidates = ["time", "Time", "TIME", "timestamp", "Timestamp", "date", "Date", "DATE", "<TIME>"]
    for col in cols:
        if col.strip() in candidates:
            return col
    return cols[0]  # fallback


def merge_symbol_csv():
    if not os.path.exists(INPUT_DIR):
        raise FileNotFoundError(f"Input folder missing: {INPUT_DIR}")

    files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith(".csv")])

    if not files:
        print("[ERROR] No CSV files found.")
        return

    print(f"[INFO] Found {len(files)} CSV files for {SYMBOL}.")
    print("[INFO] Writing unsorted combined temp file (streaming mode)...")

    # Remove old temp
    if os.path.exists(TEMP_OUTPUT):
        os.remove(TEMP_OUTPUT)

    header_written = False

    for file in files:
        path = os.path.join(INPUT_DIR, file)
        print(f"[INFO] Processing: {file}")

        try:
            for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
                time_col = find_time_column(chunk.columns)
                chunk["time"] = pd.to_datetime(chunk[time_col], errors="coerce")
                chunk = chunk.dropna(subset=["time"])

                # Write chunks directly to temp output
                chunk.to_csv(
                    TEMP_OUTPUT,
                    index=False,
                    header=not header_written,
                    mode="a"
                )
                header_written = True

        except Exception as e:
            print(f"[ERROR] Failed on {file}: {e}")

    print("[INFO] Temp file ready. Now performing sorted merge (external low-RAM mode)...")

    # EXTERNAL SORT (using pandas chunk sort)
    sort_chunks(TEMP_OUTPUT, FINAL_OUTPUT)

    print(f"[SUCCESS] Final merged file saved to: {FINAL_OUTPUT}")


def sort_chunks(input_file, output_file):
    """ Sorts large CSV file by time column with low RAM usage. """

    chunk_iter = pd.read_csv(input_file, chunksize=500_000, parse_dates=["time"])
    sorted_chunks = []

    print("[INFO] Sorting chunks individually...")

    temp_sorted_files = []

    for i, chunk in enumerate(chunk_iter):
        chunk = chunk.sort_values("time")
        temp_path = input_file + f"_chunk_{i}.csv"
        chunk.to_csv(temp_path, index=False)
        temp_sorted_files.append(temp_path)

    print("[INFO] Combining sorted chunks (merge sort)...")

    # Read sorted files in generators
    readers = [pd.read_csv(f, chunksize=50_000, parse_dates=["time"]) for f in temp_sorted_files]

    # Open final output
    with open(output_file, "w", newline="", encoding="utf-8") as out:
        writer = None

        # Multi-way merge
        current_rows = [next(r, None) for r in readers]

        while any(row is not None for row in current_rows):
            # choose smallest time row
            times = [(i, df["time"].iloc[0]) for i, df in enumerate(current_rows) if df is not None]
            i_smallest = min(times, key=lambda x: x[1])[0]

            df = current_rows[i_smallest]

            if writer is None:
                writer = csv.writer(out)
                writer.writerow(df.columns)

            # write row
            writer.writerow(df.iloc[0].values)

            # advance that reader
            df2 = next(readers[i_smallest], None)
            current_rows[i_smallest] = df2

    # cleanup
    for f in temp_sorted_files:
        try:
            os.remove(f)
        except:
            pass

    print("[INFO] Merge-sort complete.")


if __name__ == "__main__":
    merge_symbol_csv()
