import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

CSV_FILE = Path("dataset/odom_eval.csv")


def to_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


if not CSV_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {CSV_FILE}")

with CSV_FILE.open("r", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    columns = reader.fieldnames or []

if not rows:
    raise ValueError("CSV file contains no data rows.")

print("\n" + "=" * 75)
print("                    ODOMETRY DATASET SUMMARY")
print("=" * 75)

print(f"\nFile: {CSV_FILE.resolve()}")
print(f"Total samples: {len(rows)}")
print(f"Total columns: {len(columns)}")

print("\nCOLUMNS:")
for col in columns:
    print(f"  - {col}")

# Identify scenario column
scenario_col = next(
    (c for c in columns if c.lower() in
     ("scenario_id", "scenario", "scenario_name")),
    None
)

if scenario_col is None:
    print("\nWARNING: No scenario column found.")
    print("Available columns:", columns)
    raise ValueError("Cannot perform scenario-based analysis.")

groups = defaultdict(list)
for row in rows:
    scenario = row.get(scenario_col, "").strip() or "Unknown"
    groups[scenario].append(row)

# Identify numeric columns
numeric_columns = {}

for col in columns:
    values = [to_number(row.get(col)) for row in rows]
    valid = [v for v in values if v is not None]

    if valid:
        numeric_columns[col] = values

print("\n" + "=" * 75)
print("                         SCENARIO SUMMARY")
print("=" * 75)

for scenario, scenario_rows in groups.items():
    print(f"\n\nSCENARIO: {scenario}")
    print("-" * 75)
    print(f"Number of samples: {len(scenario_rows)}")

    # Duration from relative time, if available
    time_col = next(
        (c for c in columns
         if c.lower() in ("relative_time", "elapsed_time", "time")),
        None
    )

    if time_col:
        times = [
            to_number(row.get(time_col))
            for row in scenario_rows
        ]
        times = [t for t in times if t is not None]

        if times:
            print(f"Duration: {max(times) - min(times):.4f} seconds")

    print("\nNumeric statistics:")
    print(f"{'Column':<35} {'Min':>12} {'Max':>12} "
          f"{'Mean':>12} {'Std':>12}")
    print("-" * 85)

    for col in numeric_columns:
        values = [
            to_number(row.get(col))
            for row in scenario_rows
        ]
        values = [v for v in values if v is not None]

        if not values:
            continue

        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0

        print(
            f"{col:<35} "
            f"{min(values):>12.4f} "
            f"{max(values):>12.4f} "
            f"{mean:>12.4f} "
            f"{std:>12.4f}"
        )

    print("\nFirst and last sample:")
    for col in columns:
        if any(key in col.lower() for key in
               ("gt_rel", "odom_rel", "relative")):
            print(
                f"  {col}: "
                f"{scenario_rows[0].get(col)} -> "
                f"{scenario_rows[-1].get(col)}"
            )

print("\n" + "=" * 75)
print("                       DATA QUALITY CHECK")
print("=" * 75)

print("\nMissing or empty values:")

missing_found = False
for col in columns:
    missing = sum(
        1 for row in rows
        if row.get(col) is None or row.get(col).strip() == ""
    )

    if missing:
        missing_found = True
        print(f"  {col}: {missing} missing values")

if not missing_found:
    print("  No missing or empty values found.")

print("\nSamples per scenario:")
for scenario, scenario_rows in groups.items():
    print(f"  {scenario}: {len(scenario_rows)}")

print("\n" + "=" * 75)
print("                         ANALYSIS COMPLETE")
print("=" * 75)
