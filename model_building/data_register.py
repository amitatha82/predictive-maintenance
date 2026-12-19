"""Validate the predictive-maintenance CSV and print its registration summary."""

import argparse

import pandas as pd


EXPECTED_COLUMNS = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition",
]
TARGET = "Engine Condition"


def register_dataset(source):
    """Read and validate a local CSV path or raw CSV URL."""
    data = pd.read_csv(source)
    missing = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
    unexpected = sorted(set(data.columns) - set(EXPECTED_COLUMNS))
    if missing or unexpected:
        raise ValueError(f"Missing columns: {missing}. Unexpected columns: {unexpected}.")
    non_numeric = [column for column in EXPECTED_COLUMNS
                   if not pd.api.types.is_numeric_dtype(data[column])]
    if non_numeric:
        raise ValueError(f"Expected numeric columns: {', '.join(non_numeric)}.")
    if set(data[TARGET].dropna().unique()) != {0, 1}:
        raise ValueError("Engine Condition must contain both binary labels, 0 and 1.")

    missing_counts = data.isna().sum()
    missing_columns = missing_counts[missing_counts.gt(0)].to_dict()
    counts = data[TARGET].value_counts().sort_index()

    print(f"Dataset registered from: {source}")
    print(f"Shape: {len(data):,} rows × {data.shape[1]} columns")
    print(f"Duplicate rows: {data.duplicated().sum():,}")
    print(f"Total missing values: {missing_counts.sum():,}")
    print(f"Columns with missing values: {missing_columns or 'none'}")
    print("Target distribution (Engine Condition):")
    for label, count in counts.items():
        print(f"  {int(label)}: {count:,} ({count / counts.sum():.2%})")
    return data


def main():
    """Run the registration check from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default="data/engine_data.csv",
                        help="CSV path or raw URL (default: data/engine_data.csv)")
    args = parser.parse_args()
    try:
        register_dataset(args.source)
    except (OSError, ValueError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
