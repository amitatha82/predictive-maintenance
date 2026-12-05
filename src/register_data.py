"""Validate the capstone CSV and optionally create or verify a GitHub registration bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

DATA_PATH = Path("data/engine_data.csv")
DATASET_CARD = Path("data/README.md")
SUMMARY_NAME = "registration_summary.json"
EXPECTED = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure", "Coolant pressure",
    "lub oil temp", "Coolant temp", "Engine Condition",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(bundle_dir, source_commit):
    frame = pd.read_csv(DATA_PATH)
    missing = [column for column in EXPECTED if column not in frame]
    extra = [column for column in frame if column not in EXPECTED]
    if missing or extra:
        raise ValueError(f"Schema mismatch. Missing: {missing}. Unexpected: {extra}.")
    if set(frame["Engine Condition"].unique()) != {0, 1}:
        raise ValueError("Target must contain both binary labels, 0 and 1.")

    summary = {
        "file": DATA_PATH.as_posix(),
        "sha256": sha256(DATA_PATH),
        "rows": len(frame),
        "columns": len(frame.columns),
        "column_names": list(frame.columns),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_total": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "negative_sensor_values": int((frame.drop(columns="Engine Condition") < 0).sum().sum()),
        "target_distribution": {
            int(label): int(count) for label, count in frame["Engine Condition"].value_counts().items()
        },
    }
    if source_commit:
        summary["source_commit"] = source_commit

    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)
    summary_text = json.dumps(summary, indent=2) + "\n"
    (report_dir / SUMMARY_NAME).write_text(summary_text, encoding="utf-8")

    if bundle_dir is not None:
        bundle_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DATA_PATH, bundle_dir / DATA_PATH.name)
        shutil.copyfile(DATASET_CARD, bundle_dir / "DATASET.md")
        (bundle_dir / SUMMARY_NAME).write_text(summary_text, encoding="utf-8")

    print("VALIDATION PASSED: all expected columns present, both binary labels found")
    print(summary_text, end="")


def verify_bundle(bundle_dir, source_commit):
    summary = json.loads((bundle_dir / SUMMARY_NAME).read_text(encoding="utf-8"))
    if summary.get("file") != DATA_PATH.as_posix():
        raise ValueError("The registration bundle does not identify the expected source CSV.")
    if source_commit and summary.get("source_commit") != source_commit:
        raise ValueError("Registration bundle source commit does not match this run.")
    expected_hash = summary.get("sha256")
    if sha256(bundle_dir / DATA_PATH.name) != expected_hash or sha256(DATA_PATH) != expected_hash:
        raise ValueError("Registered CSV differs from its manifest or the checked-out source.")
    print(f"Registered dataset verified: {DATA_PATH.name} | SHA-256 {expected_hash}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bundle-dir", type=Path, help="Copy the validated CSV, summary and dataset card here.")
    mode.add_argument("--verify-bundle", type=Path, help="Verify a downloaded registration bundle.")
    parser.add_argument("--source-commit", help="Record or verify the Git commit that provided the dataset.")
    args = parser.parse_args()
    if args.verify_bundle:
        verify_bundle(args.verify_bundle, args.source_commit)
    else:
        register(args.bundle_dir, args.source_commit)
