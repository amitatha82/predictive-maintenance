"""Clean the validated engine dataset and prepare the train/test artifact."""
from pathlib import Path
import zipfile

from sklearn.model_selection import train_test_split

from data_register import register_dataset

SEED = 42
raw = register_dataset(Path("data/engine_data.csv"))
target = "engine_condition"
features = [
    column.strip().lower().replace(" ", "_")
    for column in raw if column.strip().lower().replace(" ", "_") != target
]
prepared_dir = Path("prepared")
prepared_dir.mkdir(exist_ok=True)
split_artifact = Path("processed-data.zip")

prepared = raw.rename(columns=lambda name: name.strip().lower().replace(" ", "_"))
rows_before = len(prepared)
prepared = prepared.drop_duplicates().dropna()
positive_sensors = ["engine_rpm", "lub_oil_pressure", "fuel_pressure", "coolant_pressure"]
prepared = prepared.loc[prepared[positive_sensors].gt(0).all(axis=1)]
constant_columns = [name for name in features if prepared[name].nunique() <= 1]
prepared = prepared.drop(columns=constant_columns)

print(f"Rows before cleaning: {rows_before:,}")
print(f"Rows after cleaning: {len(prepared):,}")
print(f"Constant sensor columns removed: {constant_columns or 'none'}")

train_split, test_split = train_test_split(
    prepared, test_size=0.20, stratify=prepared[target], random_state=SEED,
)
assert set(train_split.index).isdisjoint(test_split.index)
assert len(train_split) + len(test_split) == len(prepared)

splits = {"train.csv": train_split, "test.csv": test_split}
for name, frame in splits.items():
    frame.to_csv(prepared_dir / name, index=False)
    print(f"{name}: {len(frame):,} rows, {frame[target].mean():.2%} positive")

with zipfile.ZipFile(split_artifact, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in splits:
        archive.write(prepared_dir / name, arcname=name)
print(f"Data Preparation wrote: {split_artifact}")
print(f"ZIP contents: {', '.join(splits)}")
