"""Data preparation job: clean the raw data, split 60/20/20, save splits and a hash manifest.

Run from the project root:  python src/data_prep.py
Outputs: data/processed/{train,validation,test}.csv, data/processed/manifest.json, reports/prep_log.json
"""
import json, hashlib
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RAW_PATH = "data/engine_data.csv"

# 1. Load directly from the repository data folder
df = pd.read_csv(RAW_PATH)
log = {"rows_raw": len(df)}

# 2. Clean
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
log["duplicates_removed"] = int(df.duplicated().sum()); df = df.drop_duplicates()
log["missing_values"] = int(df.isna().sum().sum());     df = df.dropna()
physical = ["engine_rpm", "lub_oil_pressure", "fuel_pressure", "coolant_pressure"]
bad = (df[physical] <= 0).any(axis=1)
log["non_positive_sensor_rows_removed"] = int(bad.sum()); df = df[~bad]
const_cols = [c for c in df.columns if df[c].nunique() <= 1]
log["constant_columns_removed"] = const_cols; df = df.drop(columns=const_cols)
log["rows_clean"] = len(df)

# 3. Stratified 60/20/20 split
X, y = df.drop(columns="engine_condition"), df["engine_condition"]
X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
X_tr, X_val, y_tr, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)

# 4. Save the splits
pd.concat([X_tr, y_tr], axis=1).to_csv("data/processed/train.csv", index=False)
pd.concat([X_val, y_val], axis=1).to_csv("data/processed/validation.csv", index=False)
pd.concat([X_te, y_te], axis=1).to_csv("data/processed/test.csv", index=False)

# 5. Manifest of SHA-256 fingerprints, checked again by the training job
names = ["train.csv", "validation.csv", "test.csv"]
manifest = {n: hashlib.sha256(open("data/processed/" + n, "rb").read()).hexdigest() for n in names}
json.dump(manifest, open("data/processed/manifest.json", "w"), indent=2)

log.update(train_rows=len(y_tr), validation_rows=len(y_val), test_rows=len(y_te))
json.dump(log, open("reports/prep_log.json", "w"), indent=2)
print(json.dumps(log, indent=2)); print("Manifest written for:", names)
