"""Training job: tune six model families with MLflow tracking, select on validation data,
refit on train+validation, evaluate once on the test set, save the best model.

Run from the project root:  python src/train.py
Expects data/processed/{train,validation,test}.csv and manifest.json (the workflow artifact).
"""
import json, time, hashlib, warnings, joblib
import numpy as np, pandas as pd, mlflow
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")
SEED = 42

# 1. Verify the artifact is exactly what the preparation job produced
manifest = json.load(open("data/processed/manifest.json"))
split_files = ("train.csv", "validation.csv", "test.csv")
if set(manifest) != set(split_files):
    raise ValueError("Processed-data manifest must contain exactly train, validation and test splits")
for name in split_files:
    actual = hashlib.sha256(open("data/processed/" + name, "rb").read()).hexdigest()
    if actual != manifest[name]:
        raise ValueError(f"{name} differs from the manifest")
print("Artifact fingerprints verified:", list(manifest))

# 2. Load splits
train, val, test = (pd.read_csv(f"data/processed/{n}.csv") for n in ["train", "validation", "test"])
X_tr, y_tr = train.drop(columns="engine_condition"), train["engine_condition"]
X_val, y_val = val.drop(columns="engine_condition"), val["engine_condition"]
X_te, y_te = test.drop(columns="engine_condition"), test["engine_condition"]

# 3. Models and the settings to tune
models = {
 "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
   {"max_depth": [3, 5, 7, 10, None], "min_samples_leaf": [1, 5, 20, 50], "criterion": ["gini", "entropy"]}),
 "Bagging": (BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED, n_jobs=1),
   {"n_estimators": [30, 50, 100], "max_samples": [0.6, 0.8, 1.0], "max_features": [0.6, 0.8, 1.0], "estimator__max_depth": [5, 8, None]}),
 "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1),
   {"n_estimators": [100, 200], "max_depth": [6, 10, 14, None], "min_samples_leaf": [1, 5, 10, 20], "max_features": ["sqrt", 0.6]}),
 "AdaBoost": (AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED),
   {"n_estimators": [50, 100, 150], "learning_rate": [0.05, 0.1, 0.5, 1.0], "estimator__max_depth": [1, 2, 3]}),
 "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED),
   {"n_estimators": [100, 150, 200], "learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3, 4], "subsample": [0.7, 0.85, 1.0]}),
 "XGBoost": (XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1),
   {"n_estimators": [100, 200, 300], "learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3, 4, 6], "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 1.0], "min_child_weight": [1, 5]}),
}

# 4. Tune each family (training data only), log every trial to MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("engine_predictive_maintenance")
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
trials_all, rows, searches = [], [], {}
for name, (est, grid) in models.items():
    t0 = time.time()
    search = RandomizedSearchCV(est, grid, n_iter=8, scoring={"roc_auc": "roc_auc", "f1": "f1"}, refit="roc_auc",
                                cv=cv, random_state=SEED, n_jobs=1, return_train_score=True)
    with mlflow.start_run(run_name=name):
        search.fit(X_tr, y_tr)
        cvr = search.cv_results_
        for i, prm in enumerate(cvr["params"]):
            with mlflow.start_run(run_name=f"{name}_trial_{i+1}", nested=True):
                mlflow.log_params({k: str(v) for k, v in prm.items()})
                mlflow.log_metrics({"cv_auc": float(cvr["mean_test_roc_auc"][i]), "cv_auc_sd": float(cvr["std_test_roc_auc"][i]),
                                    "cv_f1": float(cvr["mean_test_f1"][i]), "train_auc": float(cvr["mean_train_roc_auc"][i])})
            trials_all.append({"model": name, "trial": i + 1, "params": ", ".join(f"{k}={v}" for k, v in prm.items()),
                               "cv_auc": cvr["mean_test_roc_auc"][i], "cv_auc_sd": cvr["std_test_roc_auc"][i],
                               "cv_f1": cvr["mean_test_f1"][i], "train_auc": cvr["mean_train_roc_auc"][i]})
        bi = search.best_index_
        val_prob = search.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_prob)
        rows.append({"model": name, "cv_auc": search.best_score_, "cv_auc_sd": cvr["std_test_roc_auc"][bi], "train_auc": cvr["mean_train_roc_auc"][bi],
                     "validation_auc": val_auc, "validation_accuracy": accuracy_score(y_val, (val_prob >= 0.5).astype(int)),
                     "best_params": ", ".join(f"{k}={v}" for k, v in search.best_params_.items())})
        mlflow.log_params({"best_" + k: str(v) for k, v in search.best_params_.items()})
        mlflow.log_metrics({"cv_auc": float(search.best_score_), "validation_auc": float(val_auc)})
    searches[name] = search
    print(f"{name:18s} cv_auc={search.best_score_:.4f} validation_auc={val_auc:.4f} ({time.time()-t0:.0f}s)", flush=True)

# 5. Select on validation ROC-AUC, refit on train+validation, save
results = pd.DataFrame(rows).sort_values("validation_auc", ascending=False).reset_index(drop=True)
results.to_csv("reports/model_results.csv", index=False); pd.DataFrame(trials_all).to_csv("reports/all_trials.csv", index=False)
best_name = results.loc[0, "model"]
X_dev, y_dev = pd.concat([X_tr, X_val]), pd.concat([y_tr, y_val])
best_model = clone(searches[best_name].best_estimator_).fit(X_dev, y_dev)
joblib.dump(best_model, "models/best_model.joblib")

# 6. Evaluate once on the held-out test set (threshold 0.50) and save a summary
test_prob = best_model.predict_proba(X_te)[:, 1]; test_pred = (test_prob >= 0.5).astype(int)
base_pred = DummyClassifier(strategy="most_frequent").fit(X_dev, y_dev).predict(X_te)
summary = {"best_model": best_name, "selection_metric": "validation ROC-AUC", "validation_auc": float(results.loc[0, "validation_auc"]),
           "test_roc_auc": float(roc_auc_score(y_te, test_prob)), "test_accuracy": float(accuracy_score(y_te, test_pred)),
           "test_balanced_accuracy": float(balanced_accuracy_score(y_te, test_pred)), "test_recall_label1": float(recall_score(y_te, test_pred)),
           "test_precision_label1": float(precision_score(y_te, test_pred)), "baseline_accuracy": float(accuracy_score(y_te, base_pred)), "threshold": 0.5}
with mlflow.start_run(run_name="best_model_registered"):
    mlflow.log_param("best_model", best_name); mlflow.log_metrics({"test_roc_auc": summary["test_roc_auc"], "validation_auc": summary["validation_auc"]})
    mlflow.log_artifact("models/best_model.joblib")
json.dump(summary, open("reports/pipeline_summary.json", "w"), indent=2)
print("BEST MODEL:", best_name); print(json.dumps(summary, indent=2))
