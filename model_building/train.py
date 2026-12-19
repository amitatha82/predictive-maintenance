"""Train and compare the notebook models using the downloaded split artifact."""

from pathlib import Path
import json
import shutil
import time
import zipfile

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42

split_artifact = Path("processed-data.zip")
model_dir = Path("model_building")
model_dir.mkdir(exist_ok=True)
target = "engine_condition"

if not split_artifact.is_file():
    raise FileNotFoundError(f"{split_artifact} is missing. Run Data Preparation first.")

with zipfile.ZipFile(split_artifact) as archive:
    if sorted(archive.namelist()) != ["test.csv", "train.csv"]:
        raise ValueError("Expected train.csv and test.csv in the prepared ZIP. Rerun Data Preparation.")
    train = pd.read_csv(archive.open("train.csv"))
    test = pd.read_csv(archive.open("test.csv"))

print(f"Model Building read: {split_artifact} (train.csv and test.csv)")

X_train_full, y_train_full = train.drop(columns=target), train[target]
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=SEED,
)
X_te, y_te = test.drop(columns=target), test[target]
print(f"Model fitting: {len(y_tr):,} | Internal validation: {len(y_val):,} | Held-out test: {len(y_te):,}")

models = {}
default_scores = {}

def fit_default_model(name, estimator):
    model = clone(estimator).fit(X_tr, y_tr)
    default_scores[name] = {
        "model": name,
        "default_train_auc": roc_auc_score(y_tr, model.predict_proba(X_tr)[:, 1]),
        "default_validation_auc": roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]),
    }

    print(f"Default {name} | Training ROC-AUC: {default_scores[name]['default_train_auc']:.4f}"
          f" | Validation ROC-AUC: {default_scores[name]['default_validation_auc']:.4f}")

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
validation_rows, searches, trials_by_model = {}, {}, {}


def tune_model(name, estimator, search_space):
    start_time = time.time()
    search = RandomizedSearchCV(
        estimator, search_space, n_iter=8,
        scoring={"roc_auc": "roc_auc", "f1": "f1"}, refit="roc_auc",
        cv=cv, random_state=SEED, n_jobs=1, return_train_score=True,
    )
    search.fit(X_tr, y_tr)
    cv_results = search.cv_results_

    trials_by_model[name] = [
        {
            "model": name,
            "trial": index + 1,
            "parameters": json.dumps(params, sort_keys=True),
            "mean_cv_roc_auc": cv_results["mean_test_roc_auc"][index],
            "std_cv_roc_auc": cv_results["std_test_roc_auc"][index],
            "mean_cv_f1": cv_results["mean_test_f1"][index],
            "mean_fit_roc_auc": cv_results["mean_train_roc_auc"][index],
        }
        for index, params in enumerate(cv_results["params"])
    ]

    best_index = search.best_index_
    val_prob = search.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_prob)
    validation_rows[name] = {
        "model": name,
        "cv_auc": search.best_score_,
        "cv_auc_sd": cv_results["std_test_roc_auc"][best_index],
        "train_auc": cv_results["mean_train_roc_auc"][best_index],
        "validation_auc": val_auc,
        "validation_accuracy": accuracy_score(y_val, (val_prob >= 0.50).astype(int)),
        "best_params": ", ".join(f"{key}={value}" for key, value in search.best_params_.items()),
    }
    searches[name] = search
    print(
        f"{name:18s} cv_auc={search.best_score_:.4f} validation_auc={val_auc:.4f} "
        f"({time.time() - start_time:.0f}s)", flush=True,
    )

name = "Decision Tree"
models[name] = DecisionTreeClassifier(random_state=SEED)
fit_default_model(name, models[name])

name = "Decision Tree"
search_space = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_leaf': [1, 5, 20, 50],
    'criterion': ['gini', 'entropy'],
}
tune_model(name, models[name], search_space)

name = "Bagging"
models[name] = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED, n_jobs=1)
fit_default_model(name, models[name])

name = "Bagging"
search_space = {
    'n_estimators': [30, 50, 100],
    'max_samples': [0.6, 0.8, 1.0],
    'max_features': [0.6, 0.8, 1.0],
    'estimator__max_depth': [5, 8, None],
}
tune_model(name, models[name], search_space)

name = "Random Forest"
models[name] = RandomForestClassifier(random_state=SEED, n_jobs=1)
fit_default_model(name, models[name])

name = "Random Forest"
search_space = {
    'n_estimators': [100, 200],
    'max_depth': [6, 10, 14, None],
    'min_samples_leaf': [1, 5, 10, 20],
    'max_features': ['sqrt', 0.6],
}
tune_model(name, models[name], search_space)

name = "AdaBoost"
models[name] = AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED)
fit_default_model(name, models[name])

name = "AdaBoost"
search_space = {
    'n_estimators': [50, 100, 150],
    'learning_rate': [0.05, 0.1, 0.5, 1.0],
    'estimator__max_depth': [1, 2, 3],
}
tune_model(name, models[name], search_space)

name = "Gradient Boosting"
models[name] = GradientBoostingClassifier(random_state=SEED)
fit_default_model(name, models[name])

name = "Gradient Boosting"
search_space = {
    'n_estimators': [100, 150, 200],
    'learning_rate': [0.03, 0.05, 0.1],
    'max_depth': [2, 3, 4],
    'subsample': [0.7, 0.85, 1.0],
}
tune_model(name, models[name], search_space)

name = "XGBoost"
models[name] = XGBClassifier(random_state=SEED, eval_metric='logloss', n_jobs=1)
fit_default_model(name, models[name])

name = "XGBoost"
search_space = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.03, 0.05, 0.1],
    'max_depth': [2, 3, 4, 6],
    'subsample': [0.7, 0.85, 1.0],
    'colsample_bytree': [0.7, 1.0],
    'min_child_weight': [1, 5],
}
tune_model(name, models[name], search_space)

default_results = pd.DataFrame(list(default_scores.values()))
with pd.option_context("display.float_format", "{:.4f}".format):
    print(default_results.to_string(index=False))

trial_log = pd.DataFrame(
    trial for model_trials in trials_by_model.values() for trial in model_trials
)
trial_log_path = model_dir / "tuning_trials.csv"
trial_log.to_csv(trial_log_path, index=False)
print(f"Saved {len(trial_log)} tuning trials to {trial_log_path}")

model_results = pd.DataFrame(list(validation_rows.values())).sort_values("validation_auc", ascending=False).reset_index(drop=True)
tuned_results = model_results[["model", "validation_auc"]].rename(
    columns={"validation_auc": "tuned_validation_auc"},
)
tuned_results["tuned_train_auc"] = [
    roc_auc_score(y_tr, searches[name].predict_proba(X_tr)[:, 1]) for name in tuned_results["model"]
]
comparison = default_results.merge(tuned_results, on="model", validate="one_to_one")
comparison["validation_auc_change"] = comparison["tuned_validation_auc"] - comparison["default_validation_auc"]
comparison = comparison.sort_values("tuned_validation_auc", ascending=False).reset_index(drop=True)
with pd.option_context("display.float_format", "{:.4f}".format):
    print(comparison.to_string(index=False))

# Rank all default and tuned configurations on validation ROC-AUC
candidates = (
    comparison[["model", "default_validation_auc", "tuned_validation_auc"]]
    .rename(columns={"default_validation_auc": "Default", "tuned_validation_auc": "Tuned"})
    .melt(id_vars="model", value_vars=["Default", "Tuned"],
          var_name="configuration", value_name="validation_auc")
    .sort_values(["validation_auc", "configuration"], ascending=[False, True])
)
winner = candidates.iloc[0]
runner_up = candidates.iloc[1]
best_name = winner["model"]
best_configuration = winner["configuration"]

if best_configuration == "Tuned":
    selected_estimator = searches[best_name].best_estimator_
    selected_settings = model_results.set_index("model").at[best_name, "best_params"]
else:
    selected_estimator = models[best_name]
    selected_settings = "Starting model settings"

print(f"Selected on validation ROC-AUC: {best_name} ({best_configuration}) — {winner['validation_auc']:.4f}")
print(f"Runner-up: {runner_up['model']} ({runner_up['configuration']}) — {runner_up['validation_auc']:.4f}")
print("Validation AUC gap:", round(winner["validation_auc"] - runner_up["validation_auc"], 4))
print("Selected settings:", selected_settings)

best_model = clone(selected_estimator).fit(X_train_full, y_train_full)
test_prob = best_model.predict_proba(X_te)[:, 1]
test_pred = best_model.classes_[(test_prob >= 0.50).astype(int)]
baseline = DummyClassifier(strategy="most_frequent").fit(X_train_full, y_train_full)
baseline_pred = baseline.predict(X_te)
baseline_prob = baseline.predict_proba(X_te)[:, 1]

test_metrics = pd.DataFrame(
    {
        "Accuracy": [accuracy_score(y_te, baseline_pred), accuracy_score(y_te, test_pred)],
        "Precision (label 1)": [precision_score(y_te, baseline_pred), precision_score(y_te, test_pred)],
        "Recall (label 1)": [recall_score(y_te, baseline_pred), recall_score(y_te, test_pred)],
        "F1 (label 1)": [f1_score(y_te, baseline_pred), f1_score(y_te, test_pred)],
        "ROC-AUC": [roc_auc_score(y_te, baseline_prob), roc_auc_score(y_te, test_prob)],
    },
    index=["Majority baseline", best_name],
)
print(test_metrics.round(4).to_string())
ConfusionMatrixDisplay.from_predictions(
    y_te, test_pred, display_labels=["Normal", "Needs maintenance"], colorbar=False,
)
plt.title(f"{best_name} on the held-out test set")
plt.savefig(model_dir / "confusion_matrix.png", bbox_inches="tight")
plt.close()

# Save the selected fitted model for the next phase.
model_family = best_name.replace(" ", "_")
model_variant = "hypertuned" if best_configuration == "Tuned" else "default"
model_path = model_dir / f"{model_family}_{model_variant}_model.joblib"
joblib.dump(best_model, model_path)
test_metrics.to_csv(model_dir / "test_metrics.csv")
print(f"Saved selected model: {model_path}")

deployment = Path("deployment")
deployment.mkdir(exist_ok=True)
shutil.copyfile(model_path, deployment / "best_engine_model.joblib")
