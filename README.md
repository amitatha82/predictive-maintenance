# Predictive Maintenance of Engines (Capstone)

Predicts which engine sensor records to flag for review during a supervised inspection pilot, optimizing maintenance schedules and preventing failures.

## Project structure
```
.github/workflows/pipeline.yml        CI/CD pipeline (GitHub Actions)
predictive-maintenance/
├── data/engine_data.csv              raw dataset
├── model_building/
│   ├── data_register.py              validates the dataset (expected columns, summary)
│   ├── prep.py                       cleaning + stratified train/test split
│   └── train.py                      XGBoost tuning, saves the best model
├── deployment/
│   ├── app.py                        Streamlit app
│   ├── requirements.txt              app dependencies
│   └── best_engine_model.joblib      trained model (committed by the pipeline)
└── requirements.txt                  pipeline dependencies
```

## Pipeline (runs on every push to `main`)
1. **Register Dataset** – validate columns and print a summary.
2. **Data Preparation** – clean the data, split into train/test, pass the splits on as an artifact.
3. **Model Training** – tune XGBoost, evaluate on held-out data, and commit the best model back to the repo.

## App
Deployed with Streamlit Community Cloud from `deployment/app.py` (Python 3.11). Enter engine sensor parameters to get an instant inspection recommendation.
