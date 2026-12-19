# Predictive Maintenance of Engines

Predicts which engine sensor records to flag for review during a supervised inspection pilot.

The GitHub Actions workflow validates `data/engine_data.csv`, cleans and splits it,
then downloads the split artifact in a separate training job. Training saves the
tuning trials and held-out metrics, and the workflow commits the selected model
to `deployment/best_engine_model.joblib` on `main`.

Deploy `deployment/app.py` from `main` on Streamlit Community Cloud with Python 3.12.
The app collects six sensor readings and flags records at the notebook's 0.50 cutoff.
