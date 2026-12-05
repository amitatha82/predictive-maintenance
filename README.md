# Predictive Maintenance of Engines

Capstone Project 3 uses six sensor readings to rank engine records for maintenance inspections. See the companion executed notebook for the data analysis, modelling, evaluation and business findings.

## GitHub Actions

Open **Actions → Predictive maintenance ML pipeline**. The initial push to `main` runs the workflow. For a manual run, use **Run workflow** on `main`. Enable **publish_model** only if you want the workflow to commit the trained model and your branch rules allow this.

1. Registration validates `data/engine_data.csv`, records its identity, and publishes `registered-data`.
2. Preparation verifies the registered dataset and publishes `processed-data`.
3. Training verifies the splits and produces `trained-model` and `training-reports`.

For the business report, collect the run URL, the exact-commit dataset URL, and the artifacts. The project uses GitHub registration. Confirm assessor access and acceptance of the GitHub dataset location.
