# Steel Plate Defect Classification

**Author:** Miles Handlen  
**Course:** CS 4771 — Python for Machine Learning  
**University:** University of Idaho, Fall 2026

## Project Overview

This project compares logistic regression and XGBoost for classifying seven types of steel plate defects using the UCI Steel Plates Faults dataset.

## Dataset

- 1,941 observations
- 27 original input features
- 25 retained modeling features
- Seven defect classes
- Source: https://archive.ics.uci.edu/dataset/198/steel+plates+faults

## Installation

The original model training environment used Python 3.13.5.

Install the pinned direct dependencies:

```bash
python -m pip install -r requirements-lock.txt
```

## Reproducing Results

Run the following commands from the project root:

```bash
python src/baseline.py
python src/advanced.py
```

The baseline script generates reproducible data partitions and evaluates the classical baseline using five-fold stratified cross-validation.

The advanced script evaluates eight XGBoost configurations, selects the best configuration using validation macro F1, and evaluates the selected candidate and logistic regression on the held-out test partition.

Random seed: 42.

## Final Results

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Logistic Regression | 72.24% | 0.7324 |
| XGBoost | 79.18% | 0.8162 |

## Experiment Tracking

MLflow 3.18.1 was used to retrospectively import 52 recorded experiments.

The tracking records are stored in:

- mlruns/
- results/mlflow_runs.csv
- results/mlflow_run_ids.csv

To view the existing experiments on Windows CMD:

```cmd
set MLFLOW_ALLOW_FILE_STORE=true
python -m mlflow ui --backend-store-uri ./mlruns
```

Open http://127.0.0.1:5000 in a browser.

Do not rerun the import script against the existing tracking directory unless duplicate experiment records are intended.

## Project Structure

- data/ — Original dataset
- notebooks/ — Exploratory analysis and baseline notebooks
- src/ — Training, evaluation, API and experiment tracking code
- results/ — Experimental results and reproducibility records
- models/ — Trained model
- reports/ — Project documentation
- mlruns/ — MLflow tracking records

## Limitations

Initial exploratory analysis included all observations before splitting. Production batch identifiers are unavailable, preventing batch-level evaluation. Dependency versions are pinned directly, but transitive dependencies are not fully locked.

## Deployment

A FastAPI application and Dockerfile are included. Local prediction functionality was tested during development, but Docker container verification was deferred.

## AI Usage

AI assisted with project planning, code generation, analysis, documentation and presentation preparation. Additional details are provided in the final report.