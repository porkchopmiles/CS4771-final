"""Import actual recorded runs; no retraining or invented metrics."""
from pathlib import Path
import pandas as pd
import mlflow
# Locate the project root.
R=Path(__file__).resolve().parents[1]
# Use the local mlruns directory and select or create the steel-defects experiment. New MLflow versions may require MLFLOW_ALLOW_FILE_STORE=true.
mlflow.set_tracking_uri((R/'mlruns').as_uri()); mlflow.set_experiment('steel-defects')
# Collect the generated run IDs for the reproducibility record.
ids=[]
# Import baseline folds, advanced folds, and final test scores from existing CSV files; this does not retrain models.
for file in ['experiment_log.csv','advanced_cv.csv','test_scores.csv']:
 # Treat each recorded CSV row as one MLflow run.
 for i,row in pd.read_csv(R/'results'/file).iterrows():
  # Name each run using its source file and row number.
  with mlflow.start_run(run_name=f'{file}:{i}') as run:
   # Log non-metric columns as parameters, log the three evaluation metrics, attach the fixed split file, and record the unique run ID.
   mlflow.log_params({k:v for k,v in row.items() if k not in ['macro_f1','accuracy','balanced_accuracy']}); mlflow.log_metrics({k:float(row[k]) for k in ['macro_f1','accuracy','balanced_accuracy']}); mlflow.log_artifact(str(R/'results/splits.csv')); ids.append(dict(source=file,row=i,run_id=run.info.run_id))
# Export the mapping from original CSV rows to MLflow run IDs. Rerunning this script creates additional runs.
pd.DataFrame(ids).to_csv(R/'results/mlflow_run_ids.csv',index=False)
