# Steel Plate Defect Classification

Install dependencies: `python -m pip install -r requirements.txt`

Launch `jupyter notebook` from the project folder and open `notebooks/01_EDA.ipynb`.

Original UCI data: https://archive.ics.uci.edu/dataset/198/steel+plates+faults

The first notebook checks the data and target encoding. Baseline and advanced modeling are future stages.

## Classical baseline
Run `python src/baseline.py` from the project root. Fixed row splits and development-only cross-validation metrics are written to `results/`. Absolute Y coordinates are excluded as a precaution. The initial EDA used all rows before splitting, so the holdout is not completely blind to exploratory inspection. No test model scores have been computed. Production batch IDs are unavailable; row-level splits cannot guarantee batch independence.

Final workflow (Python 3.13): install requirements-lock.txt, then run `python src/baseline.py` and `python src/advanced.py` from the project root. These commands recreate the fixed split and scores. Do not tune after inspecting test scores. Install MLflow separately (`pip install mlflow`) and run `python src/import_mlflow.py` to import the recorded runs; this was not executed in the original environment. Start the local API with `uvicorn src.api:app`. Docker: `docker build -t steel-defects .` then `docker run --rm -p 8000:8000 steel-defects`; POST example.json to http://localhost:8000/predict (PowerShell: `Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType application/json -InFile example.json`). Local prediction function tested; Docker unavailable and container build unverified. Lock file pins direct dependencies, not all transitive dependencies.
