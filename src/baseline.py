"""Create fixed splits and evaluate logistic regression on development folds only."""
from pathlib import Path
import hashlib, json, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier

# Resolve paths from the project root so the script works from different working directories.
ROOT = Path(__file__).resolve().parents[1]
# Fix the random seed to reproduce the split and folds.
SEED = 42

def main():
    # Load the whitespace-separated UCI data using the supplied column names.
    data = ROOT / 'data' / 'Faults.NNA'
    names = (ROOT / 'data' / 'Faults27x7_var').read_text().split()
    df = pd.read_csv(data, sep=r'\s+', header=None, names=names)
    # The last seven columns are one-hot defect labels.
    targets = df.iloc[:, 27:]
    # Check that every target is binary and exactly one class is active per row.
    assert targets.isin([0, 1]).all().all() and targets.sum(axis=1).eq(1).all()
    # Convert one-hot targets into class names and correct the original spelling of K_Scratch.
    y = targets.idxmax(axis=1).replace({'K_Scatch': 'K_Scratch'})
    # Remove absolute Y positions to reduce potential production-position shortcuts.
    X = df.iloc[:, :27].drop(columns=['Y_Minimum', 'Y_Maximum'])
    # Reserve 20 percent of rows for final testing while preserving class proportions.
    train, test = train_test_split(np.arange(len(df)), test_size=.2, random_state=SEED, stratify=y)
    # Create five stratified folds within the development partition only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(X.iloc[train], y.iloc[train]))
    # Create the results directory if needed.
    out = ROOT / 'results'; out.mkdir(exist_ok=True)
    # Record each original row, its partition, and its validation fold (-1 for test rows).
    split = pd.DataFrame({'row_id': np.arange(len(df)), 'partition': 'test', 'cv_fold': -1})
    split.loc[train, 'partition'] = 'development'
    for i, (_, val) in enumerate(folds): split.loc[train[val], 'cv_fold'] = i
    # Save the split so the advanced model uses identical data boundaries.
    split.to_csv(out/'splits.csv', index=False)
    # Fit scaling inside each training fold before logistic regression to prevent preprocessing leakage.
    model = Pipeline([('scale', StandardScaler()), ('model', LogisticRegression(max_iter=5000, C=1.0, random_state=SEED))])
    # Use macro F1 as the primary metric, with accuracy and balanced accuracy for context.
    scoring = {'macro_f1':'f1_macro','accuracy':'accuracy','balanced_accuracy':'balanced_accuracy'}
    records=[]
    # Compare logistic regression with a dummy classifier that always predicts the most frequent training class.
    for name, estimator in [('majority_dummy', DummyClassifier(strategy='most_frequent')), ('logistic_regression', model)]:
        # Evaluate each estimator on the same folds; raise errors rather than silently ignoring failed fits.
        scores = cross_validate(estimator, X.iloc[train], y.iloc[train], cv=folds, scoring=scoring, error_score='raise')
        # Store the three validation metrics for each fold.
        for i in range(5): records.append({'model':name,'fold':i, 'seed':SEED, **{k:float(scores['test_'+k][i]) for k in scoring}})
    # Save the experiment log for later comparison and MLflow import.
    log=pd.DataFrame(records); log.to_csv(out/'experiment_log.csv',index=False)
    # Generate out-of-fold predictions: each development row is predicted by a model that did not train on it.
    pred=cross_val_predict(model,X.iloc[train],y.iloc[train],cv=folds)
    # Save per-class precision, recall, F1 and support.
    pd.DataFrame(classification_report(y.iloc[train],pred,output_dict=True,zero_division=0)).T.to_csv(out/'baseline_per_class.csv')
    # Save the confusion matrix with consistent class ordering.
    labels=sorted(y.unique()); pd.DataFrame(confusion_matrix(y.iloc[train],pred,labels=labels),index=labels,columns=labels).to_csv(out/'baseline_confusion.csv')
    # Record reproducibility details, including the raw data checksum, feature list, versions and model settings.
    metadata={'seed':SEED,'development_rows':len(train),'test_rows':len(test),'features':list(X.columns),'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),'python':platform.python_version(),'sklearn':sklearn.__version__,'baseline_params':model.get_params()['model'].get_params(),'test_evaluated':False,'command':'python src/baseline.py'}
    # Write metadata to a human-readable JSON file.
    (out/'baseline_metadata.json').write_text(json.dumps(metadata,indent=2))
    # Print cross-validation means, standard deviations, per-class scores and split sizes.
    print(log.groupby('model')[list(scoring)].agg(['mean','std']).to_string()); print(pd.read_csv(out/'baseline_per_class.csv').to_string(index=False)); print(len(train),len(test))

# Run the baseline only when executed directly.
if __name__=='__main__': main()
