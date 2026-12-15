"""Evaluate baseline classifiers using development-set cross-validation."""

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Locate root set seed
ROOT = Path(__file__).resolve().parents[1] 
SEED = 42


def main():
    # Load the dataset
    data_path = ROOT / 'data' / 'Faults.NNA'
    names_path = ROOT / 'data' / 'Faults27x7_var'
    column_names = names_path.read_text().split()
    dataset = pd.read_csv(data_path, sep=r'\s+', header=None, names=column_names)

    # Preproccessing
    # The first 27 columns are features, and the last 7 are defect labels
    target_columns = dataset.iloc[:, 27:]
    
    # Verifies all target values are binary
    assert target_columns.isin([0, 1]).all().all()
    # Verifies each row has 1 defect
    assert target_columns.sum(axis=1).eq(1).all()

    # converts binary target into class label
    labels = target_columns.idxmax(axis=1)
    labels = labels.replace({'K_Scatch': 'K_Scratch'})
    
    # Removes vertical cordinates to reduce location dependancy
    features = dataset.iloc[:, :27]
    features = features.drop(columns=['Y_Minimum', 'Y_Maximum'])

    # Reserve 20% of the data for final testing
    # Split by row Id to keep consisantsy accrost models
    row_ids = np.arange(len(dataset))
    #stratification preserves the distribution of defect classes
    development_ids, test_ids = train_test_split(
        row_ids, test_size=0.2, random_state=SEED, stratify=labels  
    )
    #only used during baseline eval
    development_features = features.iloc[development_ids]
    development_labels = labels.iloc[development_ids]

    # Divides development data into 5 folds
    cross_validator = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=SEED
    )
    folds = list(cross_validator.split(development_features, development_labels))

    # Save the partitions and validation folds for the other models.
    results_dir = ROOT / 'results'
    results_dir.mkdir(exist_ok=True)
    #initilises all as test data
    split_table = pd.DataFrame({
        'row_id': row_ids,
        'partition': 'test',
        'cv_fold': -1,
    })
    #assingn validation fold numbers
    split_table.loc[development_ids, 'partition'] = 'development'
    
    for fold_number, (_, validation_indices) in enumerate(folds):
        validation_ids = development_ids[validation_indices]
        split_table.loc[validation_ids, 'cv_fold'] = fold_number
    split_table.to_csv(results_dir / 'splits.csv', index=False)

    # Define the baseline models
    logistic_regression = LogisticRegression(
        max_iter=5000, C=1.0, random_state=SEED
    )
    # Fit the scaler inside each fold to avoid data leakage.
    baseline_model = Pipeline([
        ('scale', StandardScaler()),
        ('model', logistic_regression),
    ])
    # Dummy classifier
    models = [
        ('majority_dummy', DummyClassifier(strategy='most_frequent')),
        ('logistic_regression', baseline_model),
    ]
    # M F1 gives each defect class equal importance
    scoring = {
        'macro_f1': 'f1_macro',
        'accuracy': 'accuracy',
        'balanced_accuracy': 'balanced_accuracy',
    }

    # Evaluate both models on identical development folds
    records = []
    for model_name, estimator in models:
        # Trains model on the 5 K folds
        scores = cross_validate(
            estimator, development_features, development_labels,
            cv=folds, scoring=scoring, error_score='raise',
        )
        
        for fold_number in range(len(folds)):
            record = {
                'model': model_name,
                'fold': fold_number,
                'seed': SEED,
            }
            
            for metric_name in scoring:
                score = scores['test_' + metric_name][fold_number]
                record[metric_name] = float(score)
            records.append(record)
            # Save
    experiment_log = pd.DataFrame(records)
    experiment_log.to_csv(results_dir / 'experiment_log.csv', index=False)

    # Generate out-of-fold predictions and classification metrics
    # Test models
    predictions = cross_val_predict(
        baseline_model, development_features, development_labels, cv=folds
    )
    # Calc precision, recal, f1 score and support
    report = classification_report(
        development_labels, predictions, output_dict=True, zero_division=0
    )
    # each class has own row
    report_table = pd.DataFrame(report).T
    report_table.to_csv(results_dir / 'baseline_per_class.csv')

    # comparis actual classes with predicted classes R:A C:P
    class_names = sorted(labels.unique())
    matrix = confusion_matrix(
        development_labels, predictions, labels=class_names
    )
    
    confusion_table = pd.DataFrame(matrix, index=class_names, columns=class_names)
    confusion_table.to_csv(results_dir / 'baseline_confusion.csv')

    # Save information needed to reproduce the experiment
    data_checksum = hashlib.sha256(data_path.read_bytes()).hexdigest() # Makes checksum for retesting
    metadata = {
        'seed': SEED,
        'development_rows': len(development_ids),
        'test_rows': len(test_ids),
        'features': list(features.columns),
        'data_sha256': data_checksum,
        'python': platform.python_version(),
        'sklearn': sklearn.__version__,
        'baseline_params': baseline_model.get_params()['model'].get_params(),
        'test_evaluated': False,
        'command': 'python src/baseline.py',
    }
    metadata_path = results_dir / 'baseline_metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2))

    # Print the results
    summary = experiment_log.groupby('model')[list(scoring)].agg(['mean', 'std'])
    print(summary.to_string()) # Calcs avg performand and std. devi
   
    saved_report = pd.read_csv(results_dir / 'baseline_per_class.csv')
    print(saved_report.to_string(index=False))
    print(len(development_ids), len(test_ids))


if __name__ == '__main__':
    main()
