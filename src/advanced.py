from pathlib import Path
import json, itertools
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
# Locate the project root relative to this script.
R=Path(__file__).resolve().parents[1]
# Train and compare models using the saved development/test partitions.
def main():
 # Load the raw data and column names, remove absolute Y coordinates, encode the seven target classes, and recover the original split masks. The test mask is excluded from tuning.
 d=pd.read_csv(R/'data/Faults.NNA',sep=r'\s+',header=None,names=(R/'data/Faults27x7_var').read_text().split()); X=d.iloc[:,:27].drop(columns=['Y_Minimum','Y_Maximum']); enc=LabelEncoder(); y=enc.fit_transform(d.iloc[:,27:].idxmax(axis=1).replace({'K_Scatch':'K_Scratch'})); s=pd.read_csv(R/'results/splits.csv'); dev=s.partition.eq('development').to_numpy(); test=~dev; fold=s.cv_fold.to_numpy(); records=[]
 # Calculate macro F1 (equal weight per class), overall accuracy, and mean class recall.
 def scores(a,b): return dict(macro_f1=f1_score(a,b,average='macro'),accuracy=accuracy_score(a,b),balanced_accuracy=balanced_accuracy_score(a,b))
 # Generate all eight combinations of tree depth, learning rate, and number of trees.
 configs=[dict(max_depth=a,learning_rate=b,n_estimators=c) for a,b,c in itertools.product([3,5],[.05,.15],[100,250])]
 # Create a fresh XGBoost classifier with fixed randomness and histogram-based trees.
 def model(p): return XGBClassifier(**p,random_state=42,n_jobs=2,eval_metric='mlogloss',tree_method='hist')
 # Evaluate every configuration on the same five development folds.
 for i,p in enumerate(configs):
  for k in range(5):
   # Train on four development folds and predict the remaining fold; record settings and validation scores.
   tr=dev&(fold!=k); va=dev&(fold==k); m=model(p).fit(X[tr],y[tr]); records.append(dict(config=i,fold=k,**p,**scores(y[va],m.predict(X[va]))))
 # Save fold results and averages, select the highest validation macro F1, and compare it with the previously recorded logistic baseline before accessing test scores.
 log=pd.DataFrame(records); log.to_csv(R/'results/advanced_cv.csv',index=False); means=log.groupby('config')[['macro_f1','accuracy','balanced_accuracy']].mean(); means.to_csv(R/'results/advanced_summary.csv'); best=int(means.macro_f1.idxmax()); base=make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,C=1,random_state=42)); baseline_cv=pd.read_csv(R/'results/experiment_log.csv').query("model=='logistic_regression'").macro_f1.mean(); winner='xgboost' if means.loc[best,'macro_f1']>baseline_cv else 'logistic'; (R/'results/selection.json').write_text(json.dumps(dict(best_config=best,params=configs[best],winner=winner),indent=2)); out=[]
 # Fit both locked models on all development rows for the final comparison.
 for name,m in [('logistic',base),('xgboost',model(configs[best]))]:
  # Evaluate on reserved test rows and save overall scores, per-class metrics, and confusion matrices.
  m.fit(X[dev],y[dev]); pred=m.predict(X[test]); out.append(dict(model=name,**scores(y[test],pred))); pd.DataFrame(classification_report(y[test],pred,target_names=enc.classes_,output_dict=True,zero_division=0)).T.to_csv(R/f'results/{name}_test_classes.csv'); pd.DataFrame(confusion_matrix(y[test],pred),index=enc.classes_,columns=enc.classes_).to_csv(R/f'results/{name}_test_confusion.csv');
  # Only save the model selected using validation results, not the test results.
  if name==winner:
   # Bundle the fitted model with class labels and feature order for the API; prepare subgroup evaluation.
   joblib.dump(dict(model=m,classes=enc.classes_,features=list(X.columns)),R/'models/final.joblib'); groups=[]; xt=X[test]; yt=y[test];
   # Group test rows by steel type and thickness; use the development median as the thickness cutoff.
   for col,vals in [('steel_type',xt['TypeOfSteel_A300'].to_numpy()),('thickness',np.where(xt['Steel_Plate_Thickness']<=X[dev]['Steel_Plate_Thickness'].median(),'low','high'))]:
    for v in np.unique(vals):
     # Calculate metrics separately for each subgroup using its test predictions.
     mask=vals==v; groups.append(dict(group=col,value=v,n=int(mask.sum()),**scores(yt[mask],pred[mask])))
   # Save subgroup results for the limitations and impact analysis.
   pd.DataFrame(groups).to_csv(R/'results/subgroups.csv',index=False)
 # Save the final test comparison and print a summary.
 pd.DataFrame(out).to_csv(R/'results/test_scores.csv',index=False); print(means, winner, out)
# Run training only when this file is executed directly.
if __name__=='__main__': main()
