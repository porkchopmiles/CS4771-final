from pathlib import Path
import joblib,pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
# Load the saved model bundle once at startup. Only load trusted joblib files.
bundle=joblib.load(Path(__file__).resolve().parents[1]/'models/final.joblib')
# Create the FastAPI application.
app=FastAPI()
# Define the request schema: a mapping of feature names to numeric values.
class Input(BaseModel):
    features: dict[str,float]
# Expose a POST endpoint for classification.
@app.post('/predict')
def predict(body:Input):
    # Retrieve the exact feature names and ordering used during training.
    names=bundle['features']
    # Reject requests with missing or unexpected feature names.
    if set(body.features)!=set(names): raise HTTPException(422,'Supply exactly the 25 model features')
    # Build a one-row DataFrame in training feature order, regardless of request order.
    x=pd.DataFrame([[body.features[n] for n in names]],columns=names)
    # Predict the encoded class and map it back to the human-readable defect name.
    return {'defect':str(bundle['classes'][bundle['model'].predict(x)[0]])}
