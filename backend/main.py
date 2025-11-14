from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
import json
import pandas as pd

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("regression_pipeline.pkl")

with open("metrics.json", "r") as f:
    metrics = json.load(f)

class Input(BaseModel):
    x1: float
    x2: float
    x3: float

class Output(BaseModel):
    prediction: float
    test_mse: float
    test_r2: float

@app.get("/")
def home():
    return {"Message":"Welcome"}

@app.post("/predict", response_model=Output)
def predict(data: Input):
    arr = np.array([[data.x1, data.x2, data.x3]])
    df = pd.DataFrame([{
        "x1": data.x1,
        "x2": data.x2,
        "x3": data.x3
    }])
    pred = model.predict(df)
    return Output(
        prediction=pred,
        test_mse=metrics["mse"],
        test_r2=metrics["r2"]
    )