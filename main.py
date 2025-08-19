# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load trained model at startup
try:
    model = joblib.load("model.pkl")
except Exception as e:
    raise RuntimeError("Model file not found. Run model_training.py first!") from e

app = FastAPI(title="Iris Classification API", description="FastAPI ML Model Inference Example")

# Input schema
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Output schema
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

# Label mapping
iris_classes = {0: "setosa", 1: "versicolor", 2: "virginica"}

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris Classification API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[input_data.sepal_length,
                              input_data.sepal_width,
                              input_data.petal_length,
                              input_data.petal_width]])
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features).max()
        return PredictionOutput(prediction=iris_classes[prediction], confidence=float(proba))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestClassifier",
        "problem_type": "Classification",
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        "classes": list(iris_classes.values())
    }
