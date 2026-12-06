
import joblib
import pandas as pd

from typing import Literal, Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field


# 1. Initialize FastAPI
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Predict whether a Titanic passenger survived.",
    version="1.0.0"
)


# 2. Load trained model
model = joblib.load("model.joblib")


# 3. Define input validation
class PassengerInput(BaseModel):

    Pclass: int = Field(ge=1, le=3)
    Sex: Literal["male", "female"]
    Age: Optional[float] = Field(default=None, gt=0, le=100)
    SibSp: int = Field(default=0, ge=0)
    Parch: int = Field(default=0, ge=0)
    Fare: float = Field(ge=0)
    Embarked: Optional[Literal["C", "Q", "S"]] = None


# 4. Home endpoint
@app.get("/")
def home():

    return {
        "message": "Titanic Survival Prediction API is running"
    }


# 5. Prediction endpoint
@app.post("/predict")
def predict(data: PassengerInput):

    # Convert input into DataFrame
    input_data = pd.DataFrame([data.model_dump()])

    # Predict survival
    prediction = int(model.predict(input_data)[0])

    # Get prediction probabilities
    probabilities = model.predict_proba(input_data)[0]

    # Get confidence of predicted class
    confidence = float(probabilities[prediction])

    # Prepare response
    return {
        "prediction": (
            "Survived" if prediction == 1
            else "Did not survive"
        ),
        "confidence": round(confidence, 4)
    }
