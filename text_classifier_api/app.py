
import joblib

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(
    title="SMS Spam Classification API",
    description="Classify incoming text messages using Machine Learning",
    version="1.0.0"
)


# Load trained model

MODEL_PATH = Path("models/spam_classifier.pkl")

model = joblib.load(MODEL_PATH)


# Request schema

class TextRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=5000
    )


# Response schema

class TextResponse(BaseModel):
    message: str
    prediction: str
    confidence: float


@app.get("/")
def home():

    return {
        "message": "SMS Spam Classification API is running"
    }


@app.post("/classify-text", response_model=TextResponse)
def classify_text(request: TextRequest):

    message = request.message

    # Predict label

    prediction = model.predict([message])[0]

    # Get class probabilities

    probabilities = model.predict_proba([message])[0]

    class_index = list(model.classes_).index(prediction)

    confidence = probabilities[class_index]

    return {
        "message": message,
        "prediction": prediction,
        "confidence": round(float(confidence), 4)
    }
