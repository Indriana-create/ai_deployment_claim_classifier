
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path

app = FastAPI(
    title="Claim Classifier API",
    description="API sederhana untuk AI Deployment hands-on",
    version="1.0.0"
)

model_path = Path(__file__).parent / "claim_classifier.joblib"
model = joblib.load(model_path)

class ClaimRequest(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "ok", "message": "Claim Classifier API is running"}

@app.post("/predict")
def predict(request: ClaimRequest):
    text = request.text

    if not text or not text.strip():
        return {
            "label": "input_kosong",
            "confidence": 0.0,
            "message": "Mohon masukkan teks klaim."
        }

    proba = model.predict_proba([text])[0]
    classes = model.classes_
    best_idx = int(np.argmax(proba))

    return {
        "label": classes[best_idx],
        "confidence": float(proba[best_idx]),
        "all_scores": {classes[i]: float(proba[i]) for i in range(len(classes))}
    }
