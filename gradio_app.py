
import gradio as gr
import joblib
import numpy as np
from pathlib import Path

model_path = Path(__file__).parent / "claim_classifier.joblib"
model = joblib.load(model_path)

def classify_claim(text):
    if not text or not text.strip():
        return {"input_kosong": 1.0}

    proba = model.predict_proba([text])[0]
    classes = model.classes_
    return {classes[i]: float(proba[i]) for i in range(len(classes))}

demo = gr.Interface(
    fn=classify_claim,
    inputs=gr.Textbox(
        label="Teks Klaim",
        lines=5,
        placeholder="Contoh: Claim hotel 3 malam nominal 4000000 tanpa approval manager"
    ),
    outputs=gr.Label(num_top_classes=2, label="Hasil Prediksi"),
    title="Claim Classifier AI",
    description="Demo AI Deployment menggunakan Gradio. Model memprediksi klaim normal atau perlu review.",
    examples=[
        ["Claim makan siang meeting internal nominal 75000"],
        ["Claim hotel mewah 3 malam nominal 4500000 tanpa approval"],
        ["Upload struk yang sama dua kali dengan nominal berbeda"]
    ]
)

if __name__ == "__main__":
    demo.launch()
