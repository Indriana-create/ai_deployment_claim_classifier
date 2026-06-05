
import streamlit as st
import joblib
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="Claim Classifier AI",
    page_icon="🤖",
    layout="centered"
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "claim_classifier.joblib"
    return joblib.load(model_path)

model = load_model()

def predict_claim(text: str):
    if not text or not text.strip():
        return "input_kosong", 0.0

    proba = model.predict_proba([text])[0]
    classes = model.classes_
    best_idx = int(np.argmax(proba))
    return classes[best_idx], float(proba[best_idx])

st.title("🤖 Claim Classifier AI")
st.write("Demo sederhana AI Deployment untuk memprediksi apakah klaim reimbursement normal atau perlu review.")

with st.expander("Contoh input"):
    st.write("- Claim makan siang meeting internal nominal 75000")
    st.write("- Claim hotel mewah 3 malam nominal 4500000 tanpa approval")
    st.write("- Upload struk yang sama dua kali dengan nominal berbeda")

text = st.text_area(
    "Masukkan teks klaim:",
    height=140,
    placeholder="Contoh: Claim hotel 3 malam nominal 4000000 tanpa approval manager"
)

if st.button("Prediksi"):
    label, confidence = predict_claim(text)

    if label == "input_kosong":
        st.warning("Mohon masukkan teks klaim terlebih dahulu.")
    else:
        st.subheader("Hasil Prediksi")
        st.metric("Label", label)
        st.metric("Confidence", f"{confidence:.2%}")

        if label == "perlu_review":
            st.error("Klaim ini sebaiknya dicek manual oleh reviewer.")
        else:
            st.success("Klaim terlihat normal berdasarkan model sederhana.")

st.divider()
st.caption("Catatan: Ini adalah demo edukasi. Untuk production, gunakan dataset lebih besar, evaluasi ketat, monitoring, dan human review.")
