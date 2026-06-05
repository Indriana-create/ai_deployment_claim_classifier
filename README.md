
# Claim Classifier AI Deployment

Project hands-on untuk belajar AI Deployment dari model sederhana menjadi aplikasi web dan API.

## Fitur

- Training model klasifikasi teks sederhana
- Streamlit app
- Gradio app
- FastAPI endpoint
- Template requirements.txt dan Dockerfile

## Struktur Project

```text
ai_deployment_claim_classifier/
├── app.py
├── gradio_app.py
├── api.py
├── claim_classifier.joblib
├── requirements.txt
├── README.md
├── Dockerfile
└── .gitignore
```

## Install

```bash
pip install -r requirements.txt
```

## Jalankan Streamlit

```bash
streamlit run app.py
```

## Jalankan Gradio

```bash
python gradio_app.py
```

## Jalankan FastAPI

```bash
uvicorn api:app --reload
```

Buka dokumentasi API:

```text
http://127.0.0.1:8000/docs
```

## Catatan

Project ini dibuat untuk edukasi. Untuk production, lakukan:

- validasi dataset
- evaluasi model yang lebih serius
- monitoring performa
- logging
- security review
- human approval untuk keputusan sensitif
