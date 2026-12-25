# Npontu ISS ML Inference API

End-to-end machine learning pipeline and REST API built with Python, `scikit-learn` (Breast Cancer Wisconsin dataset), `joblib`, `FastAPI`, and `uvicorn`.

## Files
- `train.py` — Trains and evaluates a `StandardScaler` + `LogisticRegression` pipeline and saves `model.joblib`
- `app.py` — FastAPI service exposing `GET /health` and `POST /predict` (30 numeric features)
- `model.joblib` — Serialized pipeline artifact
- `requirements.txt` — Project dependencies

## Performance (20% Stratified Test Set)
- **Accuracy:** 98% (0.98)
- **ROC-AUC:** 0.9954

## Run Locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```
Open `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)` to test the endpoints interactively.
