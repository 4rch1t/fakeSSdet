# forgeML – Customer Churn Prediction

This project trains a churn model on the Telco Customer Churn dataset and provides a simple frontend UI to:

- Predict churn (**Yes/No**)
- Show **churn probability**
- Show **key factors influencing churn**
- Categorize customers into **Low / Medium / High Risk**

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model

```bash
python -m churn_model.train
```

Artifacts are saved to `artifacts/`:
- `artifacts/churn_model.joblib`
- `artifacts/churn_model_meta.json`

## Run the backend + frontend (FastAPI + static UI)

```bash
uvicorn churn_api.api:app --reload
```

