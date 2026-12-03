from pathlib import Path
from typing import Literal
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model_pipeline.joblib"
DOC_PATH = ROOT / "documentation"
COMPARISON_PATH = DOC_PATH / "model_comparison.csv"
IMPORTANCE_PATH = DOC_PATH / "permutation_importance.csv"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

app = FastAPI(
    title="ReturnSense Intelligence API",
    version="2.0.0",
    description="E-commerce return-risk inference and model evaluation endpoints."
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

model = None
model_load_error = None
try:
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
except Exception as exc:
    model_load_error = str(exc)
    print("Could not load model:", exc)


class PredictionInput(BaseModel):
    customer_age: int = Field(ge=10, le=100)
    product_price: float = Field(gt=0)
    discount_percent: float = Field(ge=0, le=100)
    product_rating: float = Field(ge=0, le=5)
    past_purchase_count: int = Field(ge=0)
    past_return_rate: float = Field(ge=0, le=1)
    delivery_delay_days: float
    session_length_minutes: float = Field(ge=0)
    num_product_views: int = Field(ge=0)
    device_type: Literal["mobile", "desktop", "tablet"]
    product_category: Literal["beauty", "clothing", "electronics", "home", "sports", "toys"]
    shipping_method: Literal["standard", "express", "same_day"]
    payment_method: Literal["paypal", "credit_card", "debit_card", "apple_pay"]
    used_coupon: Literal[0, 1]


@app.get("/")
def root():
    return {"project": "ReturnSense", "version": "2.0.0", "docs": "/docs"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": get_metadata().get("model_name", "Not trained"),
        "model_load_error": model_load_error
    }


def get_metadata():
    if METADATA_PATH.exists():
        try:
            return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


@app.get("/project-summary")
def project_summary():
    metadata = get_metadata()
    return {
        "project": "E-Commerce Product Return Prediction",
        "target": "returned",
        "target_classes": {"0": "No Return", "1": "Return"},
        "model_loaded": model is not None,
        "final_model": metadata.get("model_name", "Not trained"),
        "metrics": metadata.get("metrics", {}),
        "dataset": metadata.get("dataset", {
            "training_records": 200000,
            "columns": 16,
            "input_features": 14
        }),
        "cv": metadata.get("cross_validation", {}),
        "best_parameters": metadata.get("best_parameters", {}),
        "confusion_matrix": metadata.get("confusion_matrix", {}),
        "error_counts": metadata.get("error_counts", {})
    }


@app.get("/model-comparison")
def model_comparison():
    if not COMPARISON_PATH.exists():
        return {"available": False, "message": "Model comparison file not found. Run the training workflow first.", "models": []}
    try:
        df = pd.read_csv(COMPARISON_PATH)
        df = df.astype(object).where(pd.notna(df), None)
        return {
            "available": True,
            "selection_basis": "Validation F1-score",
            "models": df.to_dict(orient="records")
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read model comparison: {exc}")


@app.get("/feature-importance")
def feature_importance():
    if not IMPORTANCE_PATH.exists():
        return {"available": False, "features": []}
    try:
        df = pd.read_csv(IMPORTANCE_PATH).head(15)
        return {"available": True, "method": "Permutation importance (validation data)", "features": df.to_dict(orient="records")}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not read feature importance: {exc}")


@app.post("/predict")
def predict(payload: PredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Saved model not found. Run python train_model.py first.")
    try:
        row = pd.DataFrame([payload.model_dump()])
        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][1])
        return {
            "prediction": prediction,
            "label": "Return" if prediction == 1 else "No Return",
            "return_probability": round(probability, 4),
            "confidence_percent": round(max(probability, 1 - probability) * 100, 2),
            "message": "The model estimates a higher likelihood of return." if prediction == 1
                       else "The model estimates a lower likelihood of return."
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")
