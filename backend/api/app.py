"""FastAPI app exposing model prediction and explainability endpoints."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI, HTTPException

from backend.api.schemas import ExplainLLMRequest, ExplainLocalRequest, PredictRequest
from backend.services import InferenceService

app = FastAPI(
    title="XAI Cardiovascular Risk API",
    version="1.0.0",
    description="Local API for cardiovascular prediction and explainability",
)

service = InferenceService()
ALLOWED_MODELS = {"logistic_regression", "decision_tree", "xgboost"}


@app.get("/health")
def health() -> Dict[str, Any]:
    """Health check and model availability."""
    try:
        return service.health()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/metadata/input-schema")
def input_schema() -> Dict[str, Any]:
    """Input contract metadata for frontend form generation."""
    return {
        "required_fields": [
            "age",
            "gender",
            "height",
            "weight",
            "systolic",
            "diastolic",
            "cholesterol",
            "glucose",
            "smoke",
            "alcohol",
            "physical_activity",
        ],
        "allowed_models": sorted(ALLOWED_MODELS),
        "audiences": ["patient", "doctor"],
        "categories": {
            "gender": ["female", "male", 0, 1, 2],
            "cholesterol": [1, 2, 3],
            "glucose": [1, 2, 3],
            "binary": [0, 1, True, False, "yes", "no"],
        },
    }


@app.post("/predict")
def predict(payload: PredictRequest) -> Dict[str, Any]:
    """Return only prediction data for fast initial response."""
    model_name = payload.model_name
    if model_name not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model '{model_name}'")

    try:
        return service.predict(model_name=model_name, user_input=payload.user_input.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/explain/local")
def explain_local(payload: ExplainLocalRequest) -> Dict[str, Any]:
    """Return SHAP/LIME/ICE local explainability outputs."""
    model_name = payload.model_name
    if model_name not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model '{model_name}'")

    try:
        return service.explain_local(
            model_name=model_name,
            user_input=payload.user_input.model_dump(),
            num_points=payload.num_points,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/explain/llm")
def explain_llm(payload: ExplainLLMRequest) -> Dict[str, Any]:
    """Return audience-specific LLM narrative explanation."""
    model_name = payload.model_name
    if model_name not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail=f"Unsupported model '{model_name}'")

    try:
        return service.explain_llm(
            user_input=payload.user_input.model_dump(),
            model_name=model_name,
            audience=payload.audience,
            prediction_label=payload.prediction_label,
            prediction_prob=payload.prediction_prob,
            model_feature_values=payload.model_feature_values,
            shap_contributions=[item.model_dump() for item in payload.shap_contributions],
            lime_contributions=[item.model_dump() for item in payload.lime_contributions],
            ice_payload=payload.ice_payload,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
