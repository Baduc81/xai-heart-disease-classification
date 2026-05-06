"""Pydantic schemas for FastAPI contracts."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Union

from pydantic import BaseModel, Field


class UserInput(BaseModel):
    """Raw user clinical input."""

    age: float
    gender: Union[str, int]
    height: float
    weight: float
    systolic: float
    diastolic: float
    cholesterol: Union[str, int]
    glucose: Union[str, int]
    smoke: Union[bool, str, int]
    alcohol: Union[bool, str, int]
    physical_activity: Union[bool, str, int]


class PredictRequest(BaseModel):
    """Request payload for prediction."""

    model_name: str = Field(default="xgboost", alias="model")
    user_input: UserInput

    model_config = {"populate_by_name": True}


class ExplainLocalRequest(BaseModel):
    """Request payload for local explainability."""

    model_name: str = Field(default="xgboost", alias="model")
    user_input: UserInput
    num_points: int = Field(default=5, ge=2, le=30)

    model_config = {"populate_by_name": True}


class ShapContributionItem(BaseModel):
    feature: str
    value: float


class LimeContributionItem(BaseModel):
    feature_rule: str
    value: float


class ExplainLLMRequest(BaseModel):
    """Request payload for LLM explanation endpoint."""

    model_name: str = Field(default="xgboost", alias="model")
    audience: Literal["patient", "doctor"] = "patient"
    user_input: UserInput

    prediction_label: str
    prediction_prob: float
    model_feature_values: Dict[str, Any]

    shap_contributions: List[ShapContributionItem]
    lime_contributions: List[LimeContributionItem]
    ice_payload: Dict[str, Any]

    model_config = {"populate_by_name": True}


class APIStatusResponse(BaseModel):
    status: str
    message: str


class GenericResponse(BaseModel):
    """Generic dictionary response wrapper."""

    data: Dict[str, Any]
