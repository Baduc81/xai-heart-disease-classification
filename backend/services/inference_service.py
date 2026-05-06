"""Inference orchestration service for FastAPI and Streamlit."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple
from uuid import uuid4

import joblib
import pandas as pd

from backend.config import ICE_FEATURES, MODEL_FEATURE_NAMES
from backend.data import prepare_model_input
from backend.explainers import ICEExplainer, LIMEExplainer, LLMExplainer, SHAPExplainer
from backend.models import Predictor
from backend.utils import format_ice_payload_for_llm, format_shap_contributions, get_logger, normalize_user_input

logger = get_logger(__name__)


class InferenceService:
    """Coordinates model prediction and explainability pipelines."""

    ROOT_DIR = Path(__file__).resolve().parents[2]
    CHECKPOINT_DIR = ROOT_DIR / "backend" / "models" / "checkpoints"
    OUTPUT_DIR = ROOT_DIR / "backend" / "outputs" / "explanations" / "api"

    LLM_FALLBACK_MESSAGE = (
        "LLM explanation is temporarily unavailable. "
        "Showing model-based explanation (SHAP/LIME/ICE) only."
    )

    def __init__(self) -> None:
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    @lru_cache(maxsize=4)
    def _load_model(model_name: str):
        model_path = InferenceService.CHECKPOINT_DIR / f"{model_name}.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        return joblib.load(model_path)

    @staticmethod
    @lru_cache(maxsize=1)
    def _load_train_data() -> pd.DataFrame:
        train_data_path = InferenceService.CHECKPOINT_DIR / "train_data.pkl"
        if not train_data_path.exists():
            raise FileNotFoundError(f"Train data checkpoint not found: {train_data_path}")
        return joblib.load(train_data_path)

    @staticmethod
    def _to_float_dict(input_dict: Dict[str, Any]) -> Dict[str, float]:
        return {str(k): float(v) for k, v in input_dict.items()}

    def _normalize_and_prepare(self, user_input: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
        normalized_input = normalize_user_input(user_input)
        model_input = prepare_model_input(normalized_input, expected_columns=MODEL_FEATURE_NAMES)
        return normalized_input, model_input

    def health(self) -> Dict[str, Any]:
        model_files = sorted(p.stem for p in self.CHECKPOINT_DIR.glob("*.pkl") if p.stem != "train_data")
        train_data_exists = (self.CHECKPOINT_DIR / "train_data.pkl").exists()
        return {
            "status": "ok",
            "checkpoint_dir": str(self.CHECKPOINT_DIR),
            "available_models": model_files,
            "train_data_available": train_data_exists,
        }

    def predict(self, model_name: str, user_input: Dict[str, Any]) -> Dict[str, Any]:
        model = self._load_model(model_name)
        predictor = Predictor(model)

        normalized_input, model_input = self._normalize_and_prepare(user_input)
        prediction = predictor.predict_single(model_input)

        return {
            "model": model_name,
            "prediction": prediction,
            "normalized_input": normalized_input.iloc[0].to_dict(),
            "model_input": model_input.iloc[0].to_dict(),
        }

    def explain_local(self, model_name: str, user_input: Dict[str, Any], num_points: int = 5) -> Dict[str, Any]:
        model = self._load_model(model_name)
        train_data = self._load_train_data()

        predictor = Predictor(model)
        normalized_input, model_input = self._normalize_and_prepare(user_input)
        prediction = predictor.predict_single(model_input)

        shap_explainer = SHAPExplainer(model, X_train=train_data)
        lime_explainer = LIMEExplainer(X_train=train_data, feature_names=list(train_data.columns))
        ice_explainer = ICEExplainer(model)

        shap_result = shap_explainer.explain_single(model_input)
        shap_top = format_shap_contributions(shap_result["contributions"], top_n=None)

        lime_result = lime_explainer.explain(
            model_input,
            model.predict_proba,
            num_features=model_input.shape[1],
        )

        run_id = uuid4().hex[:12]
        output_dir = self.OUTPUT_DIR / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        shap_force_path = shap_explainer.plot_force(
            model_input,
            save_path=str(output_dir / "shap_force.html"),
        )
        shap_waterfall_path = shap_explainer.plot_waterfall(
            model_input,
            save_path=str(output_dir / "shap_waterfall.png"),
            show=False,
        )
        lime_html_path = lime_explainer.plot_html(
            model_input,
            model.predict_proba,
            num_features=model_input.shape[1],
            save_path=str(output_dir / "lime_explanation.html"),
        )

        ice_results = ice_explainer.explain_features(
            model_input_row=model_input,
            feature_names=ICE_FEATURES,
            train_data=train_data,
            num_points=num_points,
        )

        ice_plot_paths: Dict[str, str] = {}
        for feature_name in ICE_FEATURES:
            feature_path = output_dir / f"ice_{feature_name}.png"
            ice_plot_paths[feature_name] = ice_explainer.plot_feature(
                ice_results[feature_name],
                save_path=str(feature_path),
                title=f"ICE - {feature_name}",
            )

        ice_payload = format_ice_payload_for_llm(ice_results, top_n=3)

        shap_contributions = [
            {"feature": feature, "value": float(value)}
            for feature, value in shap_top
        ]
        lime_contributions = [
            {"feature_rule": feature_rule, "value": float(value)}
            for feature_rule, value in lime_result["explanation_list"]
        ]

        return {
            "model": model_name,
            "prediction": prediction,
            "normalized_input": normalized_input.iloc[0].to_dict(),
            "model_input": model_input.iloc[0].to_dict(),
            "artifact_dir": str(output_dir),
            "shap": {
                "base_value": float(shap_result["base_value"]),
                "contributions": self._to_float_dict(shap_result["contributions"]),
                "contributions_sorted": shap_contributions,
                "force_plot_path": str(shap_force_path),
                "waterfall_plot_path": str(shap_waterfall_path),
            },
            "lime": {
                "explanation_list": lime_contributions,
                "explanation_dict": self._to_float_dict(lime_result["explanation_dict"]),
                "html_path": str(lime_html_path),
            },
            "ice": {
                "results": ice_results,
                "plot_paths": ice_plot_paths,
                "payload_for_llm": ice_payload,
            },
        }

    def explain_llm(
        self,
        user_input: Dict[str, Any],
        model_name: str,
        audience: str,
        prediction_label: str,
        prediction_prob: float,
        model_feature_values: Dict[str, Any],
        shap_contributions: List[Dict[str, Any]],
        lime_contributions: List[Dict[str, Any]],
        ice_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        llm_explainer = LLMExplainer()
        normalized_input = normalize_user_input(user_input)

        shap_pairs = [
            (item.get("feature", "unknown"), float(item.get("value", 0.0)))
            for item in shap_contributions
        ]
        lime_pairs = [
            (item.get("feature_rule", "unknown"), float(item.get("value", 0.0)))
            for item in lime_contributions
        ]

        llm_text = llm_explainer.explain_prediction(
            raw_input=normalized_input,
            model_feature_values=model_feature_values,
            prediction_label=prediction_label,
            prediction_prob=float(prediction_prob),
            shap_contributions=shap_pairs,
            lime_contributions=lime_pairs,
            ice_payload=ice_payload,
            audience=audience,
            top_n=len(shap_pairs) if shap_pairs else 5,
        )

        is_fallback = (
            not llm_text
            or llm_text.startswith("LLM explanation")
            or llm_text.startswith("Error:")
            or llm_text.startswith("LLM explanation error")
        )

        if is_fallback:
            logger.warning("LLM explanation fallback used")
            return {
                "status": "fallback",
                "audience": audience,
                "message": self.LLM_FALLBACK_MESSAGE,
                "explanation": self.LLM_FALLBACK_MESSAGE,
            }

        return {
            "status": "ok",
            "audience": audience,
            "message": "LLM explanation generated successfully",
            "explanation": llm_text,
        }
