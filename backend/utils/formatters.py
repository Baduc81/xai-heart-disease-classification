"""Formatting utilities for output presentation."""

from typing import Dict, List, Tuple, Any
import pandas as pd


def format_prediction_result(
    prediction_label: str,
    prediction_prob: float,
    raw_input: pd.DataFrame,
    bmi: float,
) -> Dict[str, Any]:
    """
    Format prediction result for presentation.
    
    Args:
        prediction_label: Predicted label ('Disease' or 'No Disease')
        prediction_prob: Prediction probability
        raw_input: Raw input DataFrame
        bmi: Calculated BMI
    
    Returns:
        Dict with formatted result
    """
    return {
        "label": prediction_label,
        "probability": float(prediction_prob),
        "probability_percent": float(prediction_prob * 100),
        "bmi": float(bmi),
        "input": raw_input.to_dict(orient="records")[0],
    }


def format_shap_contributions(
    shap_dict: Dict[str, float],
    top_n: int = None,
) -> List[Tuple[str, float]]:
    """
    Format SHAP contributions (sorted by absolute value).
    
    Args:
        shap_dict: Dictionary of feature -> SHAP value
        top_n: Number of top features to return (None = all)
    
    Returns:
        List of (feature_name, shap_value) tuples, sorted by abs value
    """
    items = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
    return items if top_n is None else items[:top_n]


def format_lime_contributions(
    lime_list: List[Tuple[str, float]],
) -> List[Tuple[str, float]]:
    """
    Format LIME contributions for consistent display.
    
    Args:
        lime_list: List of (feature_description, contribution) from LIME
    
    Returns:
        Formatted list of contributions
    """
    formatted = []
    for feat_desc, value in lime_list:
        # Extract feature name from description (e.g., "age > 50" -> "age")
        feature_name = feat_desc.split()[0] if feat_desc else "unknown"
        formatted.append((feature_name, value))
    return formatted


def format_counterfactual_result(
    feature_name: str,
    cf_results: List[Dict],
    base_prediction_prob: float,
) -> Dict[str, Any]:
    """
    Format counterfactual analysis results.
    
    Args:
        feature_name: Feature being analyzed
        cf_results: List of counterfactual results
        base_prediction_prob: Original prediction probability
    
    Returns:
        Formatted result dictionary
    """
    values = [row["value"] for row in cf_results]
    probs = [row["prediction_prob"] for row in cf_results]
    
    return {
        "feature": feature_name,
        "base_prediction_prob": float(base_prediction_prob),
        "values": values,
        "probabilities": probs,
        "results": cf_results,
    }


def format_ice_payload_for_llm(
    ice_results: Dict[str, Dict[str, Any]],
    top_n: int = 3,
) -> Dict[str, Any]:
    """
    Format ICE outputs into a compact payload for LLM prompting.

    The payload includes:
    - Per-feature ICE points (value -> predicted probability)
    - Feature-level trend summary
    - Top features that increase/decrease risk the most

    Args:
        ice_results: Output of ICEExplainer.explain_features().
        top_n: Number of top increasing/decreasing features to include.

    Returns:
        Dictionary ready to inject directly into an LLM prompt.

    Example input:
        {
            "age": {
                "feature": "age",
                "base_prediction_prob": 0.31,
                "trend": "increase",
                "points": [
                    {"value": 30.0, "prediction_prob": 0.20, "delta_from_base": -0.11},
                    {"value": 60.0, "prediction_prob": 0.43, "delta_from_base": 0.12}
                ],
                "min_prediction_prob": 0.20,
                "max_prediction_prob": 0.43,
                "range_delta": 0.23,
            }
        }

    Example output:
        {
            "feature_summaries": [
                {
                    "feature": "age",
                    "trend": "increase",
                    "base_prediction_prob": 0.31,
                    "max_increase_from_base": 0.12,
                    "max_decrease_from_base": 0.11,
                    "range_delta": 0.23,
                    "points": [...]
                }
            ],
            "top_risk_increase_features": [...],
            "top_risk_decrease_features": [...]
        }
    """
    feature_summaries: List[Dict[str, Any]] = []

    for feature, result in ice_results.items():
        points = result.get("points", [])
        if not points:
            continue

        probs = [float(p["prediction_prob"]) for p in points]
        base_prob = float(result.get("base_prediction_prob", probs[0]))

        max_prob = max(probs)
        min_prob = min(probs)

        feature_summary = {
            "feature": feature,
            "feature_type": result.get("feature_type", "unknown"),
            "trend": result.get("trend", "unknown"),
            "base_value": result.get("base_value"),
            "base_prediction_prob": base_prob,
            "max_prediction_prob": max_prob,
            "min_prediction_prob": min_prob,
            "max_increase_from_base": float(max_prob - base_prob),
            "max_decrease_from_base": float(base_prob - min_prob),
            "range_delta": float(max_prob - min_prob),
            "points": [
                {
                    "value": float(p["value"]),
                    "prediction_prob": float(p["prediction_prob"]),
                    "delta_from_base": float(p["delta_from_base"]),
                }
                for p in points
            ],
        }
        feature_summaries.append(feature_summary)

    top_risk_increase = sorted(
        feature_summaries,
        key=lambda x: x["max_increase_from_base"],
        reverse=True,
    )[:top_n]

    top_risk_decrease = sorted(
        feature_summaries,
        key=lambda x: x["max_decrease_from_base"],
        reverse=True,
    )[:top_n]

    return {
        "feature_summaries": feature_summaries,
        "top_risk_increase_features": top_risk_increase,
        "top_risk_decrease_features": top_risk_decrease,
    }
