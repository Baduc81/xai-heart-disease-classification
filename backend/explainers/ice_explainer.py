"""ICE explainer for feature-wise local sensitivity analysis."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.config import ICE_FEATURES
from backend.config import (
    ICE_NUM_POINTS_DEFAULT,
    ICE_TRAIN_LOWER_QUANTILE,
    ICE_TRAIN_UPPER_QUANTILE,
    ICE_LOCAL_PCT_BY_FEATURE,
    ICE_MIN_STEP_BY_FEATURE,
    ICE_STD_SCALE_BY_FEATURE,
    ICE_NUMERIC_VALID_MIN,
)
from backend.utils import get_logger

logger = get_logger(__name__)


class ICEExplainer:
    """Compute and visualize ICE (Individual Conditional Expectation) curves."""

    def __init__(self, model):
        """
        Initialize ICE explainer.

        Args:
            model: Trained model object with ``predict_proba`` method.

        Example input:
            model = joblib.load("backend/models/checkpoints/xgboost.pkl")

        Example output:
            ICEExplainer(model=<Pipeline ...>)
        """
        self.model = model

    def _predict_positive_prob(self, model_input_row: pd.DataFrame) -> float:
        """
        Predict positive-class probability for one sample.

        Args:
            model_input_row: Single-row DataFrame in model feature space.

        Returns:
            Probability of positive class (class index 1).

        Example input:
            model_input_row = pd.DataFrame([{...14 model features...}])

        Example output:
            0.3721
        """
        proba = self.model.predict_proba(model_input_row)
        return float(proba[0][1] if proba.shape[1] > 1 else proba[0][0])

    @staticmethod
    def _validate_single_row(model_input_row: pd.DataFrame) -> None:
        """
        Validate input is a single-row DataFrame.

        Args:
            model_input_row: DataFrame to validate.

        Raises:
            ValueError: If input has row count different from 1.

        Example input:
            pd.DataFrame([{"age": 48.0, "bmi": 28.4}])

        Example output:
            None
        """
        if len(model_input_row) != 1:
            raise ValueError(f"Expected 1 row, got {len(model_input_row)}")

    @staticmethod
    def _set_three_level_ohe(row_df: pd.DataFrame, base_feature: str, level: int) -> pd.DataFrame:
        """
        Set one-hot encoded 3-level feature to represent level 1/2/3.

        Mapping:
            level=1 -> *_2=0, *_3=0
            level=2 -> *_2=1, *_3=0
            level=3 -> *_2=0, *_3=1

        Args:
            row_df: Single-row model-input DataFrame.
            base_feature: Base feature name (``cholesterol`` or ``glucose``).
            level: Categorical level in {1, 2, 3}.

        Returns:
            Updated DataFrame copy.

        Example input:
            row_df columns include "cholesterol_2", "cholesterol_3"
            base_feature = "cholesterol"
            level = 3

        Example output:
            row_df["cholesterol_2"] == 0
            row_df["cholesterol_3"] == 1
        """
        if level not in {1, 2, 3}:
            raise ValueError("Three-level feature must be in {1, 2, 3}")

        out = row_df.copy()
        col_2 = f"{base_feature}_2"
        col_3 = f"{base_feature}_3"

        if col_2 not in out.columns or col_3 not in out.columns:
            raise ValueError(f"Missing one-hot columns for {base_feature}: {col_2}, {col_3}")

        out.loc[:, col_2] = 1 if level == 2 else 0
        out.loc[:, col_3] = 1 if level == 3 else 0
        return out

    def _feature_grid(
        self,
        model_input_row: pd.DataFrame,
        feature_name: str,
        train_data: Optional[pd.DataFrame] = None,
        num_points: int = ICE_NUM_POINTS_DEFAULT,
    ) -> List[float]:
        """
        Build ICE sweep values for one feature based on its type.

        For numeric features (age, bmi), the grid uses an adaptive local range:
        ``delta = max(current * pct, min_step, std_scale * train_std)``
        and then clamps ``[current-delta, current+delta]`` into train quantile bounds.

        Args:
            model_input_row: Single-row model-input DataFrame.
            feature_name: Feature in ``ICE_FEATURES``.
            train_data: Optional training data for numeric range estimation.
            num_points: Number of points for numeric features.

        Returns:
            Value list to sweep for ICE.

        Example input:
            feature_name = "age"
            num_points = 10

        Example output:
            [31.0, 35.2, 39.4, ..., 68.8]
        """
        if feature_name in {"cholesterol", "glucose"}:
            return [1, 2, 3]

        if feature_name in {"smoke", "alcohol", "physical_activity"}:
            return [0, 1]

        if feature_name not in {"age", "bmi"}:
            raise ValueError(f"Unsupported ICE feature: {feature_name}")

        if feature_name not in model_input_row.columns:
            raise ValueError(f"Column not found in model input: {feature_name}")

        current = float(model_input_row.iloc[0][feature_name])

        pct = float(ICE_LOCAL_PCT_BY_FEATURE.get(feature_name, 0.10))
        min_step = float(ICE_MIN_STEP_BY_FEATURE.get(feature_name, 1.0))
        std_scale = float(ICE_STD_SCALE_BY_FEATURE.get(feature_name, 0.5))
        valid_min = float(ICE_NUMERIC_VALID_MIN.get(feature_name, 0.0))

        delta_relative = abs(current) * pct
        delta_std = 0.0

        train_lo = float("-inf")
        train_hi = float("inf")

        if train_data is not None and feature_name in train_data.columns and len(train_data) > 5:
            train_col = train_data[feature_name].dropna().astype(float)
            if len(train_col) > 1:
                delta_std = std_scale * float(train_col.std(ddof=0))
            train_lo = float(np.quantile(train_col.values, ICE_TRAIN_LOWER_QUANTILE))
            train_hi = float(np.quantile(train_col.values, ICE_TRAIN_UPPER_QUANTILE))

        delta = max(delta_relative, min_step, delta_std)

        lo = current - delta
        hi = current + delta

        lo = max(lo, valid_min, train_lo)
        hi = min(hi, train_hi)

        # Ensure current value is always representable in grid.
        lo = min(lo, current)
        hi = max(hi, current)

        if hi < lo:
            lo = max(valid_min, current - min_step)
            hi = max(lo + 1e-6, current + min_step)

        if lo == hi:
            return [float(lo)]

        return [float(v) for v in np.linspace(lo, hi, num=max(2, num_points))]

    @staticmethod
    def _trend_direction(points: List[Dict[str, float]], eps: float = 1e-6) -> str:
        """
        Infer simple ICE trend direction from first/last points.

        Args:
            points: Ordered ICE points with ``prediction_prob`` key.
            eps: Numerical tolerance for flat trend.

        Returns:
            One of ``increase``, ``decrease``, ``flat``, ``non_monotonic``.

        Example input:
            points = [
                {"value": 20, "prediction_prob": 0.20},
                {"value": 30, "prediction_prob": 0.28},
                {"value": 40, "prediction_prob": 0.35},
            ]

        Example output:
            "increase"
        """
        if len(points) < 2:
            return "flat"

        probs = [float(p["prediction_prob"]) for p in points]
        diffs = np.diff(probs)

        non_negative = np.all(diffs >= -eps)
        non_positive = np.all(diffs <= eps)

        if non_negative and non_positive:
            return "flat"
        if non_negative:
            return "increase"
        if non_positive:
            return "decrease"
        return "non_monotonic"

    def explain_feature(
        self,
        model_input_row: pd.DataFrame,
        feature_name: str,
        train_data: Optional[pd.DataFrame] = None,
        num_points: int = ICE_NUM_POINTS_DEFAULT,
    ) -> Dict[str, Any]:
        """
        Compute ICE points for one feature by perturbing only that feature.

        Args:
            model_input_row: Single-row model-input DataFrame.
            feature_name: Feature name in ``ICE_FEATURES``.
            train_data: Optional training data for numeric ranges.
            num_points: Number of sweep points for numeric features.

        Returns:
            Dict with baseline probability, points, and trend stats.

        Example input:
            explain_feature(model_input, "age", train_data=train_df, num_points=10)

        Example output:
            {
                "feature": "age",
                "feature_type": "numeric",
                "base_value": 48.0,
                "base_prediction_prob": 0.31,
                "points": [
                    {"value": 32.0, "prediction_prob": 0.22, "delta_from_base": -0.09},
                    {"value": 36.0, "prediction_prob": 0.25, "delta_from_base": -0.06}
                ],
                "trend": "increase",
                "min_prediction_prob": 0.22,
                "max_prediction_prob": 0.45,
                "range_delta": 0.23
            }
        """
        self._validate_single_row(model_input_row)

        if feature_name not in ICE_FEATURES:
            raise ValueError(f"Feature '{feature_name}' is not in ICE_FEATURES")

        base_prob = self._predict_positive_prob(model_input_row)
        grid = self._feature_grid(model_input_row, feature_name, train_data=train_data, num_points=num_points)

        if feature_name in {"cholesterol", "glucose"}:
            feature_type = "categorical"
            base_col_2 = f"{feature_name}_2"
            base_col_3 = f"{feature_name}_3"
            if int(model_input_row.iloc[0][base_col_3]) == 1:
                base_value = 3
            elif int(model_input_row.iloc[0][base_col_2]) == 1:
                base_value = 2
            else:
                base_value = 1
        elif feature_name in {"smoke", "alcohol", "physical_activity"}:
            feature_type = "binary"
            base_value = int(model_input_row.iloc[0][feature_name])
        else:
            feature_type = "numeric"
            base_value = float(model_input_row.iloc[0][feature_name])

        points: List[Dict[str, float]] = []

        for value in grid:
            test_row = model_input_row.copy()

            if feature_name in {"cholesterol", "glucose"}:
                test_row = self._set_three_level_ohe(test_row, feature_name, int(value))
            elif feature_name in {"smoke", "alcohol", "physical_activity"}:
                test_row.loc[:, feature_name] = int(value)
            else:
                test_row.loc[:, feature_name] = float(value)

            pred_prob = self._predict_positive_prob(test_row)
            points.append(
                {
                    "value": float(value),
                    "prediction_prob": float(pred_prob),
                    "delta_from_base": float(pred_prob - base_prob),
                }
            )

        min_prob = min(p["prediction_prob"] for p in points)
        max_prob = max(p["prediction_prob"] for p in points)

        return {
            "feature": feature_name,
            "feature_type": feature_type,
            "base_value": float(base_value),
            "base_prediction_prob": float(base_prob),
            "points": points,
            "trend": self._trend_direction(points),
            "min_prediction_prob": float(min_prob),
            "max_prediction_prob": float(max_prob),
            "range_delta": float(max_prob - min_prob),
        }

    def explain_features(
        self,
        model_input_row: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
        train_data: Optional[pd.DataFrame] = None,
        num_points: int = ICE_NUM_POINTS_DEFAULT,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute ICE results for multiple features.

        Args:
            model_input_row: Single-row model-input DataFrame.
            feature_names: List of features to explain (default: ``ICE_FEATURES``).
            train_data: Optional training data for numeric sweep ranges.
            num_points: Number of sweep points for numeric features.

        Returns:
            Dict mapping ``feature_name -> explain_feature result``.

        Example input:
            explain_features(model_input, feature_names=["age", "bmi", "cholesterol"])

        Example output:
            {
                "age": {...},
                "bmi": {...},
                "cholesterol": {...}
            }
        """
        features = feature_names or list(ICE_FEATURES)
        results: Dict[str, Dict[str, Any]] = {}

        for feature in features:
            results[feature] = self.explain_feature(
                model_input_row=model_input_row,
                feature_name=feature,
                train_data=train_data,
                num_points=num_points,
            )

        logger.info(f"Computed ICE for {len(results)} features")
        return results

    def plot_feature(
        self,
        feature_ice_result: Dict[str, Any],
        save_path: Optional[str] = None,
        title: Optional[str] = None,
    ):
        """
        Plot ICE curve for one feature result.

        Args:
            feature_ice_result: Output of ``explain_feature``.
            save_path: Optional image output path (png).
            title: Optional custom title.

        Returns:
            Matplotlib figure if save_path is None, otherwise saved file path.

        Example input:
            plot_feature(ice_result["age"], save_path="outputs/ice_age.png")

        Example output:
            "outputs/ice_age.png"
        """
        feature = feature_ice_result["feature"]
        points = feature_ice_result["points"]
        base_prob = float(feature_ice_result["base_prediction_prob"])

        x = [p["value"] for p in points]
        y = [p["prediction_prob"] for p in points]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(x, y, marker="o", linewidth=2)
        ax.axhline(base_prob, linestyle="--", linewidth=1, color="gray", label="Base probability")
        ax.set_xlabel(feature)
        ax.set_ylabel("Predicted disease probability")
        ax.set_title(title or f"ICE for {feature}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()

        if save_path:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Saved ICE plot for {feature} to {out_path}")
            return str(out_path)

        return fig
