"""SHAP explainer for model interpretability."""

import pandas as pd
import numpy as np
import shap
from pathlib import Path
from typing import Dict, Any, Optional
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from backend.utils import get_logger

logger = get_logger(__name__)


class SHAPExplainer:
    """SHAP-based model explanation."""
    
    def __init__(self, model, X_train: pd.DataFrame = None):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained model (typically tree-based for TreeExplainer or Pipeline)
            X_train: Training data (optional, used for background)
        """
        self.model = model
        # Convert X_train to float64 to ensure compatibility with SHAP
        self.X_train = X_train.astype(np.float64) if X_train is not None else None
        
        # Vì model là Pipeline sklearn, không phải XGBClassifier trực tiếp. SHAP không thể tạo TreeExplainer cho Pipeline được bao bọc.
        # nên phải trích xúât model thực sự từ Pipeline để SHAP có thể nhận diện được loại mô hình và chọn explainer phù hợp.
        # Extract the actual model from Pipeline if needed
        actual_model = model
        if isinstance(model, Pipeline):
            # Get the final estimator (usually the classifier)
            actual_model = model.named_steps.get('classifier', model.steps[-1][1])
            logger.debug(f"Extracted classifier from Pipeline: {type(actual_model).__name__}")

        try:    
            # Let SHAP auto-select the most appropriate explainer.
            background = shap.sample(self.X_train, 100) if self.X_train is not None else None
            if background is not None:
                background = background.astype(np.float64)
            # Use the extracted model, not the pipeline
            self.explainer = shap.Explainer(actual_model, background)
            logger.info("Initialized SHAP Explainer with type: {}".format(type(self.explainer).__name__))

        except Exception as e:
            logger.warning(f"shap.Explainer(model, background) failed: {e}")
            # Fallback for some sklearn classifiers where callable predict_proba works better.
            if self.X_train is None:
                raise ValueError(
                    "X_train is required for fallback initialization with model.predict_proba"
                ) from e
            background = shap.sample(self.X_train, 100).astype(np.float64)
            # Use the original model (Pipeline) for predict_proba since it handles preprocessing
            self.explainer = shap.Explainer(model.predict_proba, background)
            logger.info("Initialized SHAP Explainer via model.predict_proba fallback")
    
    def explain(self, X: pd.DataFrame) -> shap.Explanation:
        """
        Get SHAP explanation for input data.
        
        Args:
            X: Input features
        
        Returns:
            SHAP Explanation object
        """
        # Convert to float64 to ensure compatibility with SHAP
        X_float = X.astype(np.float64)
        shap_values = self.explainer(X_float)
        logger.debug(f"Generated SHAP explanations for {len(X)} samples")
        return shap_values
    
    def explain_single(self, X_row: pd.DataFrame) -> Dict[str, Any]:
        """
        Get SHAP explanation for single sample.
        
        Args:
            X_row: Single row DataFrame
        
        Returns:
            Dictionary with SHAP values and metadata
        """
        if len(X_row) != 1:
            raise ValueError(f"Expected 1 row, got {len(X_row)}")
        
        # Convert to float64 to ensure compatibility with SHAP
        X_row_float = X_row.astype(np.float64)
        
        shap_values = self.explainer(X_row_float)
        shap_pos = self._extract_positive_class_shap(shap_values)
        base_value = self._extract_base_value(shap_values)
        
        # Create contribution dict
        contrib = dict(zip(X_row.columns, shap_pos))
        
        # Sort by absolute value
        contrib_sorted = sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)
        
        return {
            "shap_values": shap_pos,
            "base_value": base_value,
            "contributions": contrib,
            "contributions_sorted": contrib_sorted,
            "explanation_object": shap_values[0],
        }
    
    def get_summary_data(self, X: pd.DataFrame, class_index: int = 1) -> np.ndarray:
        """
        Get summary plot data for multiple samples.
        
        Args:
            X: Input features
            class_index: Class index for binary classification (0 or 1)
        
        Returns:
            SHAP values array
        """
        # Convert to float64 to ensure compatibility with SHAP
        X_float = X.astype(np.float64)
        shap_values = self.explainer(X_float)
        
        # Extract positive class
        if isinstance(shap_values, list):
            return shap_values[class_index]
        elif hasattr(shap_values, "values"):
            vals = shap_values.values
            if vals.ndim == 3:
                return vals[:, :, class_index]
            return vals
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            return shap_values[:, :, class_index]
        
        return shap_values
    
    @staticmethod
    def _extract_positive_class_shap(raw_shap) -> np.ndarray:
        """Extract positive class SHAP values from various formats."""
        if isinstance(raw_shap, list):
            return raw_shap[1][0]
        if hasattr(raw_shap, "values"):
            vals = raw_shap.values
            if vals.ndim == 3:
                return vals[0, :, 1]
            return vals[0]
        if isinstance(raw_shap, np.ndarray) and raw_shap.ndim == 3:
            return raw_shap[0, :, 1]
        return raw_shap[0]
    
    @staticmethod
    def _extract_base_value(raw_shap) -> float:
        """Extract base value from SHAP explanation."""
        if hasattr(raw_shap, "base_values"):
            base = raw_shap.base_values
        elif hasattr(raw_shap, "expected_value"):
            base = raw_shap.expected_value
        else:
            return 0.5  # Default
        
        if isinstance(base, (list, tuple, np.ndarray)):
            base_arr = np.array(base).reshape(-1)
            return float(base_arr[1] if len(base_arr) > 1 else base_arr[0])
        
        return float(base)
    
    def get_feature_importance(self, X: pd.DataFrame, method: str = 'mean_abs') -> pd.Series:
        """
        Get global feature importance based on SHAP.
        
        Args:
            X: Input features
            method: 'mean_abs' (mean absolute SHAP) or 'sum_abs' (sum absolute SHAP)
        
        Returns:
            pd.Series of feature importance
        """
        # shap_values = self.explain(X)
        shap_pos = self.get_summary_data(X, class_index=1)
        
        if method == 'mean_abs':
            importance = np.mean(np.abs(shap_pos), axis=0)
        elif method == 'sum_abs':
            importance = np.sum(np.abs(shap_pos), axis=0)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return pd.Series(importance, index=X.columns).sort_values(ascending=False)

    def plot_force(
        self,
        X_row: pd.DataFrame,
        save_path: Optional[str] = None,
    ):
        """
        Create SHAP force plot for a single prediction.

        Args:
            X_row: Single row DataFrame
            save_path: Optional output HTML path

        Returns:
            SHAP force plot object if save_path is None, otherwise saved file path
        """
        result = self.explain_single(X_row)
        base_value = result["base_value"]
        shap_values = result["shap_values"]
        features = X_row.iloc[0]

        force_obj = shap.force_plot(base_value, shap_values, features, matplotlib=False)

        if save_path:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shap.save_html(str(out_path), force_obj)
            logger.info(f"Saved SHAP force plot to {out_path}")
            return str(out_path)

        return force_obj

    def plot_waterfall(
        self,
        X_row: pd.DataFrame,
        save_path: Optional[str] = None,
        show: bool = False,
    ):
        """
        Create SHAP waterfall plot for a single prediction.

        Args:
            X_row: Single row DataFrame
            save_path: Optional output image path (png)
            show: Whether to show plot immediately

        Returns:
            Matplotlib figure if save_path is None, otherwise saved file path
        """
        result = self.explain_single(X_row)
        shap_explanation = result["explanation_object"]

        ax = shap.plots.waterfall(shap_explanation, show=show)
        fig = ax.figure if ax is not None else plt.gcf()

        if save_path:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Saved SHAP waterfall plot to {out_path}")
            return str(out_path)

        return fig
