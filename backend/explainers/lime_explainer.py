"""LIME explainer for model interpretability."""

import pandas as pd
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from backend.config import LIME_NUM_FEATURES, CLASS_NAMES
from backend.utils import get_logger

logger = get_logger(__name__)


class LIMEExplainer:
    """LIME-based model explanation."""
    
    def __init__(self, X_train: pd.DataFrame, feature_names: list = None):
        """
        Initialize LIME explainer.
        
        Args:
            X_train: Training data (background)
            feature_names: Feature names (default: from X_train columns)
        """
        self.X_train = X_train
        self.feature_names = feature_names or list(X_train.columns)
        
        self.explainer = LimeTabularExplainer(
            training_data=np.array(X_train),
            feature_names=self.feature_names,
            class_names=CLASS_NAMES,
            mode='classification',
        )
        logger.info("Initialized LIME Explainer")
    
    def explain(
        self,
        X_row: pd.DataFrame,
        predict_fn,
        num_features: int = None,
    ) -> Dict[str, Any]:
        """
        Get LIME explanation for single sample.
        
        Args:
            X_row: Single row DataFrame
            predict_fn: Prediction function (predict_proba)
            num_features: Number of top features to explain
        
        Returns:
            Dictionary with LIME explanation
        """
        if len(X_row) != 1:
            raise ValueError(f"Expected 1 row, got {len(X_row)}")
        
        if num_features is None:
            num_features = LIME_NUM_FEATURES
        
        # Get LIME explanation
        lime_exp = self.explainer.explain_instance(
            X_row.iloc[0].values,
            predict_fn,
            num_features=num_features,
        )
        
        logger.debug(f"Generated LIME explanation with {num_features} features")
        
        # Extract as list and dict
        exp_list = lime_exp.as_list()
        exp_dict = dict(exp_list)
        
        return {
            "explanation_list": exp_list,
            "explanation_dict": exp_dict,
            "explanation_object": lime_exp,
        }
    
    def format_explanation(
        self,
        lime_exp_dict: Dict[str, float],
    ) -> List[Tuple[str, float]]:
        """
        Format LIME explanation for consistent display.
        
        Args:
            lime_exp_dict: LIME explanation dictionary
        
        Returns:
            List of (feature_name, contribution) sorted by abs value
        """
        items = sorted(lime_exp_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        return items
    
    def get_html(self, lime_exp_object) -> str:
        """
        Get HTML representation of LIME explanation.
        
        Args:
            lime_exp_object: LIME explanation object from explain()
        
        Returns:
            HTML string
        """
        return lime_exp_object.as_html()
    
    def get_text(self, lime_exp_object) -> str:
        """
        Get text representation of LIME explanation.
        
        Args:
            lime_exp_object: LIME explanation object
        
        Returns:
            Text string
        """
        return str(lime_exp_object.as_list())

    def plot_html(
        self,
        X_row: pd.DataFrame,
        predict_fn,
        num_features: Optional[int] = None,
        save_path: Optional[str] = None,
    ):
        """
        Create LIME explanation HTML for a single prediction.

        Args:
            X_row: Single row DataFrame
            predict_fn: Prediction function (predict_proba)
            num_features: Number of top features to explain
            save_path: Optional output HTML path

        Returns:
            HTML string if save_path is None, otherwise saved file path as string
        """
        result = self.explain(X_row, predict_fn, num_features=num_features)
        html = result["explanation_object"].as_html()

        if save_path:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(html, encoding="utf-8")
            logger.info(f"Saved LIME HTML explanation to {out_path}")
            return str(out_path)

        return html
