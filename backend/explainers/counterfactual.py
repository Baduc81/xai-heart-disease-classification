"""Counterfactual explanation for model decisions."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from backend.utils import get_logger

logger = get_logger(__name__)


class CounterfactualExplainer:
    """Counterfactual analysis for model decisions."""
    
    def __init__(
        self,
        model,
        feature_encoder,
        categorical_cols: list = None,
    ):
        """
        Initialize counterfactual explainer.
        
        Args:
            model: Trained model
            feature_encoder: Function to encode features for model input
            categorical_cols: List of categorical columns
        """
        self.model = model
        self.feature_encoder = feature_encoder
        self.categorical_cols = categorical_cols or []
    
    def analyze(
        self,
        user_input: Dict,
        feature_name: str,
        values: np.ndarray,
        feature_encoder=None,
    ) -> List[Dict[str, Any]]:
        """
        Perform counterfactual analysis for a feature.
        
        Args:
            user_input: Raw user input (dict or DataFrame)
            feature_name: Feature to vary
            values: Array of values to test
            feature_encoder: Optional custom encoder (default: self.feature_encoder)
        
        Returns:
            List of results with value, prediction_prob, etc.
        """
        if feature_encoder is None:
            feature_encoder = self.feature_encoder
        
        results = []
        
        for val in values:
            # Modify input
            if isinstance(user_input, pd.DataFrame):
                modified = user_input.copy()
            else:
                modified = pd.DataFrame([user_input])
            
            # Update feature
            modified.loc[modified.index[0], feature_name] = val
            
            # Handle derived features
            if feature_name in {'height', 'weight'}:
                modified.loc[modified.index[0], 'bmi'] = (
                    modified.loc[modified.index[0], 'weight']
                    / ((modified.loc[modified.index[0], 'height'] / 100.0) ** 2)
                )
            
            # Encode for model
            model_input = feature_encoder(modified)
            
            # Predict
            pred_prob = float(self.model.predict_proba(model_input)[0, 1])
            
            results.append({
                "value": float(val),
                "prediction_prob": pred_prob,
                "raw_input": modified,
                "model_input": model_input,
            })
        
        logger.debug(f"Counterfactual analysis for {feature_name}: {len(results)} values analyzed")
        return results
    
    def get_sensitivity(
        self,
        results: List[Dict],
    ) -> Dict[str, Any]:
        """
        Calculate sensitivity metrics from counterfactual results.
        
        Args:
            results: Results from analyze()
        
        Returns:
            Dictionary with sensitivity metrics
        """
        values = np.array([r['value'] for r in results])
        probs = np.array([r['prediction_prob'] for r in results])
        
        # Calculate slopes and changes
        value_range = values.max() - values.min()
        prob_range = probs.max() - probs.min()
        prob_change_percent = (prob_range / (probs[0] or 1)) * 100
        
        return {
            "value_range": float(value_range),
            "prob_range": float(prob_range),
            "prob_change_percent": float(prob_change_percent),
            "min_prob": float(probs.min()),
            "max_prob": float(probs.max()),
            "is_sensitive": prob_range > 0.05,  # More than 5% change
        }
    
    def format_results(self, results: List[Dict]) -> List[Dict[str, float]]:
        """
        Format results for presentation.
        
        Args:
            results: Results from analyze()
        
        Returns:
            List of dicts with value and prediction_prob
        """
        return [
            {"value": r["value"], "prediction_prob": r["prediction_prob"]}
            for r in results
        ]
