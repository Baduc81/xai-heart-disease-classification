"""Model prediction utilities."""

import pandas as pd
import numpy as np
from backend.config import DISEASE_PREDICTION_THRESHOLD, CLASS_NAMES
from backend.utils import get_logger

logger = get_logger(__name__)


class Predictor:
    """Unified predictor interface."""
    
    def __init__(self, model):
        """
        Initialize predictor with a trained model.
        
        Args:
            model: Trained sklearn/xgboost model
        """
        self.model = model
        self.model_name = model.__class__.__name__
    
    def predict(self, X: pd.DataFrame, return_proba: bool = False):
        """
        Make predictions on input features.
        
        Args:
            X: Model input features
            return_proba: Return probability estimates
        
        Returns:
            If return_proba=False: Predicted class labels
            If return_proba=True: Predicted probabilities
        """
        if return_proba:
            proba = self.model.predict_proba(X)
            # For binary classification, return probability of positive class
            return proba[:, 1] if proba.shape[1] == 2 else proba
        
        return self.model.predict(X)
    
    def predict_single(self, X_row: pd.DataFrame, threshold: float = None):
        """
        Predict on single sample with additional info.
        
        Args:
            X_row: Single row DataFrame
            threshold: Threshold for binary classification
        
        Returns:
            Dict with prediction details
        """
        if threshold is None:
            threshold = DISEASE_PREDICTION_THRESHOLD
        
        # Ensure single row
        if len(X_row) != 1:
            raise ValueError(f"Expected 1 row, got {len(X_row)}")
        
        # Predict
        pred_class = self.model.predict(X_row)[0]
        pred_proba = self.model.predict_proba(X_row)[0]
        
        # For binary classification
        if len(pred_proba) == 2:
            prob_disease = float(pred_proba[1])
            label = CLASS_NAMES[1] if prob_disease >= threshold else CLASS_NAMES[0]
        else:
            prob_disease = float(pred_proba[0])
            label = CLASS_NAMES[pred_class]
        
        return {
            "predicted_class": int(pred_class),
            "predicted_label": label,
            "probability": prob_disease,
            "probability_percent": float(prob_disease * 100),
            "all_probabilities": {cls: float(p) for cls, p in zip(CLASS_NAMES, pred_proba)},
        }
    
    # def get_feature_importance(self) -> pd.Series:
    #     """
    #     Get feature importance from model.
        
    #     Returns:
    #         pd.Series with feature importance values
            
    #     Raises:
    #         AttributeError: If model doesn't have feature_importances_
    #     """
    #     if not hasattr(self.model, 'feature_importances_'):
    #         raise AttributeError(f"{self.model_name} doesn't have feature_importances_")
        
    #     return pd.Series(
    #         self.model.feature_importances_,
    #         index=self.model.get_booster().feature_names 
    #         if hasattr(self.model, 'get_booster') else None
    #     )
    
    # def get_coefficients(self) -> pd.Series:
    #     """
    #     Get model coefficients.
        
    #     Returns:
    #         pd.Series with coefficients (for linear models)
            
    #     Raises:
    #         AttributeError: If model doesn't have coef_
    #     """
    #     if not hasattr(self.model, 'coef_'):
    #         raise AttributeError(f"{self.model_name} doesn't have coef_")
        
    #     return pd.Series(
    #         self.model.coef_[0] if self.model.coef_.ndim > 1 else self.model.coef_
    #     )
