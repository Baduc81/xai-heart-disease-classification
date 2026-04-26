"""Model evaluation utilities."""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from typing import Dict, Any
from backend.utils import get_logger

logger = get_logger(__name__)


class Evaluator:
    """Model evaluation utilities."""
    
    @staticmethod
    def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate model predictions on test set.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Dictionary with evaluation metrics
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average='binary', zero_division=0),
            "recall": recall_score(y_true, y_pred, average='binary', zero_division=0),
            "f1": f1_score(y_true, y_pred, average='binary', zero_division=0),
        }
        
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics
    
    @staticmethod
    def evaluate_with_proba(
        y_true: pd.Series,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Evaluate model with probability estimates.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities for positive class
        
        Returns:
            Dictionary with metrics including ROC-AUC
        """
        # Get hard predictions
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_pred_proba),
        }
        
        logger.info(f"Evaluation metrics (with ROC-AUC): {metrics}")
        return metrics
    
    @staticmethod
    def get_classification_report(y_true: pd.Series, y_pred: np.ndarray) -> str:
        """
        Get detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            str: Classification report
        """
        return classification_report(y_true, y_pred)
    
    @staticmethod
    def get_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray) -> np.ndarray:
        """
        Get confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
        
        Returns:
            Confusion matrix array
        """
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def get_roc_curve(y_true: pd.Series, y_pred_proba: np.ndarray) -> tuple:
        """
        Get ROC curve data.
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
        
        Returns:
            Tuple of (fpr, tpr, thresholds)
        """
        return roc_curve(y_true, y_pred_proba)
    
    @staticmethod
    def compare_models(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        Compare evaluation results from multiple models.
        
        Args:
            results: Dictionary of model_name -> metrics_dict
        
        Returns:
            pd.DataFrame: Comparison table
        """
        df_results = pd.DataFrame(results).T
        df_results = df_results.sort_values('f1', ascending=False)
        
        logger.info(f"\nModel Comparison:\n{df_results}")
        return df_results
