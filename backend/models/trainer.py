"""Model training utilities."""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from typing import Dict, Any
from backend.config import (
    LR_MAX_ITER, DT_MAX_DEPTH, XGB_EVAL_METRIC, RANDOM_STATE, MODEL_FEATURE_NUMERIC_COLS, MODEL_FEATURE_BOOLEAN_COLS
)
from backend.utils import get_logger
import joblib
from pathlib import Path

logger = get_logger(__name__)

# Should not use global preprocessor because ColumnTransformer will fit state (mean, std) during training
# If reuse between models → can cause:
# overwrite state
# leak between training runs

# For Logistic Regression, we need to standardize numeric features.
def create_preprocessor():
    return ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), MODEL_FEATURE_NUMERIC_COLS),
                ('bool', 'passthrough', MODEL_FEATURE_BOOLEAN_COLS)
            ]
        )

# For Decision Tree and XGBoost, we can use raw features. Therefore, we will create a separate preprocessor for Logistic Regression and use passthrough for the others.
# Tree-based models are scale-invariant → skip StandardScaler,
    # but we still use ColumnTransformer to select/order columns consistently.
def create_passthrought_preprocessor():
    return ColumnTransformer(
            transformers=[
                ("num", "passthrough", MODEL_FEATURE_NUMERIC_COLS),
                ("bool", "passthrough", MODEL_FEATURE_BOOLEAN_COLS),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

def create_logistic_regression(max_iter: int = None) -> LogisticRegression:
    """
    Create Logistic Regression model.
    
    Args:
        max_iter: Maximum iterations (default: from config)
    
    Returns:
        LogisticRegression model instance
    """
    if max_iter is None:
        max_iter = LR_MAX_ITER
    
    # model = LogisticRegression(max_iter=max_iter, random_state=RANDOM_STATE)
    model = Pipeline(steps=[
        ('preprocessor', create_preprocessor()),
        ('classifier', LogisticRegression(max_iter=max_iter, random_state=RANDOM_STATE))
    ])
    logger.info(f"Created LogisticRegression (max_iter={max_iter})")
    return model


def create_decision_tree(max_depth: int = None) -> DecisionTreeClassifier:
    """
    Create Decision Tree model.
    
    Args:
        max_depth: Maximum depth (default: from config)
    
    Returns:
        DecisionTreeClassifier model instance
    """
    if max_depth is None:
        max_depth = DT_MAX_DEPTH
    
    # model = DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_STATE)
    model = Pipeline(steps=[
            ('preprocessor', create_passthrought_preprocessor()),
            ('classifier', DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_STATE))
    ])
    logger.info(f"Created DecisionTreeClassifier (max_depth={max_depth})")
    return model


def create_xgboost(eval_metric: str = None) -> XGBClassifier:
    """
    Create XGBoost model.
    
    Args:
        eval_metric: Evaluation metric (default: from config)
    
    Returns:
        XGBClassifier model instance
    """
    if eval_metric is None:
        eval_metric = XGB_EVAL_METRIC
    
    # model = XGBClassifier(eval_metric=eval_metric, random_state=RANDOM_STATE)
    model = Pipeline(steps=[
        ('classifier', XGBClassifier(eval_metric=eval_metric, random_state=RANDOM_STATE))
    ])
    logger.info(f"Created XGBClassifier (eval_metric={eval_metric})")
    return model


class ModelTrainer:
    """Trainer for multiple models."""
    
    def __init__(self):
        """Initialize trainer with model factories."""
        self.model_factories = {
            'logistic_regression': create_logistic_regression,
            'decision_tree': create_decision_tree,
            'xgboost': create_xgboost,
        }
        self.trained_models = {}
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        model_names: list = None,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None,
    ) -> Dict[str, Any]:
        """
        Train multiple models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            model_names: List of model names to train. Default: all available
            X_val: Validation features (for XGBoost eval set)
            y_val: Validation labels (for XGBoost eval set)
        
        Returns:
            Dictionary with model_name -> trained_model
        """
        if X_train.empty or y_train.empty:
            raise ValueError("Training data cannot be empty")
        
        if len(X_train) != len(y_train):
            raise ValueError(f"X/y length mismatch: {len(X_train)} vs {len(y_train)}")
        
        if X_val is not None and y_val is None:
            raise ValueError("y_val must be provided when X_val is given")
    
        if model_names is None:
            model_names = list(self.model_factories.keys())
        
        results = {}
        
        for model_name in model_names:
            if model_name not in self.model_factories:
                logger.warning(f"Unknown model name: {model_name}")
                continue
            
            logger.info(f"Training {model_name}...")
            
            # Create model
            model = self.model_factories[model_name]()
            
            # Train
            if model_name == 'xgboost' and X_val is not None:
                # Train with validation set
                model.fit(
                    X_train, y_train,
                    classifier__eval_set=[(X_val, y_val)],  # prefix step name
                    classifier__verbose=False,
                )
            else:
                model.fit(X_train, y_train)
            
            # Store
            self.trained_models[model_name] = model
            results[model_name] = model
            
            logger.info(f"✓ {model_name} training completed")
        
        return results
    
    def get_model(self, model_name: str):
        """Get trained model by name."""
        if model_name not in self.trained_models:
            raise ValueError(
                f"Model not trained: {model_name}"
                f" (available: {list(self.trained_models.keys())})"
                )
        return self.trained_models[model_name]
    
    def save_models(self, save_dir: str):
        """Save all trained models to directory."""
        
        if not self.trained_models:
            logger.warning("No models to save")
            return
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for model_name, model in self.trained_models.items():
            filepath = save_dir / f"{model_name}.pkl"
            joblib.dump(model, filepath)
            logger.info(f"Saved model: {filepath}")
    
    def load_models(self, load_dir: str | Path):
        """Load models from directory."""
        
        KNOWN_MODELS = set(self.model_factories.keys())

        load_dir = Path(load_dir)
        if not load_dir.exists():
            logger.warning(f"Directory does not exist: {load_dir}")
            return

        for pkl_file in load_dir.glob("*.pkl"):
            model_name = pkl_file.stem
            if model_name not in KNOWN_MODELS:
                logger.warning(f"Unknown model name: {model_name}")
                continue
            model = joblib.load(pkl_file)
            self.trained_models[model_name] = model
            logger.info(f"Loaded model: {pkl_file}")
