"""Data module for XAI backend."""

from .loader import load_data, standardize_column_names, get_split_data
from .preprocessor import (
    remove_outliers_iqr,
    validate_systolic_diastolic,
    scale_features,
    preprocess_pipeline,
)
from .feature_engineering import (
    create_bmi,
    create_blood_pressure_ratio,
    create_age_groups,
    feature_engineering_pipeline,
)
from .encoder import encode_features, reindex_features, prepare_model_input

__all__ = [
    # loader
    "load_data",
    "standardize_column_names",
    "get_split_data",
    # preprocessor
    "remove_outliers_iqr",
    "validate_systolic_diastolic",
    "scale_features",
    "preprocess_pipeline",
    # feature_engineering
    "create_bmi",
    "create_blood_pressure_ratio",
    "create_age_groups",
    "feature_engineering_pipeline",
    # encoder
    "encode_features",
    "reindex_features",
    "prepare_model_input",
]
