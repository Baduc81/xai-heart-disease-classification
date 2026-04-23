"""Feature engineering utilities."""

import pandas as pd
import numpy as np
from backend.utils import get_logger

logger = get_logger(__name__)


def create_bmi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create BMI feature from height and weight.
    
    Formula: BMI = weight(kg) / (height(m))^2
    Note: height in dataset is in cm, so we divide by 100
    
    Args:
        df: Input DataFrame with 'height' and 'weight' columns
    
    Returns:
        pd.DataFrame: DataFrame with 'bmi' column added
    """
    df = df.copy()
    df['bmi'] = df['weight'] / ((df['height'] / 100.0) ** 2)
    logger.info("Created BMI feature")
    return df


def create_blood_pressure_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create blood pressure ratio feature (systolic / diastolic).
    
    Args:
        df: Input DataFrame
    
    Returns:
        pd.DataFrame: DataFrame with 'bp_ratio' column added (optional use)
    """
    df = df.copy()
    df['bp_ratio'] = df['systolic'] / df['diastolic']
    logger.info("Created blood pressure ratio feature")
    return df


def create_age_groups(df: pd.DataFrame, bins: list = None) -> pd.DataFrame:
    """
    Create age group categorical feature.
    
    Args:
        df: Input DataFrame
        bins: Age bin edges (default: [0, 30, 40, 50, 60, 100])
    
    Returns:
        pd.DataFrame: DataFrame with 'age_group' column added (optional use)
    """
    if bins is None:
        bins = [0, 30, 40, 50, 60, 100]
    
    df = df.copy()
    labels = ['<30', '30-40', '40-50', '50-60', '60+']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
    logger.info(f"Created age group feature with bins: {bins}")
    return df


def feature_engineering_pipeline(
    df: pd.DataFrame,
    include_bmi: bool = True,
    include_bp_ratio: bool = False,
    include_age_groups: bool = False,
) -> pd.DataFrame:
    """
    Complete feature engineering pipeline.
    
    Args:
        df: Input DataFrame
        include_bmi: Create BMI feature
        include_bp_ratio: Create BP ratio feature
        include_age_groups: Create age groups feature
    
    Returns:
        pd.DataFrame: DataFrame with engineered features
    """
    df = df.copy()
    
    logger.info("Starting feature engineering pipeline")
    
    if include_bmi:
        df = create_bmi(df)
    
    if include_bp_ratio:
        df = create_blood_pressure_ratio(df)
    
    if include_age_groups:
        df = create_age_groups(df)
    
    logger.info("Feature engineering pipeline completed")
    return df
