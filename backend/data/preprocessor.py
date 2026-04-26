"""Data preprocessing utilities."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from backend.config import OUTLIER_IQR_FACTOR, OUTLIER_COLS
from backend.utils import get_logger

logger = get_logger(__name__)


def remove_outliers_iqr(
    df: pd.DataFrame,
    cols: list = None,
    factor: float = None,
) -> pd.DataFrame:
    """
    Remove outliers using Interquartile Range (IQR) method.
    
    Args:
        df: Input DataFrame
        cols: Column names to check for outliers (default: from config)
        factor: IQR multiplication factor (default: from config)
    
    Returns:
        pd.DataFrame: DataFrame with outliers removed
    """
    if cols is None:
        cols = OUTLIER_COLS
    if factor is None:
        factor = OUTLIER_IQR_FACTOR
    
    df = df.copy()
    original_len = len(df)
    mask = pd.Series(True, index=df.index)
    
    for col in cols:
        if col not in df.columns:
            continue
        
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR
        
        mask &= (df[col] >= lower) & (df[col] <= upper)
        logger.debug(f"Column {col}: Q1={Q1:.2f}, Q3={Q3:.2f}, bounds=[{lower:.2f}, {upper:.2f}]")
    
    df = df[mask]
    removed = original_len - len(df)
    logger.info(f"Removed {removed} outliers (IQR method), kept {len(df)} samples")
    
    return df


def validate_systolic_diastolic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate that systolic > diastolic for all rows.
    Remove rows where this condition is violated.
    
    Args:
        df: Input DataFrame
    
    Returns:
        pd.DataFrame: Filtered DataFrame
    """
    df = df.copy()
    original_len = len(df)
    
    mask = df['systolic'] > df['diastolic']
    df = df[mask]
    
    removed = original_len - len(df)
    if removed > 0:
        logger.info(f"Removed {removed} rows with systolic <= diastolic")
    
    return df


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame = None,
    scaler: StandardScaler = None,
) -> tuple:
    """
    Scale numerical features using StandardScaler.
    
    Args:
        X_train: Training features
        X_test: Test features (optional)
        scaler: Pre-fitted scaler (optional, will fit on X_train if None)
    
    Returns:
        If X_test provided: (X_train_scaled, X_test_scaled, scaler)
        If X_test not provided: (X_train_scaled, scaler)
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        logger.info("Fitted StandardScaler on training data")
    else:
        X_train_scaled = scaler.transform(X_train)
        logger.info("Applied pre-fitted StandardScaler on training data")
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        logger.info("Applied StandardScaler on test data")
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, scaler


def preprocess_pipeline(
    df: pd.DataFrame,
    remove_outliers: bool = True,
    validate_bp: bool = True,
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline.
    
    Args:
        df: Input DataFrame
        remove_outliers: Whether to remove outliers
        validate_bp: Whether to validate systolic > diastolic
    
    Returns:
        pd.DataFrame: Preprocessed data
    """
    df = df.copy()
    
    logger.info("Starting preprocessing pipeline")
    
    if validate_bp:
        df = validate_systolic_diastolic(df)
    
    if remove_outliers:
        df = remove_outliers_iqr(df)
    
    logger.info("Preprocessing pipeline completed")
    return df
