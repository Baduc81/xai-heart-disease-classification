"""Encoding utilities for categorical features."""

import pandas as pd
from backend.config import MODEL_CATEGORICAL_COLS, MODEL_FEATURE_NAMES
from backend.utils import get_logger

logger = get_logger(__name__)


def encode_features(
    df: pd.DataFrame,
    categorical_cols: list = None,
    drop_first: bool = True,
    fit_on_data: bool = False,
) -> tuple:
    """
    Apply one-hot encoding to categorical columns.
    
    Args:
        df: Input DataFrame
        categorical_cols: List of columns to encode (default: from config)
        drop_first: Drop first category to avoid multicollinearity
        fit_on_data: If True, return encoder info (for consistency across data)
    
    Returns:
        If fit_on_data=False: Encoded DataFrame
        If fit_on_data=True: (Encoded DataFrame, feature_columns)
    """
    if categorical_cols is None:
        categorical_cols = MODEL_CATEGORICAL_COLS
    
    print('*' * 50)
    print(f"Encoding features: {categorical_cols}")
    print('*' * 50)
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=drop_first)

    df_encoded[df_encoded.select_dtypes(include='bool').columns] = df_encoded.select_dtypes(include='bool').astype(int)

    logger.info(f"Applied one-hot encoding to {len(categorical_cols)} categorical columns")
    logger.debug(f"Encoded columns: {list(df_encoded.columns)}")
    
    if fit_on_data:
        return df_encoded, list(df_encoded.columns)
    
    return df_encoded


def reindex_features(
    df: pd.DataFrame,
    expected_columns: list = None,
    fill_value: int = 0,
) -> pd.DataFrame:
    """
    Reindex DataFrame to match expected column order and add missing columns.
    
    Args:
        df: Input DataFrame (after encoding)
        expected_columns: List of expected column names (default: from config)
        fill_value: Value to fill for missing columns
    
    Returns:
        pd.DataFrame: Reindexed DataFrame matching expected columns
    """
    if expected_columns is None:
        expected_columns = MODEL_FEATURE_NAMES
    
    df_reindexed = df.reindex(columns=expected_columns, fill_value=fill_value)
    
    missing_cols = set(expected_columns) - set(df.columns)
    if missing_cols:
        logger.debug(f"Added missing columns with fill_value={fill_value}: {missing_cols}")
    
    logger.info(f"Reindexed to {len(expected_columns)} features")
    return df_reindexed


def prepare_model_input(
    df: pd.DataFrame,
    categorical_cols: list = None,
    expected_columns: list = None,
) -> pd.DataFrame:
    """
    Prepare DataFrame for model input: encode and reindex.
    
    Args:
        df: Input DataFrame (should have been preprocessed & feature engineered)
        categorical_cols: Categorical columns to encode
        expected_columns: Expected final columns
    
    Returns:
        pd.DataFrame: Ready for model input
    """
    df_encoded = encode_features(df, categorical_cols=categorical_cols)
    df_model = reindex_features(df_encoded, expected_columns=expected_columns)
    
    return df_model
