"""Data loading utilities."""

import pandas as pd
from pathlib import Path
from typing import Tuple
from backend.config import DATA_PATH, DATA_SEPARATOR
from backend.utils import get_logger

logger = get_logger(__name__)


def load_data(filepath: Path = None, separator: str = None) -> pd.DataFrame:
    """
    Load cardiovascular disease dataset from CSV file.
    
    Args:
        filepath: Path to CSV file (default: from config)
        separator: Delimiter for CSV (default: from config)
    
    Returns:
        pd.DataFrame: Loaded data
        
    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if filepath is None:
        filepath = DATA_PATH
    if separator is None:
        separator = DATA_SEPARATOR
    
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath, sep=separator)
    
    logger.info(f"Loaded {len(df)} samples with {df.shape[1]} features")
    return df


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names to lowercase and apply common mappings.
    
    Args:
        df: Input DataFrame
    
    Returns:
        pd.DataFrame: DataFrame with standardized column names
    """
    df = df.copy()
    df.columns = df.columns.str.lower()
    
    # Apply common column name mappings
    rename_map = {
        'ap_high': 'systolic',
        'ap_low': 'diastolic',
        'cardio_disease': 'target'
    }
    df = df.rename(columns=rename_map)
    df['gender'] = df['gender'].map({1: 0, 2: 1})
    
    logger.info("Standardized column names")
    return df


def get_split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets.
    
    Args:
        df: Input DataFrame with 'target' column
        test_size: Fraction of data for testing
        random_state: Random seed
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    logger.info(f"Split data: train={len(X_train)}, test={len(X_test)}")
    return X_train, X_test, y_train, y_test
