from backend.data import (
    load_data, prepare_model_input, feature_engineering_pipeline, 
    standardize_column_names, preprocess_pipeline)

from backend.utils import get_logger

logger = get_logger(__name__)

def train_model():
    """Train model from scratch."""

    # Load data
    logger.info("\n\n1. Loading data...")
    df = load_data()
    df = standardize_column_names(df)
    logger.info(f"Loaded {len(df)} samples, {df.shape[1]} features")

    # Preprocessing
    logger.info("\n\n2. Preprocessing data...")
    df = preprocess_pipeline(df, remove_outliers=True, validate_bp=False)
    logger.info(f"After preprocessing: {len(df)} samples")

    # Feature engineering
    logger.info("\n\n3. Feature engineering...")
    df = feature_engineering_pipeline(df, include_bmi=True)
    logger.info(f"Features: {list(df.columns)}")

if __name__ == "__main__":
    train_model()