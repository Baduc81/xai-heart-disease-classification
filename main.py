from backend.data import (
    load_data, prepare_model_input, feature_engineering_pipeline, 
    standardize_column_names, preprocess_pipeline, get_split_data)

from backend.utils import get_logger
from backend.config import MODEL_FEATURE_NAMES
from backend.models import ModelTrainer, Evaluator
from pathlib import Path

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

    # Prepare model input
    logger.info("\n\n4. Preparing model input...")
    df_prepared = prepare_model_input(df, expected_columns=MODEL_FEATURE_NAMES + ['target'])
    logger.info(f"Prepared model input with {df_prepared.shape[1]} features")

    # Split data
    logger.info("\n\n5. Splitting data...")
    X_train, X_test, y_train, y_test = get_split_data(df_prepared)
    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")
    print(X_test.head())
    print('*' * 50)
    print(X_train.head())

    # Train models
    logger.info(f"\n\n6. Train models...")
    trainer = ModelTrainer()
    result = trainer.train(X_train, y_train, X_val=X_test, y_val=y_test)
    print(f"Trained models: {list(result.keys())}")

    # Evaluate
    logger.info(f"\n\n7. Evaluating models...")
    evaluator = Evaluator()
    evaluation_results = {}
    
    for model_name, model in result.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Check if the predicted probabilities are match with predicted labels
        pred_labels_from_proba = (y_pred_proba >= 0.5).astype(int)
        if not (pred_labels_from_proba == y_pred).all():
            logger.warning(f"Predicted labels do not match predicted probabilities for {model_name}")
            logger.warning(f"The number of unmatch is {len(pred_labels_from_proba != y_pred)}")
        else: 
            logger.info(f"All Predicted labels match predicted probabilities for {model_name}")

        metrics = evaluator.evaluate_with_proba(y_test, y_pred_proba)
        evaluation_results[model_name] = metrics
        logger.info(f"\n{model_name} evaluation:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")

        print()
    
    # Save models
    logger.info(f"\n\n8. Saving models...")
    
    logger.info("\n7. Saving models...")
    save_dir = Path(__file__).parent / "backend" / "models" / "checkpoints"
    trainer.save_models(save_dir)
    print(f"   Saved to: {save_dir}")
    
    logger.info("\n✅ Training completed!")
    return trainer, df, X_train, X_test

if __name__ == "__main__":
    train_model()