from backend.data import (
    load_data, prepare_model_input, feature_engineering_pipeline, 
    standardize_column_names, preprocess_pipeline, get_split_data)

from backend.explainers.shap_explainer import SHAPExplainer
from backend.utils import get_logger, format_shap_contributions, format_ice_payload_for_llm
from backend.config import MODEL_FEATURE_NAMES, ICE_FEATURES
from backend.models import ModelTrainer, Evaluator
from pathlib import Path
import joblib
from backend.utils import normalize_user_input
from backend.explainers import SHAPExplainer, LIMEExplainer, LLMExplainer, ICEExplainer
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
    logger.info(f"Features: {list(df_prepared.columns)}")

    # Split data
    logger.info("\n\n5. Splitting data...")
    X_train, X_test, y_train, y_test = get_split_data(df_prepared)
    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")
    print(X_test.head())
    print('*' * 50)
    print(X_train.head())

    save_dir = Path(__file__).parent / "backend" / "models" / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(X_train, save_dir / "train_data.pkl")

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

def predict_and_explain_entry(model = "xgboost", user_input = None, audience: str = "doctor"): # or audience: str = "patient"
    """Predict on single entry and generate audience-specific explanation."""

    # Load model
    logger.info("\n\n1. Loading model...")
    save_dir = Path(__file__).parent / "backend" / "models" / "checkpoints"
    if not Path(save_dir / f"{model}.pkl").exists():
        logger.error(f"Model not found: {save_dir / f'{model}.pkl'}")
        return
    model = joblib.load(save_dir / f"{model}.pkl")
    logger.info(f"Loaded model: {save_dir / f'{model}.pkl'}")

    # User input
    if user_input is None:
        # user_input = {
        #     "age": 52,
        #     "gender": "male",
        #     "height": 175,
        #     "weight": 78,
        #     "systolic": 132,
        #     "diastolic": 84,
        #     "cholesterol": 2,
        #     "glucose": 1,
        #     "smoke": 0,
        #     "alcohol": 0,
        #     "physical_activity": 1,
        # }
        user_input = {
            "age": 48,
            "gender": "1",
            "height": 158,
            "weight": 71,
            "systolic": 110,
            "diastolic": 70,
            "cholesterol": 1,
            "glucose": 1,
            "smoke": 0,
            "alcohol": 0,
            "physical_activity": 1,
        }

    logger.info("\n\n2. Normalizing input...")
    normalized_input = normalize_user_input(user_input)
    logger.info("Normalized input")
    logger.info(f"\n{normalized_input}")

    # Prepare input for model
    logger.info("Prepared model input")
    model_input = prepare_model_input(normalized_input)
    logger.info(f"\n{model_input}")

    # Make prediction
    logger.info("\n\n3. Making prediction...")
    prediction = model.predict(model_input)
    prediction_proba = model.predict_proba(model_input)
    print(f"Prediction: {prediction}")
    print(f"Prediction Probabilities: {prediction_proba}")

    # Explain prediction with SHAP
    logger.info("\n\n4. Explaining prediction with SHAP...")
    train_data = joblib.load(save_dir / "train_data.pkl")

    SHAPE_xplainer = SHAPExplainer(model, X_train=train_data)
    LIME_explainer = LIMEExplainer(X_train=train_data, feature_names=list(train_data.columns))
    LLM_explainer = LLMExplainer()
    ICE_explainer = ICEExplainer(model)

    shap_result = SHAPE_xplainer.explain_single(model_input)
    shap_top = format_shap_contributions(shap_result['contributions'], top_n=None)
    # logger.info(f"SHAP explanation: {shap_result['contributions_sorted'][:5]}")
    # logger.info(f"SHAP top features: {shap_top}")
    import json
    print("\n\nSHAP explanation:")
    print(json.dumps(shap_result, indent=2, ensure_ascii=False, default=str))

    print("\n\nSHAP top features:")
    print(json.dumps(shap_top, indent=2, ensure_ascii=False, default=str))

    lime_result = LIME_explainer.explain(model_input, model.predict_proba, num_features=model_input.shape[1])
    lime_top = lime_result['explanation_list']
    # logger.info(f"\n\nLIME explanation: {lime_result}")
    print("\n\nLIME explanation:")
    print(json.dumps(lime_result, indent=2, ensure_ascii=False, default=str))

    print(shap_result['explanation_object'])

    # Save local explainability outputs for one user prediction
    output_dir = Path(__file__).parent / "backend" / "outputs" / "explanations"
    shap_force_path = SHAPE_xplainer.plot_force(
        model_input,
        save_path=str(output_dir / "shap_user_prediction_force.html"),
    )
    shap_waterfall_path = SHAPE_xplainer.plot_waterfall(
        model_input,
        save_path=str(output_dir / "shap_user_prediction_waterfall.png"),
        show=False,
    )
    lime_html_path = LIME_explainer.plot_html(
        model_input,
        model.predict_proba,
        num_features=model_input.shape[1],
        save_path=str(output_dir / "lime_user_prediction.html"),
    )

    # ICE: compute and plot for each configured feature
    ice_results = ICE_explainer.explain_features(
        model_input_row=model_input,
        feature_names=ICE_FEATURES,
        train_data=train_data,
        num_points=5,
    )

    ice_plot_paths = {}
    for feat in ICE_FEATURES:
        feat_path = output_dir / f"ice_{feat}.png"
        ice_plot_paths[feat] = ICE_explainer.plot_feature(
            ice_results[feat],
            save_path=str(feat_path),
            title=f"ICE - {feat}",
        )

    # Currently we only need total feature summaries for LLM explanation
    # Later we can expand to include `top_risk_increase_features` and `top_risk_decrease_features` if needed
    ice_payload = format_ice_payload_for_llm(ice_results, top_n=3)['feature_summaries']

    print("\n\nSaved explanation plots:")
    print(f"- SHAP force plot (HTML): {shap_force_path}")
    print(f"- SHAP waterfall (PNG): {shap_waterfall_path}")
    print(f"- LIME explanation (HTML): {lime_html_path}")
    print("- ICE plots:")
    for feat, path in ice_plot_paths.items():
        print(f"  - {feat}: {path}")

    print("\n\nICE payload for LLM (preview):")
    print(json.dumps(ice_payload, indent=2, ensure_ascii=False, default=str))

    # LLM explanation with SHAP/LIME + ICE payload
    llm_result = LLM_explainer.explain_prediction(
        raw_input=normalized_input,
        model_feature_values=model_input.iloc[0].to_dict(),
        prediction_label="Disease" if prediction[0] == 1 else "No Disease",
        prediction_prob=prediction_proba[0][1],
        shap_contributions=shap_top,
        lime_contributions=lime_top,
        ice_payload=ice_payload,
        audience=audience,
        top_n=shap_top.__len__(),  # include all features
    )
    print("\n\nLLM explanation:")
    print(llm_result)

if __name__ == "__main__":
    # 1. Train the model, run only once because it will save the trained model and processed training data for later use in prediction and explanation.
    train_model()

    # 2. Predict on single entry and generate explanations for doctor and patient audiences.
    predict_and_explain_entry()