"""Constants and configuration for XAI Cardiovascular Disease Prediction System."""

DATA_SEPARATOR = ";"

# Feature columns
RAW_NUMERIC_COLS = [
    "age",
    "height",
    "weight",
    "systolic",
    "diastolic"
]

MODEL_CATEGORICAL_COLS = [
    "gender", 
    "cholesterol", 
    "glucose",
    "smoke",
    "alcohol",
    "physical_activity"
]

# Model feature names (after one-hot encoding)
MODEL_FEATURE_NAMES = [
    "age",
    "height",
    "weight",
    "systolic",
    "diastolic",
    "bmi",
    "gender_2",
    "cholesterol_2",
    "cholesterol_3",
    "glucose_2",
    "glucose_3",
    "smoke_1",
    "alcohol_1",
    "physical_activity_1",
]

MODEL_FEATURE_NUMERIC_COLS = [
    "age",
    "height",
    "weight",
    "systolic",
    "diastolic",
    "bmi",
]

MODEL_FEATURE_BOOLEAN_COLS = [
    "gender_2",
    "cholesterol_2",
    "cholesterol_3",
    "glucose_2",
    "glucose_3",
    "smoke_1",
    "alcohol_1",
    "physical_activity_1",
]

# Feature meanings (for explainability)
OHE_FEATURE_MEANINGS = {
    "gender_2": "Giới tính nam (1 = nam, 0 = nữ)",
    "cholesterol_2": "Cholesterol mức trên bình thường (so với mốc normal)",
    "cholesterol_3": "Cholesterol mức rất cao (so với mốc normal)",
    "glucose_2": "Glucose mức trên bình thường (so với mốc normal)",
    "glucose_3": "Glucose mức rất cao (so với mốc normal)",
    "smoke_1": "Hút thuốc (1 = có, 0 = không)",
    "alcohol_1": "Uống rượu (1 = có, 0 = không)",
    "physical_activity_1": "Hoạt động thể chất (1 = có, 0 = không)"
}

# ----------------------------------------------------------------------------
# DATA PROCESSING CONFIGURATION
TRAIN_TEST_SPLIT_RATIO = 0.2
RANDOM_STATE = 42

# Outlier removal (IQR method)
OUTLIER_IQR_FACTOR = 1.5
OUTLIER_COLS = ["systolic", "diastolic", "bmi", "glucose", "cholesterol"]

# ----------------------------------------------------------------------------
# MODEL CONFIGURATION
MODELS_TO_TRAIN = ["logistic_regression", "decision_tree", "xgboost"]
BEST_MODEL_NAME = "xgboost"  # Default model for deployment

# Hyperparameters
LR_MAX_ITER = 1000
DT_MAX_DEPTH = 5
XGB_EVAL_METRIC = "logloss"

# ----------------------------------------------------------------------------
# EXPLAINABILITY CONFIGURATION

# SHAP
SHAP_EXPLAINER_TYPE = "TreeExplainer"  # For tree-based models

# LIME
LIME_NUM_FEATURES = 8
LIME_NUM_SAMPLES = 5000

# Counterfactual
CF_NUM_VALUES = 10

# LLM (Gemini/Vertex AI)
LLM_MODEL = "gemini-2.5-flash"
LLM_PROJECT_ID = "composed-night-492004-i9"
LLM_LOCATION = "global"
LLM_THINKING_BUDGET = 0  # No extended thinking for fast response

# ----------------------------------------------------------------------------
# PREDICTION THRESHOLD
DISEASE_PREDICTION_THRESHOLD = 0.5  # class 1 if prob >= 0.5

# ----------------------------------------------------------------------------
# RESPONSES & MESSAGES
CLASS_NAMES = ["No Disease", "Disease"]
PREDICTION_LABELS = {
    0: "No Disease (Không bị bệnh)",
    1: "Disease (Bị bệnh)",
}
