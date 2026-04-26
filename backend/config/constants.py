"""Constants and configuration for XAI Cardiovascular Disease Prediction System."""

DATA_SEPARATOR = ";"

ICE_FEATURES = [
    "age",
    "bmi",
    "cholesterol",
    "glucose",
    "smoke",
    "alcohol",
    "physical_activity"
]

# Feature columns
RAW_NUMERIC_COLS = [
    "age",
    "height",
    "weight",
    "systolic",
    "diastolic"
]

# Gender, smoking, alcohol, physical activity are binary but stored as numeric (0/1) so we do not need to one-hot encode them
MODEL_CATEGORICAL_COLS = [
    "cholesterol", 
    "glucose"
]

# Model feature names (after one-hot encoding)
MODEL_FEATURE_NAMES = [
    "age",
    "height",
    "weight",
    "systolic",
    "diastolic",
    "bmi",
    "gender",
    "cholesterol_2",
    "cholesterol_3",
    "glucose_2",
    "glucose_3",
    "smoke",
    "alcohol",
    "physical_activity",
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
    "gender",
    "cholesterol_2",
    "cholesterol_3",
    "glucose_2",
    "glucose_3",
    "smoke",
    "alcohol",
    "physical_activity",
]

# Feature meanings (for explainability)
OHE_FEATURE_MEANINGS = {
    "age":               "Tuổi (năm)",
    "height":            "Chiều cao (cm)",
    "weight":            "Cân nặng (kg)",
    "bmi":               "Chỉ số khối cơ thể (kg/m²)",
    "systolic":          "Huyết áp tâm thu (mmHg)",
    "diastolic":         "Huyết áp tâm trương (mmHg)",
    "gender":            "Giới tính (0=nữ, 1=nam)",
    "smoke":             "Hút thuốc (0=không, 1=có)",
    "alcohol":           "Uống rượu (0=không, 1=có)",
    "physical_activity": "Hoạt động thể chất (0=không, 1=có)",

    # Cholesterol và glucose được mã hóa từ thang 3 mức (1=bình thường, 2=trên BT, 3=rất cao)
    # Mức 1 (bình thường) = cả _2 và _3 đều bằng 0 (baseline, không có cột riêng)
    "cholesterol_2":     "Cholesterol trên bình thường (0=không, 1=có) — so với baseline bình thường",
    "cholesterol_3":     "Cholesterol rất cao (0=không, 1=có) — so với baseline bình thường",
    "glucose_2":         "Glucose trên bình thường (0=không, 1=có) — so với baseline bình thường",
    "glucose_3":         "Glucose rất cao (0=không, 1=có) — so với baseline bình thường",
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

# ICE
# Numeric ICE uses a local adaptive range around current value:
# delta = max(current * pct, min_step, std_scale * train_std)
# then clipped to train quantile bounds and valid minimum.
ICE_NUM_POINTS_DEFAULT = 10
ICE_TRAIN_LOWER_QUANTILE = 0.01
ICE_TRAIN_UPPER_QUANTILE = 0.99

ICE_LOCAL_PCT_BY_FEATURE = {
    "age": 0.10,
    "bmi": 0.08,
}

ICE_MIN_STEP_BY_FEATURE = {
    "age": 2.0,
    "bmi": 1.0,
}

ICE_STD_SCALE_BY_FEATURE = {
    "age": 0.50,
    "bmi": 0.50,
}

ICE_NUMERIC_VALID_MIN = {
    "age": 0.0,
    "bmi": 0.001,
}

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
