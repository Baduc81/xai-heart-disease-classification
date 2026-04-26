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
# Do not need weight and height because we will use BMI instead, and they are not used by the model directly.
MODEL_FEATURE_NAMES = [
    "age",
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
    # Numeric features
    "age":               "Age (years)",
    "height":            "Height (cm)",
    "weight":            "Weight (kg)",
    "bmi":               "Body Mass Index (kg/m²)",
    "systolic":          "Systolic blood pressure (mmHg)",
    "diastolic":         "Diastolic blood pressure (mmHg)",

    # Binary features
    "gender":            "Gender (0=female, 1=male)",
    "smoke":             "Smoking (0=no, 1=yes)",
    "alcohol":           "Alcohol intake (0=no, 1=yes)",
    "physical_activity": "Physical activity (0=no, 1=yes)",

    # Cholesterol and glucose are one-hot encoded from a 3-level ordinal scale:
    #   Level 1 (normal)       = both _2 and _3 are 0 (baseline, no separate column)
    #   Level 2 (above normal) = _2=1, _3=0
    #   Level 3 (well above)   = _2=0, _3=1
    "cholesterol_2":     "Cholesterol above normal (0=no, 1=yes) — relative to normal baseline",
    "cholesterol_3":     "Cholesterol well above normal (0=no, 1=yes) — relative to normal baseline",
    "glucose_2":         "Glucose above normal (0=no, 1=yes) — relative to normal baseline",
    "glucose_3":         "Glucose well above normal (0=no, 1=yes) — relative to normal baseline",
}

# Known direction from domain knowledge for patient-safe filtering.
# True  -> higher value is more protective
# False -> lower value is more protective
# None  -> do not apply direction filtering
KNOWN_PROTECTIVE_DIRECTION = {
    "systolic": False,
    "diastolic": False,
    "bmi": False,
    "age": None,
    "cholesterol_2": False,
    "cholesterol_3": False,
    "glucose_2": False,
    "glucose_3": False,
    "smoke": False,
    "alcohol": False,
    "physical_activity": True,
    "gender": None,
    "height": None,
    "weight": None,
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
