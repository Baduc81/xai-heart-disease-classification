"""LLM-based explanation using Gemini/Vertex AI."""

import json
import os
import re
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from google import genai
from google.genai import types
from backend.config import (
    LLM_MODEL, LLM_PROJECT_ID, LLM_LOCATION, LLM_THINKING_BUDGET,
    OHE_FEATURE_MEANINGS, GOOGLE_APPLICATION_CREDENTIALS, KNOWN_PROTECTIVE_DIRECTION,
    GEMINI_API_KEY
)
from backend.utils import get_logger

logger = get_logger(__name__)


class LLMExplainer:
    """LLM-based explanation using Gemini/Vertex AI."""
    
    def __init__(
        self,
        model_name: str = None,
        project_id: str = None,
        location: str = None,
        credentials_path: str = None,
        api_key: str = None,
    ):
        """
        Initialize LLM explainer with Gemini API.
        
        Args:
            model_name: Model name (default: from config)
            project_id: GCP project ID (default: from config)
            location: GCP location (default: from config)
            credentials_path: Path to service account key (default: from config)
            api_key: Gemini API key (default: from config env var)
        """
        self.model_name = model_name or LLM_MODEL
        self.project_id = project_id or LLM_PROJECT_ID
        self.location = location or LLM_LOCATION
        
        # Use API key if provided, otherwise fall back to service account
        api_key = api_key or GEMINI_API_KEY

        try:
            if api_key:
                # Use API key authentication (simpler, for public API)
                self.client = genai.Client(api_key=api_key)
                logger.info("Initialized LLM Explainer with API key (model={})".format(self.model_name))
            else:
                # Fall back to service account authentication (Vertex AI)
                if credentials_path is None:
                    credentials_path = GOOGLE_APPLICATION_CREDENTIALS
                
                if os.path.exists(credentials_path):
                    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path
                    logger.info(f"Set credentials: {credentials_path}")
                else:
                    logger.warning(f"Credentials file not found: {credentials_path}")
                
                self.client = genai.Client(
                    vertexai=True,
                    project=self.project_id,
                    location=self.location,
                )
                logger.info(f"Initialized LLM Explainer with Vertex AI (model={self.model_name})")
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            self.client = None
    
    @staticmethod
    def _extract_feature_from_lime_desc(lime_desc: str) -> Optional[str]:
        """
        Extract the first feature token from a LIME rule string.

        This helper is used to map a human-readable LIME condition back
        to a feature key so we can apply patient-safety filtering.

        Args:
            lime_desc: LIME rule text, e.g. ``"smoke <= 0.00"``.

        Returns:
            Extracted feature name, or ``None`` if no token is found.

        Example input:
            lime_desc = "physical_activity > 0.50"

        Example output:
            "physical_activity"
        """
        if not lime_desc:
            return None
        match = re.search(r"[A-Za-z_][A-Za-z0-9_]*", str(lime_desc))
        return match.group(0) if match else None

    @staticmethod
    def _is_binary_like(value: Any) -> bool:
        """
        Check whether a value can be interpreted as binary (0/1).

        Args:
            value: Any scalar value from patient or model-feature space.

        Returns:
            ``True`` if value maps to 0 or 1, otherwise ``False``.

        Example input:
            value = "1"

        Example output:
            True
        """
        try:
            return float(value) in {0.0, 1.0}
        except Exception:
            return False

    def _is_contradictory_for_patient(
        self,
        feature: str,
        contribution_value: float,
        feature_values: Dict[str, Any],
    ) -> bool:
        """
        Determine whether a contribution is contradictory to known protective direction.

        This version does not inspect the feature value at all. It only checks the
        contribution sign against ``KNOWN_PROTECTIVE_DIRECTION``:
        - ``None``: skip filtering
        - ``False``: contribution must be positive (increase risk)
        - ``True``: contribution must be negative (decrease risk)

        Args:
            feature: Feature name (e.g. ``"smoke"``, ``"physical_activity"``).
            contribution_value: SHAP/LIME signed contribution value.
            feature_values: Dictionary of current feature values.

        Returns:
            ``True`` if contribution direction contradicts known medical direction,
            else ``False``.

        Example input:
            feature = "smoke"
            contribution_value = -0.08
            feature_values = {"smoke": 1}

        Example output:
            True
            # Because smoke has direction=False, so contribution should be positive.
        """
        expected = KNOWN_PROTECTIVE_DIRECTION.get(feature, None)
        if expected is None:
            return False

        contribution_value = float(contribution_value)

        if expected is False:
            return contribution_value < 0

        return contribution_value > 0

    def _filter_contributions_for_patient(
        self,
        shap_contributions: List[Tuple[str, float]],
        lime_contributions: List[Tuple[str, float]],
        feature_values: Dict[str, Any],
    ) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
        """
        Filter out contradictory SHAP/LIME factors for patient-facing narrative.

        Args:
            shap_contributions: List of ``(feature, value)`` from SHAP.
            lime_contributions: List of ``(rule_text, value)`` from LIME.
            feature_values: Dictionary of model/raw feature values for current case.

        Returns:
            Tuple:
            - filtered SHAP contributions
            - filtered LIME contributions

        Example input:
            shap_contributions = [("smoke", -0.10), ("bmi", 0.12)]
            lime_contributions = [("smoke > 0.50", -0.07), ("bmi > 30", 0.09)]
            feature_values = {"smoke": 1, "bmi": 31.2}

        Example output:
            ([("bmi", 0.12)], [("bmi > 30", 0.09)])
        """
        shap_filtered: List[Tuple[str, float]] = []
        for feature, value in shap_contributions:
            if self._is_contradictory_for_patient(feature, value, feature_values):
                continue
            shap_filtered.append((feature, value))

        lime_filtered: List[Tuple[str, float]] = []
        for lime_desc, value in lime_contributions:
            feature = self._extract_feature_from_lime_desc(lime_desc)
            if feature and self._is_contradictory_for_patient(feature, value, feature_values):
                continue
            lime_filtered.append((lime_desc, value))

        return shap_filtered, lime_filtered

    def build_prompt(
        self,
        raw_input: pd.DataFrame,
        model_feature_values: Optional[Dict[str, Any]],
        prediction_label: str,
        prediction_prob: float,
        shap_contributions: List[Tuple[str, float]],
        lime_contributions: List[Tuple[str, float]],
        ice_payload: Optional[Dict[str, Any]] = None,
        audience: str = "patient",
        top_n: int = 5,
    ) -> str:
        """
        Build audience-aware prompt for prediction explanation.

        Args:
            raw_input: Raw patient input DataFrame
            model_feature_values: One-hot encoded model-space feature values
            prediction_label: Predicted label
            prediction_prob: Positive-class probability
            shap_contributions: SHAP contributions
            lime_contributions: LIME contributions
            ice_payload: ICE payload for trend context
            audience: `patient` or `doctor`
            top_n: Number of factors to include

        Returns:
            Prompt text tailored to the target audience

        Example input:
            raw_input = pd.DataFrame([{"age": 48, "smoke": 0}])
            model_feature_values = {"smoke": 0, "cholesterol_2": 1}
            prediction_label = "No Disease"
            prediction_prob = 0.23
            shap_contributions = [("smoke", -0.05), ("cholesterol_2", 0.08)]
            lime_contributions = [("smoke <= 0.50", -0.03)]
            audience = "patient"

        Example output:
            A Vietnamese prompt string containing:
            - patient data section
            - prediction section
            - filtered factors section (for patient audience)
        """
        audience = (audience or "patient").strip().lower()
        if audience not in {"patient", "doctor"}:
            raise ValueError("audience must be either 'patient' or 'doctor'")

        patient_data = raw_input.iloc[0].to_dict() if isinstance(raw_input, pd.DataFrame) else raw_input
        feature_values = dict(patient_data)
        if model_feature_values:
            feature_values.update(model_feature_values)
        ohe_text = "\n".join([f"- {k}: {v}" for k, v in OHE_FEATURE_MEANINGS.items()])
        ice_text = json.dumps(ice_payload, ensure_ascii=False, indent=2) if ice_payload else "N/A"

        if audience == "patient":
            safe_shap, safe_lime = self._filter_contributions_for_patient(
                shap_contributions=shap_contributions,
                lime_contributions=lime_contributions,
                feature_values=feature_values,
            )
            shap_top = safe_shap[:top_n] if safe_shap else []
            lime_top = safe_lime[:top_n] if safe_lime else []

            shap_text = "\n".join([f"- {k}: {v:.4f}" for k, v in shap_top])
            lime_text = "\n".join([f"- {k}: {v}" for k, v in lime_top])

            return f"""
                You are a cardiologist speaking directly with your patient about their 
                cardiovascular screening result. Your tone is warm, clear, and reassuring.

                == DECODING REFERENCE (internal use only) ==
                Use this ONLY to interpret the factor analysis below.
                Never output these variable names or technical terms in your response.
                {ohe_text}

                == PATIENT INFORMATION ==
                {patient_data}

                == SCREENING RESULT ==
                Predicted probability of cardiovascular disease: {prediction_prob:.1%}
                Conclusion: {prediction_label}

                == CONTRIBUTING FACTORS (pre-filtered for clinical validity) ==
                The following factors have been identified as clinically relevant 
                for this patient. Negative values reduce risk, positive values increase risk.

                Top SHAP contributions:
                {shap_text}

                Top LIME contributions:
                {lime_text}

                == ICE SENSITIVITY (internal reference only) ==
                Shows how predicted risk would change if certain values were different.
                Never describe this as a simulation or technical analysis to the patient.
                {ice_text}

                == INSTRUCTIONS ==

                STEP 1 — SILENT PRE-CHECK (never show this in output):
                Before writing, review each contributing factor above and silently discard any that:
                - Contradict established medical knowledge
                (e.g. not smoking increases risk, physical activity increases risk)
                - Have negligible magnitude (|value| < 0.02)
                - Lack a clear clinical explanation for this patient's specific values
                Use ICE data to support your reasoning about which factors matter most,
                but do not mention ICE, simulations, or hypothetical scenarios to the patient.

                STEP 2 — WRITE the response in Vietnamese using this structure:

                1. OPENING (1-2 sentences)
                State the overall result in plain, reassuring language.
                Example: "Kết quả sàng lọc của anh/chị cho thấy nguy cơ mắc bệnh tim mạch 
                hiện tại ở mức thấp — đây là tin rất tốt."

                2. WHAT IS PROTECTING YOUR HEART
                List only factors with clear clinical significance.
                For each: [plain name] — because your [specific value] is within 
                the [clinical threshold, e.g. "ideal range below 120/80 mmHg"].
                Use real thresholds (WHO BMI, ACC/AHA 2017 BP guidelines, etc.).

                3. WHAT TO WATCH OUT FOR (only if genuinely abnormal values exist)
                Only include factors where the patient's value falls outside 
                a recognized clinical norm. Explain why it matters for heart health.
                If nothing is abnormal, skip this section entirely.

                4. PRACTICAL ADVICE (2-3 points, only if section 3 is non-empty)
                Concrete, actionable steps based strictly on section 3.
                Do not invent advice for issues not present in the data.

                5. CLOSING (1 sentence)
                Encouraging and forward-looking.

                == HARD CONSTRAINTS ==
                - NEVER mention: SHAP, LIME, ICE, AI model, probability scores, 
                contribution values, feature names in technical form (e.g. cholesterol_2),
                one-hot encoding, or any model internals
                - NEVER fabricate health issues not present in the patient data
                - NEVER include advice if no risk factors were identified in section 3
                - MUST use standard clinical thresholds when referencing any value
                - Output language: Vietnamese
                - Address patient as "anh/chị", refer to yourself as "tôi"
                - Length: 250-400 words
                """.strip()

        # Doctor audience: provide full technical transparency without filtering.
        shap_top = shap_contributions[:top_n] if shap_contributions else []
        lime_top = lime_contributions[:top_n] if lime_contributions else []
        shap_text = "\n".join([f"- {k}: {v:.4f}" for k, v in shap_top])
        lime_text = "\n".join([f"- {k}: {v}" for k, v in lime_top])

        return f"""
            You are a clinical AI specialist presenting cardiovascular prediction results 
            to a cardiologist colleague. Communicate as two medical professionals 
            in a case discussion — analytical, evidence-based, and transparent about 
            model limitations.

            == FEATURE ENCODING REFERENCE ==
            {ohe_text}

            == PATIENT PROFILE ==
            {patient_data}

            == MODEL OUTPUT ==
            Predicted probability of CVD: {prediction_prob:.3f}
            Predicted label: {prediction_label}
    

            == SHAP CONTRIBUTIONS (global, model-level) ==
            Negative = reduces predicted risk | Positive = increases predicted risk
            {shap_text}

            == LIME CONTRIBUTIONS (local, instance-level) ==
            {lime_text}

            == ICE SENSITIVITY (individual conditional expectation) ==
            {ice_text}

            == ANALYSIS REQUIRED ==

            Structure your response with the following sections:

            1. PREDICTION SUMMARY
            - State predicted label and probability
            - Assess confidence: is this a borderline case (prob between 0.40-0.60)?
            - Flag if further clinical validation is especially warranted

            2. KEY CONTRIBUTING FEATURES
            For each feature with |SHAP| > 0.05 or |LIME| > 0.02:
            - Patient's actual value
            - Contribution direction and magnitude from both SHAP and LIME
            - Whether SHAP and LIME agree or diverge
            - Cross-reference with clinical guidelines (ACC/AHA, ESC, WHO)

            3. ANOMALY FLAGS (required section — state "None detected" if clean)
            Explicitly identify any contribution that contradicts medical evidence.
            For each anomaly:
            - Feature name, patient value, contribution direction
            - Most likely cause: class imbalance, confounding, collinearity,
                sparse training data in this region, or local model artifact
            - Estimated impact on overall prediction reliability

            4. SHAP vs LIME COMPARISON
            - Points of agreement between global (SHAP) and local (LIME) explanations
            - Significant discrepancies and likely reason
            - Which explanation is more reliable for this specific instance and why

            5. ICE ANALYSIS
            - For the most sensitive features (largest range_delta):
                describe how predicted risk shifts across the feature range
            - Flag any non-monotonic behavior or clinically unexpected trends
            - Note features where ICE shows high sensitivity but SHAP/LIME show low contribution (or vice versa)

            6. CLINICAL ASSESSMENT
            - Does the model output align with your clinical intuition for this profile?
            - How would traditional risk scores (Framingham, SCORE2) likely assess this patient?
            - Recommended follow-up or intervention if applicable

            7. MODEL LIMITATIONS FOR THIS CASE
            Identify what clinically relevant information is absent from this dataset
            that could materially affect the prediction, e.g.:
            - Family history, LDL/HDL breakdown, ECG findings, medication history,
                duration of hypertension, lifestyle details beyond binary flags

            == FORMAT REQUIREMENTS ==
            - Use the section headers above exactly as written
            - If comparing more than 3 features in section 2, use a markdown table:
            | Feature | Value | SHAP | LIME | Agreement | Clinical note |
            - Cite specific guidelines when referencing thresholds
            - Output language: Vietnamese
            - Tone: collegial, analytical, critical where needed
            - Length: 500-700 words
            """.strip()

    def explain_prediction(
        self,
        raw_input: pd.DataFrame,
        model_feature_values: Optional[Dict[str, Any]],
        prediction_label: str,
        prediction_prob: float,
        shap_contributions: List[Tuple[str, float]],
        lime_contributions: List[Tuple[str, float]],
        ice_payload: Optional[Dict[str, Any]] = None,
        audience: str = "patient",
        top_n: int = 5,
    ) -> str:
        """
        Generate natural language explanation for a prediction.
        
        Args:
            raw_input: Raw input DataFrame
            model_feature_values: One-hot encoded model-space feature values
            prediction_label: Predicted label ('Disease' or 'No Disease')
            prediction_prob: Prediction probability
            shap_contributions: List of (feature, value) from SHAP
            lime_contributions: List of (feature, value) from LIME
            ice_payload: Structured ICE data for trend-based recommendation
            audience: Prompt audience, either `patient` or `doctor`
            top_n: Number of top features to include
        
        Returns:
            Natural language explanation text
        """
        if self.client is None:
            logger.warning("LLM client not initialized, returning placeholder")
            return "LLM explanation not available"
        prompt = self.build_prompt(
            raw_input=raw_input,
            model_feature_values=model_feature_values,
            prediction_label=prediction_label,
            prediction_prob=prediction_prob,
            shap_contributions=shap_contributions,
            lime_contributions=lime_contributions,
            ice_payload=ice_payload,
            audience=audience,
            top_n=top_n,
        )
        # return prompt
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=LLM_THINKING_BUDGET
                    )
                ),
            )
            logger.info("Generated LLM explanation")
            return response.text
        except Exception as e:
            logger.error(f"LLM explanation failed: {e}")
            return f"LLM explanation error: {str(e)}"
    
    def explain_counterfactual(
        self,
        feature_name: str,
        cf_results: List[Dict],
        base_prediction_prob: float,
    ) -> str:
        """
        Generate explanation for counterfactual analysis.
        
        Args:
            feature_name: Feature being analyzed
            cf_results: Counterfactual analysis results
            base_prediction_prob: Original prediction probability
        
        Returns:
            Natural language explanation
        """
        if self.client is None:
            logger.warning("LLM client not initialized")
            return "LLM explanation not available"
        
        lines = [
            f"- {feature_name} = {row['value']:.4f} -> P(disease) = {row['prediction_prob']:.4f}"
            for row in cf_results
        ]
        
        feature_meaning = OHE_FEATURE_MEANINGS.get(feature_name, feature_name)
        
        prompt = f"""
            Bạn là trợ lý giải thích mô hình y tế.

            Ý nghĩa của biến đang thay đổi:
            - {feature_name}: {feature_meaning}

            Biến động dự đoán khi thay đổi biến này:
            {chr(10).join(lines)}

            Xác suất ban đầu của bệnh: {base_prediction_prob:.4f}

            Hãy giải thích ngắn gọn bằng tiếng Việt: biến này ảnh hưởng thế nào đến nguy cơ bệnh,
            và xu hướng dự đoán thay đổi ra sao.
            Chỉ dựa trên dữ liệu đã cho, không thêm kiến thức mới ngoài kết quả counterfactual.
            """.strip()
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=LLM_THINKING_BUDGET
                    )
                ),
            )
            logger.info("Generated counterfactual explanation")
            return response.text
        except Exception as e:
            logger.error(f"Counterfactual explanation failed: {e}")
            return f"Error: {str(e)}"
