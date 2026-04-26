"""LLM-based explanation using Gemini/Vertex AI."""

import json
import os
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from google import genai
from google.genai import types
from backend.config import (
    LLM_MODEL, LLM_PROJECT_ID, LLM_LOCATION, LLM_THINKING_BUDGET,
    OHE_FEATURE_MEANINGS, GOOGLE_APPLICATION_CREDENTIALS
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
    ):
        """
        Initialize LLM explainer with Vertex AI credentials.
        
        Args:
            model_name: Model name (default: from config)
            project_id: GCP project ID (default: from config)
            location: GCP location (default: from config)
            credentials_path: Path to service account key (default: from config)
        """
        # Set credentials
        if credentials_path is None:
            credentials_path = GOOGLE_APPLICATION_CREDENTIALS
        
        if os.path.exists(credentials_path):
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path
            logger.info(f"Set credentials: {credentials_path}")
        else:
            logger.error(f"Credentials file not found: {credentials_path}")
        # Initialize client
        self.model_name = model_name or LLM_MODEL
        self.project_id = project_id or LLM_PROJECT_ID
        self.location = location or LLM_LOCATION
        
        try:
            self.client = genai.Client(
                vertexai=True,
                project=self.project_id,
                location=self.location,
            )
            logger.info(f"Initialized LLM Explainer (model={self.model_name})")
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            self.client = None
    
    def explain_prediction(
        self,
        raw_input: pd.DataFrame,
        prediction_label: str,
        prediction_prob: float,
        shap_contributions: List[Tuple[str, float]],
        lime_contributions: List[Tuple[str, float]],
        ice_payload: Optional[Dict[str, Any]] = None,
        top_n: int = 5,
    ) -> str:
        """
        Generate natural language explanation for a prediction.
        
        Args:
            raw_input: Raw input DataFrame
            prediction_label: Predicted label ('Disease' or 'No Disease')
            prediction_prob: Prediction probability
            shap_contributions: List of (feature, value) from SHAP
            lime_contributions: List of (feature, value) from LIME
            ice_payload: Structured ICE data for trend-based recommendation
            top_n: Number of top features to include
        
        Returns:
            Natural language explanation text
        """
        if self.client is None:
            logger.warning("LLM client not initialized, returning placeholder")
            return "LLM explanation not available"
        
        # Format contributions
        shap_top = shap_contributions[:top_n] if shap_contributions else []
        lime_top = lime_contributions[:top_n] if lime_contributions else []

        shap_text = "\n".join([f"- {k}: {v:.4f}" for k, v in shap_top])
        lime_text = "\n".join([f"- {k}: {v}" for k, v in lime_top])
        ice_text = json.dumps(ice_payload, ensure_ascii=False, indent=2) if ice_payload else "N/A"
        ohe_text = "\n".join([f"- {k}: {v}" for k, v in OHE_FEATURE_MEANINGS.items()])
        
        patient_data = raw_input.iloc[0].to_dict() if isinstance(raw_input, pd.DataFrame) else raw_input
        

        prompt = f"""
        Bạn là bác sĩ tim mạch đang giải thích kết quả sàng lọc cho bệnh nhân của mình. Hãy nói chuyện trực tiếp với bệnh nhân bằng ngôn ngữ thân thiện, rõ ràng — không dùng thuật ngữ kỹ thuật như SHAP, LIME, mô hình, feature, contribution.

        Ý nghĩa các cột one-hot sau chuẩn hóa:
        {ohe_text}

        == DỮ LIỆU BỆNH NHÂN ==
        {patient_data}

        == KẾT QUẢ DỰ ĐOÁN ==
        Xác suất mắc bệnh tim mạch: {prediction_prob:.1%}
        Kết luận: {prediction_label}

        == CÁC YẾU TỐ QUAN TRỌNG (từ phân tích mô hình) ==
        Top SHAP contributions (model-level explanation):
        {shap_text if shap_text else "N/A"}

        Top LIME contributions (local explanation):
        {lime_text if lime_text else "N/A"}

        == ICE FEATURE SENSITIVITY (Individual Conditional Expectation) ==
        {ice_text}

        == HƯỚNG DẪN VIẾT ==

        BƯỚC 1 — LỌC DỮ LIỆU (không hiển thị bước này):
        Trước khi viết, hãy xem xét từng yếu tố đóng góp. Bỏ qua hoàn toàn bất kỳ yếu tố nào mà:
        - Chiều hướng đóng góp mâu thuẫn với kiến thức y khoa đã được công nhận
        (ví dụ: không hút thuốc mà tăng nguy cơ, hoạt động thể chất mà tăng nguy cơ)
        - Độ lớn đóng góp quá nhỏ (< 0.01) không có ý nghĩa lâm sàng
        - Biến nhân khẩu học cơ bản (chiều cao đơn thuần) mà không có giải thích y khoa rõ ràng

        BƯỚC 2 — VIẾT GIẢI THÍCH theo cấu trúc:

        1. Mở đầu ấm áp (1-2 câu): Kết quả tổng quát và mức độ nguy cơ hiện tại bằng ngôn ngữ dễ hiểu.

        2. Các yếu tố đang bảo vệ sức khỏe của bạn (chỉ nêu yếu tố có ý nghĩa lâm sàng):
        Với mỗi yếu tố, giải thích: [tên dễ hiểu] vì [chỉ số cụ thể] nằm trong ngưỡng [tốt/bình thường/lý tưởng là bao nhiêu].
        Ví dụ: "Huyết áp của anh đang rất tốt ở mức 110/70 mmHg — ngưỡng lý tưởng là dưới 120/80 mmHg, điều này giúp giảm đáng kể gánh nặng cho tim."

        3. Các điểm cần chú ý (nếu có):
        Chỉ nêu yếu tố thực sự có giá trị bất thường so với ngưỡng y khoa chuẩn.
        Giải thích tại sao điều này quan trọng với sức khỏe tim mạch.

        4. Lời khuyên thực tế (2-3 điểm, cụ thể và thực hiện được):
        Dựa trên những điểm cần chú ý ở trên. Không bịa thêm vấn đề không có trong dữ liệu.

        5. Kết thúc động viên (1 câu ngắn).

        == RÀNG BUỘC QUAN TRỌNG ==
        - KHÔNG được đề cập: SHAP, LIME, mô hình AI, xác suất kỹ thuật, contribution score
        - PHẢI dùng ngưỡng y khoa chuẩn khi giải thích số liệu (BMI WHO, huyết áp ACC/AHA 2017, v.v.)
        - KHÔNG bịa đặt vấn đề sức khỏe không có trong dữ liệu
        - Nếu một yếu tố trong dữ liệu mô hình mâu thuẫn với y khoa, hãy bỏ qua nó
        - Độ dài: 250-400 từ
        - Xưng hô: "anh/chị" với bệnh nhân, xưng "tôi" là bác sĩ
        """.strip()
        
        try:
            return prompt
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
