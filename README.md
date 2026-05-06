> Project Description
# Explainable AI for Cardiovascular Disease Risk Prediction

## 1. Problem Statement
Dự án xây dựng một hệ thống dự đoán nguy cơ bệnh tim mạch từ dữ liệu lâm sàng, kết hợp với các kỹ thuật Explainable Artificial Intelligence nhằm:

Tăng độ chính xác dự đoán
Giải thích rõ ràng quyết định của mô hình
Hỗ trợ người dùng (bệnh nhân & bác sĩ) hiểu và hành động dựa trên kết quả

Trong y tế, AI thường bị coi là “black box”, làm giảm độ tin cậy của hệ thống.
Do đó, explainability là yếu tố cốt lõi của hệ thống này.

## 2. System Overview
Hệ thống gồm 2 thành phần chính:

- Backend (Model + XAI pipeline)
- Frontend (Interactive Web App – Streamlit)

## 3. Backend Design
### 3.1 Data Processing & Feature Engineering

**Dữ liệu**: Cardiovascular Disease Dataset (~70,000 samples)

**Các bước xử lý**:
- Xử lý missing values
- Loại bỏ outliers (IQR)
- Chuẩn hóa dữ liệu (scaling)
- Feature engineering:
- Tạo BMI từ height & weight
- Rename features (systolic, diastolic)
- Encoding:
    - One-hot encoding (gender, cholesterol, glucose)

### 3.2 Model Training
- Huấn luyện và so sánh 3 mô hình:
    - Logistic Regression
    - Decision Tree
    - XGBoost
- Output:
    - Accuracy, F1-score, ROC-AUC
- Chọn model tốt nhất để deploy

### 3.3 Model Improvement via Explainability
Sử dụng SHAP để:
- Phát hiện feature quan trọng
- Phát hiện feature noise

Loại bỏ / điều chỉnh feature

Retrain model

So sánh:
- Model (1): ban đầu
- Model (2): sau khi optimize bằng XAI

### 3.4 Explainability Layer
#### Local Explanation
- SHAP
    - summary, force, waterfall
- LIME

Nhằm giải thích prediction cho từng user

#### Feature Effect Analysis
**ICE (Individual-level)**
- Phân tích:
    - Khi thay đổi 1 feature (age, Cholesterol, Glucose, Smoking, Alcohol intake, Physical activity )
    - Prediction của user thay đổi như thế nào

**ALE (Global-level)**
- Chưa triển khai trong phiên bản hiện tại (future work)

### 3.5 LLM Integration (Explainability to Natural Language)
Sử dụng LLM (Gemini / Vertex AI):

- Input:
    - Feature của user
    - Prediction + probability
    - SHAP + LIME
    - ICE
- Output:
    - Giải thích bằng ngôn ngữ tự nhiên
    - Khuyến nghị hành động

## 4. Frontend Design (Streamlit)
### 4.1 User Input
- User nhập các thông số: age, BMI, systolic, glucose, etc.
- Hỗ trợ (Optional):
    - Thiếu dữ liệu thì có thể hỗ trợ điền giá trị
    - Dựa vào những thông tin user đã nhập, tìm các mẫu dữ liệu tương tự trong tập dataset và lấy các cột cần thiết để điền vào các thông tin còn thiếu của user

### 4.2 Prediction Display

- Prediction Card:
    - Risk (%)
    - Label (disease / no disease)

### 4.3 Local Explanation
Layout:
| Left | Right |
| ---- | ----- |
| LIME | SHAP  |

### 4.4 Feature Effect Visualization
- ICE Plot (Cá nhân)
- ALE Plot (Toàn bộ dữ liệu) — future work

### 4.5 LLM Explanation Tabs
- Tab 1 — Patient View
    - Ngôn ngữ đơn giản
    - Khuyến nghị hành động
- Tab 2 — Doctor View
    - Giải thích kỹ thuật:
        - feature importance
        - reasoning logic