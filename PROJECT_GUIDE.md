# PROJECT GUIDE

## 1. Giới thiệu dự án

Dự án này xây dựng một hệ thống **dự đoán nguy cơ bệnh tim mạch** kết hợp với **Explainable AI (XAI)** để không chỉ dự đoán kết quả mà còn giải thích vì sao mô hình đưa ra dự đoán đó.

Mục tiêu chính:

- Dự đoán khả năng mắc bệnh tim mạch từ dữ liệu lâm sàng.
- Giải thích kết quả theo nhiều góc nhìn:
  - SHAP
  - LIME
  - ICE
  - LLM (Gemini / Vertex AI)
- Hỗ trợ hai nhóm người dùng:
  - **Bệnh nhân**: ngôn ngữ đơn giản, dễ hiểu, an toàn.
  - **Bác sĩ**: phân tích kỹ thuật đầy đủ hơn để kiểm tra và đánh giá mô hình.

---

## 2. Ý tưởng thực hiện chính

Dự án được tổ chức theo tư duy pipeline ML chuẩn:

1. **Tải và chuẩn hóa dữ liệu**
2. **Tiền xử lý dữ liệu**
3. **Feature engineering**
4. **Mã hóa và đưa dữ liệu về đúng schema của model**
5. **Huấn luyện nhiều mô hình**
6. **Đánh giá mô hình**
7. **Giải thích kết quả dự đoán bằng XAI**
8. **Sinh lời giải thích tự nhiên bằng LLM**

Điểm quan trọng của dự án là tách rõ:

- **Raw input**: dữ liệu người dùng nhập vào.
- **Model input**: dữ liệu sau xử lý để model dự đoán.
- **Explainability layer**: lớp giải thích kết quả bằng SHAP, LIME, ICE, LLM.

---

## 3. Luồng xử lý tổng thể

### 3.1 Khi train model

Pipeline huấn luyện trong `main.py` đi theo các bước:

1. Load dữ liệu từ file CSV.
2. Chuẩn hóa tên cột.
3. Tiền xử lý:
   - validate huyết áp
   - loại outlier
4. Tạo đặc trưng mới:
   - BMI từ height và weight
5. Chuyển dữ liệu về đúng schema model.
6. Chia train/test.
7. Huấn luyện 3 mô hình:
   - Logistic Regression
   - Decision Tree
   - XGBoost
8. Đánh giá kết quả.
9. Lưu model và dữ liệu train để dùng cho explainability.

### 3.2 Khi dự đoán 1 mẫu

Pipeline dự đoán trong `main.py` đi theo các bước:

1. Nhận input từ user.
2. Chuẩn hóa input.
3. Tính toán các đặc trưng cần thiết.
4. Chuyển sang model input.
5. Dự đoán label và xác suất.
6. Tạo giải thích bằng:
   - SHAP
   - LIME
   - ICE
   - LLM

---

## 4. Ý tưởng thực hiện từng phần trong `main.py`

File `main.py` là **entry point** của dự án. Nó chứa 2 hàm chính:

- `train_model()`
- `predict_and_explain_entry()`

### 4.1 `train_model()`

Hàm này chịu trách nhiệm huấn luyện toàn bộ pipeline.

#### Các bước chính:

**Bước 1. Load data**
- Gọi `load_data()` để đọc file dữ liệu gốc.
- Gọi `standardize_column_names()` để đồng nhất tên cột.

**Bước 2. Preprocess**
- Gọi `preprocess_pipeline()` để:
  - kiểm tra tính hợp lệ của huyết áp
  - loại outlier

**Bước 3. Feature engineering**
- Gọi `feature_engineering_pipeline()`.
- Hiện tại dự án tập trung vào BMI.
- `height` và `weight` được dùng để tính BMI, không dùng trực tiếp làm feature model.

**Bước 4. Prepare model input**
- Gọi `prepare_model_input()`.
- Mục tiêu:
  - one-hot encode
  - sắp xếp cột đúng với schema model
  - loại cột không cần thiết

**Bước 5. Split data**
- Gọi `get_split_data()` để chia train/test.

**Bước 6. Train models**
- Tạo `ModelTrainer()`.
- Train từng model trong danh sách:
  - logistic regression
  - decision tree
  - xgboost

**Bước 7. Evaluate models**
- Gọi `Evaluator()` để tính các chỉ số.
- Kiểm tra dự đoán label và xác suất có khớp nhau hay không.

**Bước 8. Save artifacts**
- Lưu model đã train.
- Lưu `train_data.pkl` để phục vụ SHAP/LIME/ICE.

---

### 4.2 `predict_and_explain_entry()`

Hàm này dùng để dự đoán cho một người dùng cụ thể và tạo giải thích.

#### Các bước chính:

**Bước 1. Load model đã train**
- Load model từ thư mục checkpoints.

**Bước 2. Nhận input người dùng**
- Nếu không truyền dữ liệu, hàm dùng sample input mặc định.

**Bước 3. Normalize input**
- Gọi `normalize_user_input()` để:
  - chuẩn hóa kiểu dữ liệu
  - kiểm tra dữ liệu hợp lệ
  - tính BMI từ `height` và `weight`

**Bước 4. Prepare model input**
- Gọi `prepare_model_input()` để tạo input đúng schema cho model.

**Bước 5. Predict**
- Gọi `predict()` và `predict_proba()`.

**Bước 6. Explain**
- Tạo explanation bằng:
  - `SHAPExplainer`
  - `LIMEExplainer`
  - `ICEExplainer`
  - `LLMExplainer`

**Bước 7. Audience-aware LLM**
- Hệ thống hỗ trợ 2 kiểu người dùng:
  - `patient`
  - `doctor`
- Patient view: ngôn ngữ thân thiện, lọc nội dung gây nhiễu.
- Doctor view: giữ đầy đủ góc nhìn kỹ thuật.

---

## 5. Cấu trúc thư mục và chức năng từng phần

```text
XAI/
├── main.py
├── README.md
├── PROJECT_GUIDE.md
├── requirements.txt
├── service_account_key.json
└── backend/
    ├── config/
    ├── data/
    ├── explainers/
    ├── models/
    ├── outputs/
    └── utils/
```

### 5.1 `main.py`

File điều phối chính của toàn bộ hệ thống.

Chức năng:

- Train model.
- Predict trên 1 mẫu.
- Kết hợp explainers.
- Sinh output cho LLM.

---

### 5.2 `backend/config/`

Chứa toàn bộ hằng số và cấu hình của dự án.

#### `constants.py`

Định nghĩa:

- tên cột dữ liệu
- danh sách feature của model
- map ý nghĩa feature
- threshold và hyperparameter
- cấu hình SHAP/LIME/ICE/LLM
- rule lọc cho explainability

#### `settings.py`

Chứa các cấu hình môi trường, API key, project id hoặc thông tin runtime khác.

---

### 5.3 `backend/data/`

Chứa toàn bộ logic xử lý dữ liệu.

#### `loader.py`

Chức năng:

- load dữ liệu từ CSV
- chuẩn hóa tên cột
- chia train/test

#### `preprocessor.py`

Chức năng:

- loại outlier bằng IQR
- validate quan hệ huyết áp
- scale dữ liệu nếu cần
- pipeline tiền xử lý tổng

#### `feature_engineering.py`

Chức năng:

- tạo BMI từ `height` và `weight`
- tạo blood pressure ratio
- tạo nhóm tuổi

#### `encoder.py`

Chức năng:

- one-hot encode dữ liệu
- đưa dữ liệu về đúng thứ tự cột model cần
- chuẩn hóa schema đầu vào

#### `download_data.py`

Chức năng:

- tải dataset từ Kaggle
- lưu vào `backend/data/raw_data/`
- đặt tên chuẩn là `cardiovascular_diseases.csv`

---

### 5.4 `backend/models/`

Chứa logic huấn luyện, dự đoán và đánh giá model.

#### `trainer.py`

Chức năng:

- tạo model
- train model
- lưu và load model

Hiện hỗ trợ:

- Logistic Regression
- Decision Tree
- XGBoost

#### `predictor.py`

Chức năng:

- cung cấp interface dự đoán thống nhất
- phục vụ inference

#### `evaluator.py`

Chức năng:

- tính accuracy
- precision
- recall
- F1-score
- ROC-AUC
- confusion matrix

---

### 5.5 `backend/explainers/`

Chứa các kỹ thuật giải thích mô hình.

#### `shap_explainer.py`

Chức năng:

- tính SHAP value
- tạo summary plot
- force plot
- waterfall plot

#### `lime_explainer.py`

Chức năng:

- sinh giải thích cục bộ bằng LIME
- mô phỏng hành vi của model quanh một điểm dữ liệu

#### `ice_explainer.py`

Chức năng:

- phân tích ảnh hưởng của từng feature lên dự đoán
- tạo ICE curve cho từng mẫu

#### `llm_explainer.py`

Chức năng:

- chuyển kết quả SHAP/LIME/ICE thành ngôn ngữ tự nhiên
- hỗ trợ bệnh nhân và bác sĩ
- gọi Gemini/Vertex AI để sinh câu trả lời dễ hiểu hơn

---

### 5.6 `backend/utils/`

Chứa helper functions dùng chung.

#### `validators.py`

Chức năng:

- kiểm tra dữ liệu đầu vào
- chuẩn hóa format
- map gender / ordinal values
- tính BMI từ thông tin người dùng

#### `formatters.py`

Chức năng:

- format SHAP output
- format ICE payload cho LLM

#### `logger.py`

Chức năng:

- cấu hình logger tập trung
- thống nhất format log toàn dự án

---

### 5.7 `backend/outputs/`

Chứa kết quả đầu ra của hệ thống, ví dụ:

- SHAP plots
- LIME HTML report
- ICE plots
- các file giải thích đã xuất ra

---

## 6. Schema dữ liệu và ý nghĩa các feature

### 6.1 Raw input

Người dùng có thể nhập các thông tin như:

- age
- gender
- height
- weight
- systolic
- diastolic
- cholesterol
- glucose
- smoke
- alcohol
- physical_activity

### 6.2 Model input

Sau tiền xử lý và encoding, model chỉ dùng các cột đã được chuẩn hóa theo `MODEL_FEATURE_NAMES`.

Điểm cần lưu ý:

- `height` và `weight` **không còn là feature trực tiếp của model**.
- Hai giá trị này được dùng để tính `bmi`.
- `bmi` là feature đầu vào thay cho height/weight trong model.

---

## 7. Explainability trong project

### 7.1 SHAP

Dùng để trả lời:

- Feature nào ảnh hưởng mạnh nhất?
- Feature này đang đẩy risk lên hay kéo risk xuống?

### 7.2 LIME

Dùng để giải thích cục bộ quanh một mẫu cụ thể.

### 7.3 ICE

Dùng để xem:

- nếu thay đổi một feature thì prediction thay đổi thế nào
- giúp hiểu sensitivity của model

### 7.4 LLM

Dùng để chuyển các kết quả kỹ thuật thành ngôn ngữ tự nhiên.

Hệ thống hiện hỗ trợ hai kiểu đầu ra:

- **Patient**: dễ hiểu, ngắn gọn, không quá kỹ thuật.
- **Doctor**: chi tiết hơn, giữ đầy đủ tính kỹ thuật.

---

## 8. Cách người khác có thể đóng góp vào project

Nếu muốn đóng góp, nên đi theo các hướng sau:

### 8.1 Thêm model mới

- Tạo factory trong `backend/models/trainer.py`
- Thêm vào `ModelTrainer.model_factories`
- Kiểm tra schema đầu vào có tương thích không

### 8.2 Thêm feature mới

- Cập nhật `backend/config/constants.py`
- Cập nhật `feature_engineering.py`
- Cập nhật `encoder.py`
- Cập nhật `prepare_model_input()` để đồng bộ cột

### 8.3 Thêm kỹ thuật explainability mới

- Tạo file mới trong `backend/explainers/`
- Export trong `backend/explainers/__init__.py`
- Kết nối vào `main.py`

### 8.4 Cải thiện chất lượng LLM prompt

- Chỉnh trong `llm_explainer.py`
- Tách rõ patient/doctor behavior
- Kiểm tra output với nhiều input khác nhau

### 8.5 Thay đổi cấu trúc dữ liệu

Nếu thay đổi schema đầu vào, cần cập nhật đồng bộ:

- `constants.py`
- `validators.py`
- `feature_engineering.py`
- `encoder.py`
- `trainer.py`
- `main.py`

---

## 9. Những điểm cần chú ý khi đọc code

- `main.py` là nơi điều phối, không nên nhét quá nhiều logic trực tiếp vào đây.
- `backend/data/` xử lý dữ liệu, không xử lý model.
- `backend/models/` chỉ tập trung vào train/predict/evaluate.
- `backend/explainers/` chỉ tập trung vào explainability.
- `backend/utils/` nên giữ các hàm helper nhỏ, dùng lại nhiều nơi.
- `backend/config/constants.py` là nơi cần kiểm tra đầu tiên khi có lỗi schema hoặc mismatch cột.

---

## 10. Gợi ý đọc code theo thứ tự

Nếu muốn hiểu dự án nhanh, nên đọc theo thứ tự:

1. `README.md`
2. `backend/config/constants.py`
3. `backend/utils/validators.py`
4. `backend/data/loader.py`
5. `backend/data/feature_engineering.py`
6. `backend/data/encoder.py`
7. `backend/models/trainer.py`
8. `backend/explainers/`
9. `main.py`

---

## 11. Kết luận

Dự án được thiết kế theo hướng mô-đun hóa rõ ràng, dễ mở rộng và dễ giải thích. Điểm mạnh lớn nhất là không chỉ dự đoán bệnh tim mạch mà còn hỗ trợ diễn giải kết quả bằng nhiều lớp:

- feature engineering
- model prediction
- local explainability
- natural language explanation

Điều này giúp người mới dễ đọc code hơn, và người muốn đóng góp cũng dễ xác định nên sửa ở module nào.
