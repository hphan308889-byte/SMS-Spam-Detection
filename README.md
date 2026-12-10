# SMS Spam Detection – Phân loại tin nhắn rác bằng Machine Learning

## 1. Giới thiệu dự án

**SMS Spam Detection** là dự án ứng dụng Machine Learning và xử lý ngôn ngữ tự nhiên (NLP) nhằm phân loại tin nhắn SMS thành hai nhóm:

- **Ham (0):** Tin nhắn bình thường, không phải tin nhắn rác.
- **Spam (1):** Tin nhắn rác, quảng cáo hoặc có nội dung đáng ngờ.

Dự án sử dụng phương pháp TF-IDF để chuyển đổi văn bản thành dữ liệu số, sau đó huấn luyện và so sánh ba thuật toán Machine Learning truyền thống.

### Mục tiêu dự án

- Tìm hiểu và phân tích bộ dữ liệu SMS Spam Collection.
- Tiền xử lý văn bản và trích xuất đặc trưng bằng TF-IDF.
- Xây dựng và so sánh ba mô hình phân loại.
- Đánh giá hiệu quả mô hình bằng các chỉ số phù hợp.
- Xây dựng ứng dụng web đơn giản bằng Streamlit để thử nghiệm phân loại tin nhắn.

## 2. Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| Pandas, NumPy | Xử lý dữ liệu |
| Scikit-learn | Xây dựng và huấn luyện mô hình |
| TF-IDF | Trích xuất đặc trưng văn bản |
| Matplotlib, Seaborn | Trực quan hóa dữ liệu |
| Streamlit | Xây dựng ứng dụng demo |
| Git, GitHub | Quản lý mã nguồn và làm việc nhóm |

## 3. Bộ dữ liệu

Dự án sử dụng bộ dữ liệu **SMS Spam Collection Dataset** từ UCI Machine Learning Repository.

Nguồn dữ liệu: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Bộ dữ liệu gồm khoảng 5.574 tin nhắn SMS, được chia thành hai nhãn:

- `ham`: Tin nhắn bình thường.
- `spam`: Tin nhắn rác.

Các tin nhắn trùng lặp được loại bỏ khi nạp dữ liệu (tin trùng nội dung nhưng khác nhãn bị loại hoàn toàn) để tránh cùng một tin xuất hiện ở cả tập huấn luyện và tập kiểm tra.

Dữ liệu được chia thành hai phần:

- 85% Development set: dùng để chọn mô hình bằng 5-fold Stratified Cross-Validation.
- 15% Test set: được giữ riêng, chỉ dùng một lần để đánh giá mô hình cuối cùng.

**Lưu ý:** Người dùng cần tải bộ dữ liệu và đặt file `SMSSpamCollection` vào thư mục `data/raw/`. Dataset không được đưa lên GitHub.

## 4. Phương pháp thực hiện

Quy trình thực hiện dự án gồm các bước:

1. Thu thập và khám phá dữ liệu (EDA).
2. Tiền xử lý nội dung tin nhắn.
3. Chuyển đổi văn bản thành vector số bằng TF-IDF.
4. Huấn luyện ba mô hình Machine Learning.
5. So sánh mô hình bằng 5-fold Stratified Cross-Validation trên Development set.
6. Huấn luyện lại mô hình được chọn trên toàn bộ Development set và đánh giá một lần trên tập Test.
7. Xây dựng ứng dụng demo bằng Streamlit.

### Các thuật toán được sử dụng

**Multinomial Naive Bayes**

Thuật toán phân loại dựa trên xác suất, thường được sử dụng trong các bài toán phân loại văn bản.

**Logistic Regression**

Thuật toán phân loại nhị phân, học mối quan hệ giữa các đặc trưng và xác suất một tin nhắn thuộc nhóm Spam hoặc Ham.

**Linear Support Vector Machine (Linear SVM)**

Thuật toán tìm ranh giới phân chia giữa hai nhóm dữ liệu, phù hợp với dữ liệu văn bản có nhiều đặc trưng.

## 5. Kết quả thực nghiệm

> **Lưu ý:** Quy trình đã được cập nhật (loại bỏ tin trùng lặp, chọn mô hình bằng cross-validation, giữ lại dấu câu/ký hiệu như `£`, `$`, `!` khi tách từ). Các con số cũ không còn áp dụng. Hãy chạy `python -m src.train` và điền kết quả mới vào các bảng dưới đây.

### 5.1. So sánh mô hình bằng 5-fold Cross-Validation

Kết quả được lưu tại `data/processed/cv_model_comparison.csv` (trung bình và độ lệch chuẩn qua các fold).

| Mô hình             | Accuracy | Precision (Spam) | Recall (Spam) | F1-score (Spam) |
| ------------------- | -------- | ---------------- | ------------- | --------------- |
| Naive Bayes         | _chưa chạy lại_ | | | |
| Logistic Regression | _chưa chạy lại_ | | | |
| Linear SVM          | _chưa chạy lại_ | | | |

Mô hình có F1-score (Spam) trung bình cao nhất được chọn tự động.

### 5.2. Đánh giá mô hình trên Test

Kết quả được lưu tại `data/processed/final_test_metrics.csv`.

| Chỉ số           | Kết quả |
| ---------------- | ------- |
| Accuracy         | _chưa chạy lại_ |
| Precision (Spam) | _chưa chạy lại_ |
| Recall (Spam)    | _chưa chạy lại_ |
| F1-score (Spam)  | _chưa chạy lại_ |

### Nhận xét

Sau khi có số liệu mới, hãy nhận xét dựa trên kết quả thực tế. Nếu các mô hình chênh nhau nhỏ hơn độ lệch chuẩn giữa các fold thì sự khác biệt đó không có ý nghĩa thống kê.

## 6. Cài đặt và chạy dự án

### Yêu cầu

- Python 3.10 trở lên.
- Git.
- Các thư viện được liệt kê trong `requirements.txt`.

### Bước 1: Clone repository

```bash
git clone https://github.com/hphan308889-byte/SMS-Spam-Detection.git
cd SMS-Spam-Detection
```

### Bước 2: Tạo môi trường ảo

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo trên Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Trên macOS/Linux:

```bash
source .venv/bin/activate
```

### Bước 3: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

### Bước 4: Chuẩn bị dữ liệu

Tải SMS Spam Collection Dataset từ UCI và đặt file gốc có tên `SMSSpamCollection` vào:

```text
data/raw/SMSSpamCollection
```

### Bước 5: Khám phá dữ liệu

```bash
python -m src.eda
```

### Bước 6: Huấn luyện mô hình

```bash
python -m src.train
```

Sau khi chạy thành công, mô hình tốt nhất và các kết quả đánh giá sẽ được lưu trong các thư mục tương ứng.

### Bước 7: Chạy ứng dụng demo

```bash
streamlit run app/app.py
```

Ứng dụng cho phép người dùng nhập nội dung tin nhắn và nhận dự đoán Spam hoặc Ham (kèm xác suất Spam nếu mô hình được chọn hỗ trợ, ví dụ Logistic Regression).

Chạy kiểm thử: `pytest`.

## 7. Cấu trúc dự án

```text
SMS-Spam-Detection/
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train.py
│   └── evaluate.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_pipeline.py
├── conftest.py
├── .gitignore
├── requirements.txt
├── TEAM_TASKS.md
└── README.md
```

## 8. Hạn chế của dự án

- Bộ dữ liệu còn giới hạn về số lượng và phạm vi nội dung tin nhắn.
- TF-IDF chủ yếu dựa trên tần suất từ và không thực sự hiểu ngữ cảnh.
- Mô hình có thể phân loại sai những tin nhắn có cách diễn đạt mới hoặc chưa xuất hiện trong tập huấn luyện.
- Kết quả thực nghiệm trên một bộ dữ liệu không đảm bảo hiệu quả tương tự trên mọi loại tin nhắn SMS.

## 9. Hướng phát triển trong tương lai

- Thu thập và bổ sung thêm dữ liệu Spam và Ham đa dạng hơn.
- Cải thiện quy trình tiền xử lý văn bản.
- Thử nghiệm thêm các thuật toán Machine Learning khác.
- Nghiên cứu các mô hình NLP có khả năng nắm bắt ngữ cảnh tốt hơn.
- Cải thiện giao diện và trải nghiệm người dùng của ứng dụng Streamlit.
- Đánh giá mô hình trên dữ liệu thực tế từ nhiều nguồn khác nhau.

## 10. Thành viên và phân công

Dự án được thực hiện theo nhóm 3–4 thành viên.

| Thành viên | Công việc |
|---|---|
| Thành viên 1 | Thu thập dữ liệu và EDA |
| Thành viên 2 | Tiền xử lý văn bản và TF-IDF |
| Thành viên 3 | Huấn luyện và đánh giá mô hình |
| Thành viên 4 | Xây dựng ứng dụng Streamlit và tích hợp dự án |

## 11. Tác giả và mã nguồn

GitHub Repository:

https://github.com/hphan308889-byte/SMS-Spam-Detection

Dự án được thực hiện với mục đích học tập và nghiên cứu Machine Learning.
