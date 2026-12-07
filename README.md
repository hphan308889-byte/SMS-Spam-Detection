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

Dữ liệu được chia thành ba tập:

- 70% Training set.
- 15% Validation set.
- 15% Test set.

Tập Test được giữ riêng để đánh giá mô hình cuối cùng, không sử dụng trong quá trình lựa chọn mô hình.

**Lưu ý:** Người dùng cần tải bộ dữ liệu và đặt file `SMSSpamCollection` vào thư mục `data/raw/`. Dataset không được đưa lên GitHub.

## 4. Phương pháp thực hiện

Quy trình thực hiện dự án gồm các bước:

1. Thu thập và khám phá dữ liệu (EDA).
2. Tiền xử lý nội dung tin nhắn.
3. Chuyển đổi văn bản thành vector số bằng TF-IDF.
4. Huấn luyện ba mô hình Machine Learning.
5. So sánh mô hình dựa trên tập Validation.
6. Đánh giá mô hình được lựa chọn trên tập Test.
7. Xây dựng ứng dụng demo bằng Streamlit.

### Các thuật toán được sử dụng

**Multinomial Naive Bayes**

Thuật toán phân loại dựa trên xác suất, thường được sử dụng trong các bài toán phân loại văn bản.

**Logistic Regression**

Thuật toán phân loại nhị phân, học mối quan hệ giữa các đặc trưng và xác suất một tin nhắn thuộc nhóm Spam hoặc Ham.

**Linear Support Vector Machine (Linear SVM)**

Thuật toán tìm ranh giới phân chia giữa hai nhóm dữ liệu, phù hợp với dữ liệu văn bản có nhiều đặc trưng.

## 5. Kết quả thực nghiệm

### 5.1. So sánh mô hình trên Validation

Kết quả thực nghiệm của nhóm:

| Mô hình | Accuracy | Precision (Spam) | Recall (Spam) | F1-score (Spam) |
|---|---:|---:|---:|---:|
| Naive Bayes | 97.85% | 100.00% | 83.93% | 91.26% |
| Logistic Regression | 98.92% | 95.58% | 96.43% | 96.00% |
| Linear SVM | 98.92% | 96.40% | 95.54% | 95.96% |

Logistic Regression được lựa chọn vì có F1-score cao nhất trên tập Validation.

### 5.2. Đánh giá mô hình trên Test

Mô hình được lựa chọn là **Logistic Regression**.

Kết quả đánh giá cuối cùng:

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 98.33% |
| Precision (Spam) | 95.37% |
| Recall (Spam) | 91.96% |
| F1-score (Spam) | 93.64% |

### Nhận xét

- Mô hình đạt Accuracy 98.33% trên tập Test.
- Precision của lớp Spam đạt 95.37%, cho thấy phần lớn tin nhắn được dự đoán là Spam thực sự thuộc nhóm Spam.
- Recall đạt 91.96%, nghĩa là mô hình phát hiện được phần lớn tin nhắn Spam.
- F1-score đạt 93.64%, thể hiện sự cân bằng tương đối tốt giữa Precision và Recall.

Kết quả cho thấy Logistic Regression hoạt động hiệu quả trên bộ dữ liệu được sử dụng. Tuy nhiên, mô hình vẫn có thể phân loại sai một số tin nhắn mới hoặc có cách diễn đạt khác biệt so với dữ liệu huấn luyện.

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

Ứng dụng cho phép người dùng nhập nội dung tin nhắn và nhận dự đoán Spam hoặc Ham.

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
│   └── test_preprocessing.py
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
