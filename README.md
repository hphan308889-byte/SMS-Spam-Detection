# SMS Spam Detection – Phân loại tin nhắn rác bằng Machine Learning

## 1. Giới thiệu dự án

**SMS Spam Detection** là dự án ứng dụng Machine Learning và xử lý ngôn ngữ tự nhiên (NLP) nhằm phân loại tin nhắn SMS thành hai nhóm:

- **Ham (0):** Tin nhắn bình thường, không phải tin nhắn rác.
- **Spam (1):** Tin nhắn rác, quảng cáo hoặc có nội dung đáng ngờ.

Dự án sử dụng phương pháp TF-IDF để chuyển đổi văn bản thành dữ liệu số, sau đó huấn luyện và so sánh ba thuật toán Machine Learning truyền thống. Mô hình tốt nhất được chọn tự động bằng cross-validation và đóng gói thành ứng dụng web demo bằng Streamlit.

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

Dự án kết hợp **hai nguồn dữ liệu**:

1. **SMS Spam Collection Dataset** (UCI Machine Learning Repository) — Nguồn dữ liệu: https://archive.ics.uci.edu/dataset/228/sms+spam+collection, khoảng 5.572 tin nhắn.
2. **ExAIS-English SMS Spam Dataset** (Abayomi et al.) — Nguồn dữ liệu: https://github.com/AbayomiAlli/SMS-Spam-Dataset/tree/main, khoảng 5.240 tin nhắn.

Bộ dữ liệu gồm khoảng 5.574 tin nhắn SMS, được chia thành hai nhãn:

- `ham`: Tin nhắn bình thường.
- `spam`: Tin nhắn rác.

Sau làm sạch, tổng cộng khoảng **9.016 tin nhắn** (≈6.915 ham, ≈2.101 spam). Dữ liệu được chia thành:

- 85% Development set: dùng để chọn mô hình bằng 5-fold Stratified Cross-Validation.
- 15% Test set: được giữ riêng, chỉ dùng một lần để đánh giá mô hình cuối cùng.

## 4. Phương pháp thực hiện

Quy trình thực hiện dự án:

1. Thu thập và khám phá dữ liệu (EDA).
2. Tiền xử lý nội dung tin nhắn và làm sạch tập dữ liệu.
3. Chuyển đổi văn bản thành vector số bằng TF-IDF.
4. Huấn luyện ba mô hình Machine Learning.
5. So sánh mô hình bằng 5-fold Stratified Cross-Validation trên Development set.
6. Huấn luyện lại mô hình được chọn trên toàn bộ Development set và đánh giá một lần trên tập Test.
7. Phân tích khả năng tổng quát hóa (train vs test) và xây dựng ứng dụng demo bằng Streamlit.

### Các thuật toán được sử dụng

**Multinomial Naive Bayes** — phân loại xác suất, kinh điển cho bài toán phân loại văn bản.

**Logistic Regression** — phân loại nhị phân với `class_weight="balanced"`, hỗ trợ dự đoán xác suất.

**Linear Support Vector Machine (Linear SVM)** — tìm ranh giới phân chia giữa hai nhóm, phù hợp với dữ liệu văn bản nhiều chiều; sử dụng `class_weight="balanced"`.

Mô hình có **F1-score (Spam) trung bình cao nhất qua CV** được chọn tự động, huấn luyện lại trên toàn bộ Development set và lưu ra `models/spam_classifier.joblib`.

## 5. Kết quả thực nghiệm

Đánh giá mô hình trên Test set
Mô hình được chọn (Logistic Regression) huấn luyện lại trên 85% dữ liệu và đánh giá một lần duy nhất trên 15% Test set (1.353 tin nhắn, 315 spam). Kết quả lưu tại `data/processed/final_test_metrics.csv`:

| Chỉ số           | Kết quả |
| ---------------- | ------- |
| Accuracy         | 0.9194  |
| Precision (Spam) | 0.7814  |
| Recall (Spam)    | 0.9079  |
| F1-score (Spam)  | 0.8399  |

Classification report trên Test set:

| Nhãn | Precision | Recall | F1-score | Support |
| ---- | --------- | ------ | -------- | ------- |
| Ham  | 0.97      | 0.92   | 0.95     | 1.038   |
| Spam | 0.78      | 0.91   | 0.84     | 315     |

**Nhận xét:** Kết quả trên Test set nhất quán với CV (F1 0.840 so với 0.842), cho thấy mô hình tổng quát hóa tốt, không có dấu hiệu overfitting. Mô hình bắt được ~91% tin spam (recall cao, phù hợp mục tiêu lọc spam), đánh đổi bằng precision ~78% — tức một số tin nhắn bình thường vẫn có thể bị báo nhầm là spam.

Ma trận nhầm lẫn của Test set được lưu tại `reports/figures/final_test_confusion_matrix.png`.

Để tái lập kết quả, chạy `python -m src.train` (in ra bảng so sánh CV và kết quả Test như trên).

## 6. Cấu trúc dự án

```text
SMS-Spam-Detection/
├── app/
│   └── app.py                  # Ứng dụng Streamlit demo
├── data/
│   ├── raw/                    # Dữ liệu gốc 
│   └── processed/              # Kết quả CV, metrics 
├── models/                     # Mô hình đã huấn luyện 
├── notebooks/                  # Dự định cho notebook EDA/training
├── reports/
│   └── figures/                # Biểu đồ EDA, ma trận nhầm lẫn (không commit)
├── src/
│   ├── __init__.py
│   ├── config.py               # Hằng số cấu hình (đường dẫn, seed, TF-IDF...)
│   ├── data_loader.py          # Nạp UCI + Abayomi, làm sạch dữ liệu
│   ├── preprocessing.py        # Chuẩn hóa văn bản, chuẩn bị đặc trưng
│   ├── eda.py                  # Thống kê và biểu đồ EDA
│   ├── train.py                # CV, chọn mô hình, huấn luyện cuối
│   └── evaluate.py             # Tính chỉ số, vẽ ma trận nhầm lẫn
├── tests/
│   ├── test_preprocessing.py
│   └── test_pipeline.py
├── test_generalization.py      # Phân tích overfitting train/test
├── conftest.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 7. Hạn chế của dự án

- Bộ dữ liệu còn giới hạn về số lượng và phạm vi nội dung tin nhắn (chủ yếu tiếng Anh).
- TF-IDF chủ yếu dựa trên tần suất từ và không thực sự hiểu ngữ cảnh.
- Mô hình có thể phân loại sai những tin nhắn có cách diễn đạt mới hoặc chưa xuất hiện trong tập huấn luyện.
- Precision (Spam) ~78% nghĩa là vẫn còn một lượng tin nhắn bình thường bị báo nhầm là spam.
- Kết quả thực nghiệm trên một bộ dữ liệu không đảm bảo hiệu quả tương tự trên mọi loại tin nhắn SMS.

## 8. Hướng phát triển trong tương lai

- Thu thập và bổ sung thêm dữ liệu Spam và Ham đa dạng hơn (nhiều ngôn ngữ, nhiều nguồn).
- Cải thiện quy trình tiền xử lý văn bản.
- Thử nghiệm thêm các thuật toán Machine Learning khác và tinh chỉnh siêu tham số.
- Nghiên cứu các mô hình NLP có khả năng nắm bắt ngữ cảnh tốt hơn.
- Cải thiện giao diện và trải nghiệm người dùng của ứng dụng Streamlit.
- Đánh giá mô hình trên dữ liệu thực tế từ nhiều nguồn khác nhau.

## 9. Tác giả và mã nguồn

GitHub Repository:

https://github.com/hphan308889-byte/SMS-Spam-Detection

Dự án được thực hiện với mục đích học tập và nghiên cứu Machine Learning.
