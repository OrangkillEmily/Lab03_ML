# BÁO CÁO TỔNG KẾT LAB03
# CUSTOMER SEGMENTATION

## 1. Giới thiệu

### 1.1. Mục tiêu

Lab03 thực hiện bài toán Customer Segmentation (Phân khúc khách hàng) bằng thuật toán K-means thuộc nhóm học máy không giám sát (Unsupervised Learning).

Mục tiêu của bài thực hành:

- Khám phá và phân tích dữ liệu khách hàng.
- Làm sạch dữ liệu và lựa chọn các đặc trưng phù hợp.
- Tự cài đặt thuật toán K-means bằng NumPy.
- Khảo sát nhiều giá trị K để lựa chọn số cụm.
- Đánh giá chất lượng phân cụm bằng các chỉ số phù hợp.
- Phân tích đặc điểm của từng nhóm khách hàng.
- Xây dựng chức năng dự đoán cụm cho khách hàng mới.
- Quản lý tiến trình thực nghiệm và tự động tạo báo cáo.

### 1.2. Phạm vi thực hiện

Dự án tập trung vào dữ liệu khách hàng với ba đặc trưng chính:

- Age: Độ tuổi khách hàng.
- Annual Income: Thu nhập hằng năm.
- Spending Score: Điểm chi tiêu.

Customer ID chỉ dùng để định danh. Gender được sử dụng để mô tả đặc điểm các cụm, không đưa vào mô hình cơ sở.

## 2. Dữ liệu và tiền xử lý

### 2.1. Mô tả dữ liệu

Dữ liệu đầu vào được lưu tại:

```text
data/raw/customer_segmentation.csv
```

Tập dữ liệu có 15.079 bản ghi và 5 cột:

| Đặc trưng | Vai trò |
|---|---|
| Customer ID | Định danh khách hàng |
| Age | Đặc trưng phân cụm |
| Gender | Dùng mô tả đặc điểm cụm |
| Annual Income | Đặc trưng phân cụm |
| Spending Score | Đặc trưng phân cụm |

### 2.2. Tiền xử lý

Quá trình tiền xử lý được thực hiện trong `src/preprocess.py`, bao gồm:

1. Tạo bản sao dữ liệu đầu vào.
2. Loại bỏ các dòng trùng lặp hoàn toàn.
3. Chuyển các đặc trưng số về kiểu dữ liệu phù hợp.
4. Xử lý các dòng thiếu dữ liệu cần thiết.
5. Loại bỏ các dòng có giá trị không hữu hạn.
6. Lựa chọn các đặc trưng dùng cho mô hình.
7. Chuẩn hóa dữ liệu bằng phương pháp Z-score.

Công thức chuẩn hóa:

\[
z = \frac{x-\mu}{\sigma}
\]

Trong đó:

- \(x\): Giá trị ban đầu.
- \(\mu\): Giá trị trung bình.
- \(\sigma\): Độ lệch chuẩn.
- \(z\): Giá trị sau chuẩn hóa.

Thông tin chuẩn hóa được lưu để sử dụng lại khi dự đoán khách hàng mới.

## 3. Phương pháp thực hiện

### 3.1. Thuật toán K-means

K-means là thuật toán học không giám sát dùng để chia dữ liệu thành K cụm.

Mỗi cụm được đại diện bởi một tâm cụm (Centroid). Thuật toán thực hiện các bước:

1. Khởi tạo K tâm cụm.
2. Tính khoảng cách từ các điểm dữ liệu đến các tâm cụm.
3. Gán mỗi điểm vào cụm có tâm gần nhất.
4. Cập nhật tâm cụm bằng trung bình các điểm thuộc cụm.
5. Lặp lại quá trình cho đến khi hội tụ hoặc đạt số vòng lặp tối đa.

Trong Lab03, thuật toán được tự cài đặt bằng NumPy trong:

```text
src/models/kmeans.py
```

### 3.2. Lựa chọn số cụm K

Dự án khảo sát các giá trị:

```text
K = 2, 3, 4, 5, 6, 7, 8
```

Các chỉ số được sử dụng:

| Chỉ số | Ý nghĩa | Hướng đánh giá |
|---|---|---|
| Inertia | Tổng bình phương khoảng cách trong cụm | Thấp hơn thường tốt hơn |
| Silhouette Score | Độ gắn kết và tách biệt giữa các cụm | Cao hơn thường tốt hơn |
| Calinski-Harabasz | Đánh giá độ phân tách giữa các cụm | Cao hơn thường tốt hơn |
| Davies-Bouldin | Đánh giá mức độ tương đồng giữa các cụm | Thấp hơn thường tốt hơn |

Việc lựa chọn K cần kết hợp các chỉ số định lượng và khả năng diễn giải đặc điểm khách hàng.

## 4. Quy trình thực hiện

Quy trình chính của dự án:

```text
Dữ liệu khách hàng
       |
       v
Khám phá dữ liệu (EDA)
       |
       v
Tiền xử lý dữ liệu
       |
       v
Lựa chọn đặc trưng
       |
       v
Chuẩn hóa Z-score
       |
       v
Huấn luyện K-means
       |
       v
Đánh giá và lựa chọn K
       |
       v
Phân tích hồ sơ cụm
       |
       v
Tracking và quản lý hình ảnh
       |
       v
Tạo báo cáo
       |
       v
Dự đoán khách hàng mới
```

Pipeline cơ bản được thực thi bằng:

```powershell
python -m src.pipeline
```

Pipeline mở rộng:

```powershell
python -m src.pipeline --extended
```

Chế độ mở rộng bổ sung so sánh không gian đặc trưng, Grid Search và minh họa quá trình hội tụ.

## 5. Kết quả thực nghiệm

### 5.1. Kết quả mô hình chính

Mô hình cơ sở sử dụng K = 6 với ba đặc trưng Age, Annual Income và Spending Score.

| Chỉ số | Kết quả |
|---|---:|
| Số lượng mẫu | 15.079 |
| Số đặc trưng | 3 |
| Số cụm | 6 |
| Inertia | 14903.2915 |
| Silhouette Sample | 0.2851 |
| Calinski-Harabasz | 6135.8256 |
| Davies-Bouldin | 0.9566 |
| Số vòng lặp | 88 |
| Hội tụ | Có |
| Điều kiện dừng | centroid_shift <= tol |

Mô hình hội tụ sau 88 vòng lặp với điều kiện độ dịch chuyển tâm cụm không vượt quá ngưỡng dung sai.

### 5.2. Quy mô các cụm

| Cụm | Số lượng khách hàng |
|---|---:|
| 0 | 2617 |
| 1 | 2485 |
| 2 | 2471 |
| 3 | 2367 |
| 4 | 2644 |
| 5 | 2495 |
| **Tổng** | **15079** |

Số lượng khách hàng giữa các cụm tương đối cân bằng.

### 5.3. Đặc điểm các cụm

| Cụm | Tuổi trung bình | Thu nhập trung bình | Điểm chi tiêu trung bình |
|---|---:|---:|---:|
| 0 | 34.05 | 59563.63 | 40.78 |
| 1 | 35.65 | 141295.63 | 78.30 |
| 2 | 72.86 | 78976.24 | 22.91 |
| 3 | 41.27 | 156024.63 | 22.83 |
| 4 | 74.57 | 159837.30 | 58.99 |
| 5 | 65.96 | 64426.78 | 78.14 |

### 5.4. Diễn giải các cụm

- **Cụm 0:** Khách hàng tương đối trẻ, thu nhập trung bình và điểm chi tiêu ở mức trung bình.
- **Cụm 1:** Khách hàng trẻ, thu nhập cao và điểm chi tiêu cao.
- **Cụm 2:** Khách hàng lớn tuổi, thu nhập trung bình và điểm chi tiêu thấp.
- **Cụm 3:** Khách hàng ở độ tuổi trung niên, thu nhập cao nhưng điểm chi tiêu thấp.
- **Cụm 4:** Khách hàng lớn tuổi, thu nhập cao và điểm chi tiêu ở mức trung bình khá.
- **Cụm 5:** Khách hàng lớn tuổi, thu nhập trung bình thấp nhưng điểm chi tiêu cao.

Tỷ lệ nam và nữ trong các cụm tương đối đồng đều.

## 6. Thực nghiệm mở rộng

Dự án thực hiện so sánh nhiều không gian đặc trưng để khảo sát ảnh hưởng của việc lựa chọn biến đến chất lượng phân cụm.

Kết quả tốt nhất theo Silhouette trong từng không gian:

| Không gian đặc trưng | K | Silhouette |
|---|---:|---:|
| 2D Core | 4 | 0.3955 |
| 3D Demographics | 6 | 0.2843 |
| 3D Ratio | 3 | 0.3973 |
| 4D Core Ratio | 2 | 0.3027 |
| 5D With Gender Exploratory | 3 | 0.2522 |

Nhận xét:

- 2D Core đạt Silhouette 0.3955 tại K = 4.
- 3D Ratio đạt Silhouette 0.3973 tại K = 3.
- 3D Demographics giữ lại thông tin về độ tuổi, thu nhập và chi tiêu.
- Không gian 4D và 5D không cho thấy lợi ích rõ ràng trong lần thực nghiệm này.
- Không nên so sánh tuyệt đối Silhouette giữa các không gian có số chiều và đặc trưng khác nhau.

Grid Search khảo sát K = 2..8, hai phương pháp khởi tạo random và k-means++, cùng các cấu hình max_iter và tol được khai báo trong `config.yaml`.

## 7. Tracking và quản lý báo cáo

Dự án sử dụng Run_ID để phân biệt từng lần thực nghiệm.

Các thành phần chính:

| Thành phần | Chức năng |
|---|---|
| `src/tracking.py` | Quản lý tiến trình và Run_ID |
| `src/figure_manager.py` | Thu thập, phân loại hình ảnh |
| `src/report.py` | Tổng hợp và xuất báo cáo |
| `logs/` | Lưu nhật ký thực thi |
| `progress_results/` | Lưu trạng thái Pipeline |
| `docs/experiment_logs.csv` | Lưu lịch sử thực nghiệm |

Báo cáo được xuất riêng theo Run_ID thành ba định dạng:

- Markdown.
- HTML.
- PDF.

## 8. Dự đoán khách hàng mới

Sau khi huấn luyện, mô hình được sử dụng để dự đoán cụm cho khách hàng mới.

Chức năng inference được triển khai trong:

```text
src/predict.py
```

Giao diện người dùng được triển khai bằng Streamlit trong:

```text
app.py
```

Quy trình dự đoán:

1. Nhận thông tin khách hàng.
2. Tải mô hình K-means đã huấn luyện.
3. Tải scaler đã lưu.
4. Chuẩn hóa dữ liệu bằng các tham số cũ.
5. Dự đoán Cluster tương ứng.
6. Lưu lịch sử dự đoán.

Lịch sử inference được lưu tại:

```text
reports/customer_segmentation/inference_history.csv
```

## 9. Hạn chế và lưu ý

- K-means phụ thuộc vào cách khởi tạo tâm cụm và số lượng cụm K.
- Silhouette của mô hình cơ sở ở mức tương đối, cho thấy các cụm chưa tách biệt hoàn toàn.
- Việc lựa chọn feature space ảnh hưởng đến kết quả phân cụm.
- Các kết quả phân cụm cần được xem xét cùng biểu đồ và ý nghĩa thực tế của từng nhóm.
- Gender không được đưa vào mô hình cơ sở vì việc mã hóa biến phân loại thành số có thể tạo ra giả định khoảng cách không phù hợp.
- Các chỉ số đánh giá chỉ phản ánh những khía cạnh nhất định của cấu trúc cụm, không thay thế việc diễn giải nghiệp vụ.

## 10. Kết luận

Lab03 đã xây dựng được quy trình Customer Segmentation sử dụng thuật toán K-means tự cài đặt bằng NumPy.

Dự án thực hiện đầy đủ các giai đoạn khám phá dữ liệu, tiền xử lý, huấn luyện, đánh giá, thực nghiệm mở rộng, tracking và inference.

Mô hình chính sử dụng K = 6 với ba đặc trưng Age, Annual Income và Spending Score, tạo ra sáu nhóm khách hàng có quy mô tương đối cân bằng và đặc điểm khác nhau về độ tuổi, thu nhập và mức độ chi tiêu.

Các thực nghiệm mở rộng giúp đánh giá thêm ảnh hưởng của việc lựa chọn không gian đặc trưng đến kết quả phân cụm.

Qua bài thực hành, dự án thể hiện được cách triển khai một quy trình học máy không giám sát từ dữ liệu đầu vào đến phân tích kết quả và ứng dụng dự đoán cho khách hàng mới.