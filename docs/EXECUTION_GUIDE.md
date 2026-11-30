# HƯỚNG DẪN THỰC THI LAB03

## 1. Giới thiệu

Tài liệu hướng dẫn cách cài đặt môi trường, thực thi các chức năng và kiểm thử dự án Lab03 - Customer Segmentation.

Dự án sử dụng thuật toán K-means tự cài đặt bằng NumPy để phân cụm khách hàng dựa trên các đặc trưng Age, Annual Income và Spending Score.

**Yêu cầu:** Python đã được cài đặt và có thể sử dụng lệnh `python` trong PowerShell.

## 2. Cài đặt môi trường

Mở PowerShell tại thư mục gốc `Lab03_ML`.

### Bước 1. Tạo môi trường ảo

```powershell
python -m venv .venv
```

### Bước 2. Kích hoạt môi trường

```powershell
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell không cho phép chạy script, có thể cần điều chỉnh Execution Policy theo thiết lập phù hợp của máy.

### Bước 3. Cài đặt thư viện

```powershell
pip install -r requirements.txt
```

## 3. Chuẩn bị dữ liệu

Đặt dữ liệu đầu vào tại:

```text
data/raw/customer_segmentation.csv
```

Dữ liệu cần có các cột:

- Customer ID
- Age
- Gender
- Annual Income
- Spending Score

Trong mô hình cơ sở, ba đặc trưng được sử dụng để phân cụm là Age, Annual Income và Spending Score.

Customer ID chỉ dùng để định danh. Gender được giữ lại để mô tả đặc điểm cụm, không tham gia tính khoảng cách trong mô hình cơ sở.

## 4. Chạy Pipeline

Đứng tại thư mục gốc của dự án trước khi thực hiện các lệnh.

### 4.1. Pipeline cơ bản

```powershell
python -m src.pipeline
```

Pipeline cơ bản thực hiện:

1. Khám phá dữ liệu (EDA).
2. Tiền xử lý và chuẩn hóa dữ liệu.
3. Huấn luyện K-means và lựa chọn K.
4. Đánh giá kết quả phân cụm.
5. Thu thập và phân loại hình ảnh theo Run_ID.
6. Hoàn tất và lưu trạng thái thực thi.

Mỗi lần chạy tạo một Run_ID riêng để quản lý tiến trình và kết quả.

### 4.2. Pipeline mở rộng

```powershell
python -m src.pipeline --extended
```

Ngoài các bước cơ bản, chế độ mở rộng thực hiện thêm:

- So sánh các không gian đặc trưng (Feature Space Comparison).
- Grid Search các cấu hình K-means.
- Minh họa quá trình hội tụ của thuật toán.

Kết quả thực nghiệm mở rộng được lưu trong thư mục dữ liệu xử lý và hình ảnh theo cấu hình của dự án.

**Lưu ý:** Pipeline không tự động xuất báo cáo cuối cùng. Báo cáo được tạo riêng bằng `src.report`.

## 5. Chạy riêng từng giai đoạn

Có thể thực thi từng module độc lập từ thư mục gốc:

### 5.1. Khám phá dữ liệu

```powershell
python -m src.eda
```

Thực hiện thống kê dữ liệu, kiểm tra giá trị thiếu, dòng trùng và trực quan hóa đặc trưng.

### 5.2. Tiền xử lý

```powershell
python -m src.preprocess
```

Làm sạch dữ liệu, lựa chọn đặc trưng và chuẩn hóa Z-score.

### 5.3. Huấn luyện

```powershell
python -m src.train
```

Thử nghiệm các giá trị K, đánh giá và lựa chọn mô hình K-means.

### 5.4. Đánh giá

```powershell
python -m src.evaluate
```

Gán nhãn cụm, tính các chỉ số đánh giá và tạo hồ sơ đặc trưng của từng cụm.

### 5.5. Thực nghiệm mở rộng

```powershell
python -m src.experiments
```

So sánh các không gian đặc trưng và khảo sát các cấu hình bằng Grid Search.

### 5.6. Minh họa quá trình hội tụ

```powershell
python -m src.demo_convergence
```

Tạo biểu đồ thể hiện sự thay đổi Inertia và độ dịch chuyển tâm cụm qua các vòng lặp.

**Lưu ý:** Khi chạy từng module riêng lẻ, cần đảm bảo đầu vào và kết quả của các giai đoạn trước đã tồn tại. Chạy riêng không tương đương với chạy toàn bộ Pipeline.

## 6. Tạo báo cáo

Sau khi Pipeline chạy thành công, sử dụng lệnh:

```powershell
python -m src.report
```

Lệnh trên sẽ chọn Run_ID mới nhất để tạo báo cáo.

Nếu muốn tạo báo cáo cho một lần chạy cụ thể:

```powershell
python -m src.report --run-id <RUN_ID>
```

Thay `<RUN_ID>` bằng mã Run_ID thực tế.

Báo cáo được xuất thành ba định dạng:

- Markdown (.md)
- HTML (.html)
- PDF (.pdf)

Thư mục lưu báo cáo:

```text
reports/
└── customer_segmentation/
    ├── report_<Run_ID>.md
    ├── report_<Run_ID>.html
    └── report_<Run_ID>.pdf
```

## 7. Dự đoán khách hàng mới (Inference)

### 7.1. Chạy bằng dòng lệnh

```powershell
python -m src.predict
```

Module sử dụng mô hình và scaler đã lưu để dự đoán cụm cho một khách hàng mẫu.

### 7.2. Chạy giao diện Streamlit

```powershell
python -m streamlit run app.py
```

Giao diện cho phép nhập:

- Tuổi (Age).
- Thu nhập hằng năm (Annual Income).
- Điểm chi tiêu (Spending Score).

Sau khi nhập thông tin và nhấn nút dự đoán, hệ thống hiển thị Cluster tương ứng và thông tin liên quan nếu có dữ liệu hồ sơ cụm.

Lịch sử dự đoán được lưu tại:

```text
reports/customer_segmentation/inference_history.csv
```

## 8. Kiểm thử

Chạy kiểm thử bằng lệnh:

```powershell
python -m unittest discover -s tests -v
```

Bộ kiểm thử hiện có tập trung vào thuật toán K-means trong `tests/test_kmeans.py`.

## 9. Thứ tự thực thi đề xuất

Đối với lần chạy đầu tiên, nên thực hiện theo thứ tự:

1. Cài đặt môi trường và thư viện.
2. Kiểm tra dữ liệu đầu vào.
3. Chạy Pipeline cơ bản.
4. Chạy Pipeline mở rộng nếu cần khảo sát thêm.
5. Tạo báo cáo theo Run_ID.
6. Chạy inference hoặc giao diện Streamlit.
7. Thực hiện kiểm thử.

## 10. Lưu ý

- Các lệnh được thực hiện từ thư mục gốc `Lab03_ML`.
- Cần có dữ liệu đầu vào trước khi chạy Pipeline.
- Inference yêu cầu mô hình và scaler đã được tạo từ quá trình huấn luyện.
- Khi chạy báo cáo cho một Run_ID cụ thể, cần bảo đảm dữ liệu tracking tương ứng vẫn tồn tại.
- Nên lưu lại Run_ID của mỗi lần chạy để thuận tiện kiểm tra và tái tạo báo cáo.