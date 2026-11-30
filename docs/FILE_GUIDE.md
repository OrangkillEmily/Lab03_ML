# HƯỚNG DẪN CẤU TRÚC FILE LAB03

## 1. Tổng quan

Lab03 - Customer Segmentation được tổ chức thành các thành phần riêng biệt nhằm tách biệt dữ liệu, xử lý, mô hình, thực nghiệm, báo cáo và kiểm thử.

Ngoài bài toán Customer Segmentation, dự án còn có phần mở rộng **Additional Image Segmentation**, sử dụng thuật toán K-means để phân đoạn ảnh dựa trên màu sắc của các pixel.

Tài liệu này mô tả chức năng của các thư mục và file quan trọng trong dự án.

## 2. Cấu trúc thư mục

```text
Lab03_ML/
├── agents/
├── app.py
├── config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── additional/
│       ├── image1.jpg
│       └── image2.jpg
├── docs/
│   ├── images/
│   ├── EXECUTION_GUIDE.md
│   ├── FILE_GUIDE.md
│   ├── LAB03_REPORT.md
│   ├── Additional_Image_Segmentation.md
│   ├── Additional_Execution_Guide.md
│   ├── Lab03_descript.md
│   ├── Kmeans.md
│   ├── Pipeline_Phase.md
│   ├── Training_Phase.md
│   ├── Inference_Phase.md
│   ├── Tracking_and_Reports.md
│   ├── experiment_analysis.md
│   ├── results_summary.md
│   └── experiment_logs.csv
├── logs/
│   └── Additional_Image_Segmentation/
├── models/
├── notebooks/
│   ├── lab03.ipynb
│   └── Additional_Image_Segmentation.ipynb
├── progress_results/
│   └── Additional_Image_Segmentation/
├── reports/
│   ├── customer_segmentation/
│   ├── additional_image_segmentation/
│   └── figures/
│       └── additional_image_segmentation/
├── src/
│   ├── models/
│   │   └── kmeans.py
│   ├── additional/
│   │   ├── __init__.py
│   │   ├── image_io.py
│   │   ├── kmeans.py
│   │   ├── pipeline.py
│   │   ├── report.py
│   │   ├── segmentation.py
│   │   └── visualization.py
│   ├── eda.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── experiments.py
│   ├── demo_convergence.py
│   ├── predict.py
│   ├── tracking.py
│   ├── figure_manager.py
│   ├── report.py
│   ├── pipeline.py
│   ├── utils.py
│   └── visualize.py
├── tests/
├── requirements.txt
└── README.md
```

## 3. Các thư mục dữ liệu

| Thư mục | Chức năng |
|---|---|
| `data/raw/` | Chứa dữ liệu khách hàng ban đầu |
| `data/processed/` | Chứa dữ liệu sau tiền xử lý, dữ liệu chuẩn hóa và kết quả đánh giá |
| `data/additional/` | Chứa các ảnh đầu vào phục vụ Additional Image Segmentation |
| `models/` | Lưu mô hình K-means đã huấn luyện |
| `logs/` | Lưu nhật ký thực thi Pipeline |
| `progress_results/` | Lưu trạng thái và kết quả tracking theo Run_ID |
| `reports/` | Lưu báo cáo, hình ảnh và lịch sử inference |
| `notebooks/` | Chứa notebook thực nghiệm cho Customer Segmentation và Additional Image Segmentation |
| `tests/` | Chứa các chương trình kiểm thử |
| `agents/` | Chứa tài liệu mô tả, quy tắc và hướng dẫn cho dự án |

## 4. Các module trong src/

### 4.1. Nhóm xử lý dữ liệu

| File | Chức năng |
|---|---|
| `eda.py` | Khám phá dữ liệu, thống kê và trực quan hóa |
| `preprocess.py` | Làm sạch dữ liệu, chọn đặc trưng và chuẩn hóa Z-score |
| `utils.py` | Chứa các hàm tiện ích dùng trong dự án |

### 4.2. Nhóm mô hình và huấn luyện

| File | Chức năng |
|---|---|
| `models/kmeans.py` | Cài đặt thuật toán K-means bằng NumPy |
| `train.py` | Thử nghiệm các giá trị K, đánh giá và lưu mô hình |
| `evaluate.py` | Gán nhãn cụm, tính chỉ số và xây dựng hồ sơ cụm |

### 4.3. Nhóm thực nghiệm và trực quan hóa

| File | Chức năng |
|---|---|
| `experiments.py` | So sánh các không gian đặc trưng và thực hiện Grid Search |
| `demo_convergence.py` | Minh họa quá trình hội tụ của K-means |
| `visualize.py` | Hỗ trợ trực quan hóa kết quả |
| `figure_manager.py` | Thu thập và phân loại hình ảnh theo Run_ID và Stage |

### 4.4. Nhóm quản lý và báo cáo

| File | Chức năng |
|---|---|
| `tracking.py` | Quản lý Run_ID, trạng thái thực thi và nhật ký |
| `report.py` | Tổng hợp thông tin và xuất báo cáo Markdown, HTML, PDF |
| `pipeline.py` | Điều phối các giai đoạn của Pipeline |

### 4.5. Nhóm dự đoán

| File | Chức năng |
|---|---|
| `predict.py` | Tải mô hình, scaler và dự đoán cụm cho khách hàng mới |
| `app.py` | Giao diện Streamlit để nhập thông tin và thực hiện inference |

## 5. Phần mở rộng: Additional Image Segmentation

### 5.1. Tổng quan

Additional Image Segmentation là phần mở rộng của Lab03, ứng dụng thuật toán K-means để phân đoạn ảnh dựa trên màu sắc của từng pixel.

Thay vì phân cụm khách hàng như phần chính, phần Additional xem mỗi pixel trong ảnh là một điểm dữ liệu với ba đặc trưng RGB:

- R: Red.
- G: Green.
- B: Blue.

K-means nhóm các pixel có màu sắc gần nhau vào cùng một cụm. Mỗi pixel sau đó được thay thế bằng màu đại diện của cụm tương ứng, tạo ra ảnh đã phân đoạn.

### 5.2. Dữ liệu đầu vào

| Đường dẫn | Nội dung |
|---|---|
| `data/additional/image1.jpg` | Ảnh đầu vào thứ nhất |
| `data/additional/image2.jpg` | Ảnh đầu vào thứ hai |

Chương trình hỗ trợ các định dạng JPG, JPEG, PNG, BMP, TIF, TIFF và WEBP. Việc tìm kiếm ảnh được thực hiện trong thư mục dữ liệu Additional và các thư mục con.

### 5.3. Các module trong src/additional/

| File | Chức năng |
|---|---|
| `image_io.py` | Đọc ảnh và chuyển ảnh RGB thành dữ liệu pixel |
| `kmeans.py` | Cài đặt thuật toán K-means bằng NumPy dành cho phân đoạn ảnh |
| `segmentation.py` | Thực hiện phân đoạn ảnh dựa trên kết quả phân cụm pixel |
| `visualization.py` | Trực quan hóa Elbow, ảnh sau phân đoạn, ảnh so sánh và bảng màu |
| `pipeline.py` | Điều phối toàn bộ quá trình Image Segmentation |
| `report.py` | Tổng hợp kết quả và xuất báo cáo |
| `__init__.py` | Khởi tạo package `additional` và hỗ trợ import các module |

### 5.4. Quy trình xử lý

Phần Additional thực hiện các giai đoạn chính:

| Giai đoạn | Chức năng |
|---|---|
| IMAGE_LOADING | Đọc ảnh đầu vào và chuyển đổi thành dữ liệu RGB |
| ELBOW | Khảo sát số cụm K bằng phương pháp Elbow |
| SEGMENTATION | Phân đoạn ảnh với các giá trị K được lựa chọn |
| VISUALIZATION | Tạo hình ảnh so sánh, bảng màu và kết quả trực quan |
| REPORT | Tổng hợp thông tin và xuất báo cáo |

Các giá trị K được khảo sát trong Elbow:

`[2, 3, 4, 5, 6, 8]`

Các giá trị K sử dụng trong phân đoạn ảnh:

`[3, 5, 8]`

Một số tham số chính:

| Tham số | Giá trị | Ý nghĩa |
|---|---:|---|
| `MAX_FIT_PIXELS` | 20.000 | Số pixel tối đa sử dụng khi fit mô hình |
| `MAX_ITER` | 100 | Số vòng lặp tối đa |
| `RANDOM_STATE` | 42 | Cố định kết quả khởi tạo ngẫu nhiên |
| `PREDICT_BATCH_SIZE` | 50.000 | Số pixel xử lý trong mỗi batch dự đoán |

### 5.5. Các thư mục và file đầu ra

**Báo cáo:**

```text
reports/
└── additional_image_segmentation/
    ├── image_segmentation_report.md
    ├── image_segmentation_report.html
    └── image_segmentation_report.pdf
```

Các báo cáo chứa thông tin về quá trình phân đoạn ảnh và kết quả thực nghiệm.

**Hình ảnh và kết quả theo Run_ID:**

```text
reports/
└── figures/
    └── additional_image_segmentation/
        └── <Run_ID>/
            ├── elbow/
            │   ├── elbow_method.png
            │   └── elbow_results.csv
            ├── palette/
            │   ├── *_palette_k*.png
            │   └── palette_results.csv
            └── segmentation/
                ├── *_segmented_k*.png
                └── *_comparison.png
```

Các hình ảnh và kết quả được phân loại theo từng giai đoạn, giúp dễ dàng đối chiếu giữa các lần thực nghiệm.

### 5.6. Tracking và Logging

Phần Additional sử dụng hệ thống Tracking để quản lý từng lần chạy.

| Thư mục | Chức năng |
|---|---|
| `logs/Additional_Image_Segmentation/` | Lưu nhật ký thực thi |
| `progress_results/Additional_Image_Segmentation/` | Lưu trạng thái và tiến trình theo Run_ID |
| `reports/figures/additional_image_segmentation/` | Lưu kết quả hình ảnh và dữ liệu theo Run_ID |

Việc sử dụng Run_ID giúp phân biệt các lần chạy và liên kết trạng thái thực thi với kết quả tương ứng.

### 5.7. Cách thực thi

Chạy Pipeline Additional từ thư mục gốc của dự án:

```bash
python -m src.additional.pipeline
```

Sau khi thực thi, chương trình tự động thực hiện các giai đoạn xử lý, lưu kết quả, cập nhật Tracking và tạo báo cáo.

Ngoài ra, có thể sử dụng notebook:

```text
notebooks/Additional_Image_Segmentation.ipynb
```

Notebook hỗ trợ thực nghiệm và quan sát từng bước của quá trình phân đoạn ảnh.

## 6. Các file cấu hình và tài nguyên

| File | Chức năng |
|---|---|
| `config.yaml` | Cấu hình dữ liệu, đặc trưng, giá trị K và tham số thực nghiệm |
| `requirements.txt` | Danh sách thư viện cần cài đặt |
| `README.md` | Giới thiệu dự án và hướng dẫn sử dụng tổng quan |

## 7. Các file đầu ra quan trọng của Customer Segmentation

### 7.1. Dữ liệu sau tiền xử lý

| File | Nội dung |
|---|---|
| `customers_clean.csv` | Dữ liệu khách hàng sau làm sạch |
| `X_scaled.csv` | Dữ liệu đặc trưng sau chuẩn hóa |
| `scaler.json` | Thông tin mean, standard deviation và các đặc trưng dùng chuẩn hóa |
| `outlier_summary.csv` | Thống kê ngoại lệ nếu được tạo |
| `grid_search_results.csv` | Kết quả khảo sát cấu hình Grid Search |
| `cluster_profile.csv` | Thống kê đặc điểm của từng cụm |

### 7.2. Mô hình

```text
models/
└── best_kmeans.pkl
```

File `best_kmeans.pkl` lưu mô hình K-means được lựa chọn sau quá trình huấn luyện.

Mô hình này được sử dụng lại trong giai đoạn inference.

### 7.3. Tracking và Logging

| File | Nội dung |
|---|---|
| `progress_results/progress_<Run_ID>.json` | Trạng thái, thông tin các giai đoạn và kết quả của một lần chạy |
| `logs/pipeline_<Run_ID>.log` | Nhật ký thực thi Pipeline |
| `docs/experiment_logs.csv` | Lịch sử thực nghiệm |
| `reports/metrics_summary.csv` | Tổng hợp các chỉ số đánh giá |

Run_ID giúp phân biệt các lần thực nghiệm và liên kết kết quả với nhật ký tương ứng.

## 8. Tài liệu trong docs/

| File | Nội dung |
|---|---|
| `Lab03_descript.md` | Mô tả tổng quan bài toán, dữ liệu và phương pháp |
| `Kmeans.md` | Nguyên lý và cách cài đặt thuật toán K-means |
| `Pipeline_Phase.md` | Giải thích luồng hoạt động của Pipeline |
| `Training_Phase.md` | Giải thích giai đoạn huấn luyện và lựa chọn K |
| `Inference_Phase.md` | Giải thích quy trình dự đoán khách hàng mới |
| `Tracking_and_Reports.md` | Giải thích Tracking, Logging và Report |
| `experiment_analysis.md` | Phân tích các thực nghiệm mở rộng |
| `results_summary.md` | Tổng hợp chỉ số đánh giá và hồ sơ các cụm |
| `experiment_logs.csv` | Lịch sử thực nghiệm |
| `images/` | Hình ảnh minh họa và kết quả trực quan hóa |
| `EXECUTION_GUIDE.md` | Hướng dẫn cài đặt và thực thi |
| `FILE_GUIDE.md` | Hướng dẫn cấu trúc file |
| `LAB03_REPORT.md` | Báo cáo tổng kết bài thực hành |
| `Additional_Image_Segmentation.md` | Mô tả phương pháp và quy trình Additional Image Segmentation |
| `Additional_Execution_Guide.md` | Hướng dẫn thực thi phần Additional Image Segmentation |

## 9. Luồng liên kết giữa các thành phần

### 9.1. Customer Segmentation

```text
data/raw/
    |
    v
src/eda.py
    |
    v
src/preprocess.py
    |
    v
data/processed/
    |
    v
src/train.py
    |
    v
models/best_kmeans.pkl
    |
    v
src/evaluate.py
    |
    v
cluster_profile.csv
    |
    v
src/figure_manager.py
    |
    v
reports/figures/
    |
    v
src/report.py
    |
    v
reports/customer_segmentation/
```

Các thành phần Tracking và Logging được sử dụng để quản lý quá trình thực thi. Sau khi huấn luyện, `predict.py` và `app.py` sử dụng mô hình cùng scaler đã lưu để dự đoán khách hàng mới.

### 9.2. Additional Image Segmentation

```text
data/additional/
    |
    v
src/additional/image_io.py
    |
    v
src/additional/kmeans.py
    |
    v
src/additional/segmentation.py
    |
    v
src/additional/visualization.py
    |
    v
reports/figures/additional_image_segmentation/<Run_ID>/
    |
    v
src/additional/report.py
    |
    v
reports/additional_image_segmentation/
```

Pipeline Additional được điều phối bởi `src/additional/pipeline.py`. Trong quá trình chạy, hệ thống cập nhật Tracking và Logging để lưu trạng thái, nhật ký và kết quả theo từng Run_ID.

## 10. Lưu ý

- Không chỉnh sửa trực tiếp dữ liệu gốc nếu không cần thiết.
- Không đưa Customer ID vào các đặc trưng tính khoảng cách.
- Mô hình Customer Segmentation cơ sở sử dụng Age, Annual Income và Spending Score.
- Inference phải sử dụng scaler đã lưu từ quá trình huấn luyện.
- Các file kết quả có thể được cập nhật sau mỗi lần chạy Pipeline.
- Cần giữ Run_ID để đối chiếu báo cáo, tiến trình và nhật ký.
- Đối với Additional Image Segmentation, ảnh đầu vào cần được đặt trong `data/additional/`.
- Kết quả phân đoạn ảnh, hình ảnh trực quan và báo cáo được lưu riêng trong các thư mục Additional, không trộn lẫn với kết quả Customer Segmentation.
- Có thể chạy riêng Customer Segmentation và Additional Image Segmentation thông qua Pipeline tương ứng.