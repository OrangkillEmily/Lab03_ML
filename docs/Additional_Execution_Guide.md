# HƯỚNG DẪN THỰC THI ADDITIONAL IMAGE SEGMENTATION

## 1. Giới thiệu

Tài liệu hướng dẫn cài đặt, chuẩn bị dữ liệu và thực thi phần mở rộng Image Segmentation trong Lab03.

Phần này sử dụng K-means tự cài đặt bằng NumPy để phân đoạn ảnh theo màu RGB.

## 2. Chuẩn bị dữ liệu

Đặt các ảnh đầu vào trong:

```text
data/additional/
├── image1.jpg
└── image2.jpg
```

Pipeline tự động tìm kiếm các ảnh hợp lệ trong thư mục này và các thư mục con.

Các định dạng được hỗ trợ:

- JPG, JPEG
- PNG
- BMP
- TIF, TIFF
- WEBP

## 3. Cài đặt thư viện

Mở PowerShell tại thư mục gốc `Lab03_ML`.

Nếu đã tạo môi trường ảo cho Customer Segmentation thì có thể sử dụng lại môi trường đó.

```powershell
.\.venv\Scripts\Activate.ps1
```

Cài đặt các thư viện:

```powershell
pip install -r requirements.txt
```

Các thư viện chính được sử dụng:

- NumPy
- Pandas
- Matplotlib
- Pillow
- ReportLab

## 4. Chạy Pipeline

Tại thư mục gốc dự án, thực hiện:

```powershell
python -m src.additional.pipeline
```

Pipeline tự động thực hiện toàn bộ các giai đoạn.

### Giai đoạn 1. Đọc ảnh (IMAGE_LOADING)

- Tìm ảnh trong `data/additional/`.
- Kiểm tra định dạng ảnh.
- Chuyển ảnh sang RGB.
- Ghi nhận kích thước và số lượng pixel.

### Giai đoạn 2. Elbow Method (ELBOW)

Khảo sát các giá trị:

```text
K = [2, 3, 4, 5, 6, 8]
```

Với mỗi ảnh, hệ thống:

1. Chuyển ảnh thành ma trận pixel RGB.
2. Lấy mẫu tối đa 20.000 pixel.
3. Huấn luyện K-means với từng giá trị K.
4. Ghi nhận Inertia và số vòng lặp.
5. Tạo biểu đồ Elbow.

### Giai đoạn 3. Phân đoạn ảnh (SEGMENTATION)

Thực hiện phân đoạn với:

```text
K = [3, 5, 8]
```

Với mỗi ảnh:

1. Lấy mẫu pixel để huấn luyện.
2. Huấn luyện K-means++.
3. Dự đoán nhãn cho toàn bộ pixel theo batch.
4. Thay pixel bằng màu tâm cụm.
5. Lưu ảnh phân đoạn.
6. Tạo ảnh so sánh và biểu đồ bảng màu.

### Giai đoạn 4. Lưu kết quả (VISUALIZATION)

Hệ thống lưu:

- Dữ liệu Elbow.
- Dữ liệu thống kê bảng màu.
- Biểu đồ Elbow.
- Ảnh phân đoạn.
- Ảnh so sánh.
- Biểu đồ bảng màu.

### Giai đoạn 5. Tạo báo cáo (REPORT)

Sau khi các giai đoạn trước hoàn thành, hệ thống tự động tạo:

- Báo cáo Markdown.
- Báo cáo HTML.
- Báo cáo PDF.

Không cần chạy riêng `src.additional.report` sau khi Pipeline hoàn thành thành công.

## 5. Vị trí lưu kết quả

### 5.1. Báo cáo

```text
reports/
└── additional_image_segmentation/
    ├── image_segmentation_report.md
    ├── image_segmentation_report.html
    └── image_segmentation_report.pdf
```

Các file báo cáo được cập nhật khi Pipeline tạo báo cáo mới.

### 5.2. Hình ảnh và dữ liệu thực nghiệm

```text
reports/
└── figures/
    └── additional_image_segmentation/
        └── <Run_ID>/
            ├── elbow/
            │   └── elbow_method.png
            ├── segmentation/
            │   ├── image1_segmented_k3.png
            │   ├── image1_segmented_k5.png
            │   ├── image1_segmented_k8.png
            │   ├── image1_comparison.png
            │   └── ...
            ├── palette/
            │   ├── image1_palette_k3.png
            │   ├── image1_palette_k5.png
            │   └── ...
            ├── elbow_results.csv
            └── palette_results.csv
```

`<Run_ID>` là mã định danh của lần chạy thực tế.

### 5.3. Tracking và Logging

```text
logs/
└── Additional_Image_Segmentation/

progress_results/
└── Additional_Image_Segmentation/
```

Hai thư mục này lưu nhật ký và trạng thái thực thi của phần Additional theo Run_ID.

## 6. Sử dụng Notebook

Notebook thực nghiệm:

```text
notebooks/Additional_Image_Segmentation.ipynb
```

Mở notebook bằng Jupyter Notebook hoặc Jupyter trong VS Code.

Notebook sử dụng các module trong `src.additional`, bao gồm:

- `load_rgb_image`
- `image_to_pixels`
- `KMeansFromScratch`
- `make_sample`
- `plot_elbow`
- `plot_segmentation_comparison`
- `plot_color_palette`

Notebook phù hợp để theo dõi và thực nghiệm từng bước. Pipeline Python phù hợp để thực thi tự động toàn bộ quy trình và quản lý kết quả theo Run_ID.

## 7. Kiểm tra kết quả

Sau khi Pipeline chạy thành công, kiểm tra:

1. Terminal hiển thị thông báo hoàn thành và Run_ID.
2. Thư mục `progress_results/Additional_Image_Segmentation/` có trạng thái SUCCESS.
3. Thư mục `reports/figures/additional_image_segmentation/` có kết quả theo Run_ID.
4. Thư mục `reports/additional_image_segmentation/` có đủ ba định dạng báo cáo.

## 8. Lưu ý

- Cần đặt ít nhất một ảnh hợp lệ trong `data/additional/`.
- Ảnh được chuyển về RGB trước khi xử lý.
- K-means phân cụm theo màu sắc pixel, không phải nhận diện đối tượng.
- Việc tăng K làm tăng số màu đại diện, không đảm bảo chất lượng nhận diện đối tượng tốt hơn.
- Không xóa dữ liệu tracking nếu còn cần đối chiếu báo cáo theo Run_ID.
- Nên chạy Pipeline từ thư mục gốc dự án để các đường dẫn được xác định chính xác.