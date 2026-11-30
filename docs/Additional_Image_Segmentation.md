# IMAGE SEGMENTATION - PHẦN MỞ RỘNG LAB03

## 1. Giới thiệu

Additional Image Segmentation là phần mở rộng của Lab03, sử dụng thuật toán K-means tự cài đặt bằng NumPy để phân đoạn ảnh dựa trên màu sắc.

Thay vì phân cụm khách hàng theo các đặc trưng số, phần mở rộng này xem mỗi pixel trong ảnh là một điểm dữ liệu có ba đặc trưng RGB:

- Red (R): Giá trị màu đỏ.
- Green (G): Giá trị màu xanh lá.
- Blue (B): Giá trị màu xanh dương.

Mục tiêu là gom các pixel có màu sắc gần nhau vào cùng một cụm, sau đó thay màu của mỗi pixel bằng màu đại diện của cụm tương ứng.

## 2. Dữ liệu đầu vào

Ảnh đầu vào được lưu tại:

```text
data/additional/
├── image1.jpg
└── image2.jpg
```

Pipeline hỗ trợ các định dạng:

- JPG, JPEG
- PNG
- BMP
- TIF, TIFF
- WEBP

Các ảnh được tìm kiếm đệ quy trong thư mục đầu vào.

## 3. Cấu trúc mã nguồn

```text
src/
└── additional/
    ├── __init__.py
    ├── image_io.py
    ├── kmeans.py
    ├── segmentation.py
    ├── visualization.py
    ├── report.py
    └── pipeline.py
```

| File | Chức năng |
|---|---|
| `image_io.py` | Đọc ảnh, chuyển ảnh sang RGB và chuyển đổi ảnh thành ma trận pixel |
| `kmeans.py` | Cài đặt thuật toán K-means bằng NumPy và hỗ trợ lấy mẫu pixel |
| `segmentation.py` | Thực hiện phân đoạn ảnh bằng K-means |
| `visualization.py` | Vẽ biểu đồ Elbow, so sánh ảnh và trực quan hóa bảng màu |
| `report.py` | Tạo báo cáo Markdown, HTML và PDF |
| `pipeline.py` | Điều phối toàn bộ quy trình Image Segmentation |

## 4. Cơ sở lý thuyết

### 4.1. Biểu diễn ảnh dưới dạng dữ liệu

Ảnh RGB có kích thước:

\[
H \times W \times 3
\]

Trong đó:

- \(H\): Chiều cao ảnh.
- \(W\): Chiều rộng ảnh.
- 3: Ba kênh màu RGB.

Ảnh được chuyển thành ma trận pixel:

\[
X \in \mathbb{R}^{N \times 3}
\]

Với:

\[
N = H \times W
\]

Mỗi dòng trong ma trận tương ứng với một pixel có ba giá trị RGB.

### 4.2. Thuật toán K-means

K-means chia các pixel thành K cụm dựa trên khoảng cách Euclidean trong không gian RGB.

Hàm mục tiêu:

\[
J = \sum_{i=1}^{N}\left\|x_i-\mu_{c_i}\right\|^2
\]

Trong đó:

- \(x_i\): Vector RGB của pixel thứ i.
- \(\mu_{c_i}\): Tâm cụm được gán cho pixel.
- \(c_i\): Nhãn cụm của pixel.
- \(N\): Tổng số pixel.

Thuật toán thực hiện:

1. Khởi tạo K tâm cụm bằng K-means++.
2. Tính khoảng cách từ pixel đến các tâm cụm.
3. Gán pixel vào cụm gần nhất.
4. Cập nhật tâm cụm bằng trung bình các pixel trong cụm.
5. Lặp lại cho đến khi hội tụ hoặc đạt số vòng lặp tối đa.

### 4.3. Phương pháp K-means++

K-means++ được sử dụng để khởi tạo tâm cụm.

- Chọn tâm đầu tiên ngẫu nhiên.
- Tính khoảng cách bình phương từ các điểm đến tâm gần nhất đã chọn.
- Chọn tâm tiếp theo theo xác suất tỷ lệ với khoảng cách bình phương.
- Lặp lại cho đến khi đủ K tâm.

### 4.4. Tái tạo ảnh

Sau khi huấn luyện, mỗi pixel được gán nhãn cụm. Giá trị RGB ban đầu được thay bằng màu của tâm cụm tương ứng.

Ma trận pixel sau phân đoạn được reshape về kích thước ảnh ban đầu để tạo ảnh kết quả.

## 5. Tối ưu xử lý ảnh

Ảnh có độ phân giải lớn chứa nhiều pixel, vì vậy huấn luyện trực tiếp trên toàn bộ pixel có thể tốn nhiều bộ nhớ và thời gian.

Pipeline áp dụng hai kỹ thuật:

**Lấy mẫu pixel để huấn luyện**

- Sử dụng lấy mẫu ngẫu nhiên không hoàn lại.
- Giới hạn tối đa 20.000 pixel cho quá trình fit trong pipeline.
- Random state = 42 để hỗ trợ tái lập thực nghiệm.

**Dự đoán theo batch**

Sau khi huấn luyện trên tập pixel lấy mẫu, mô hình dự đoán nhãn cho toàn bộ pixel theo từng batch với kích thước 50.000 pixel.

Cách này giúp giảm lượng bộ nhớ cần thiết khi xử lý ảnh lớn.

## 6. Thiết lập thực nghiệm

| Tham số | Giá trị |
|---|---:|
| Không gian màu | RGB |
| K khởi tạo Elbow | 2, 3, 4, 5, 6, 8 |
| K phân đoạn ảnh | 3, 5, 8 |
| Phương pháp khởi tạo | K-means++ |
| Random state | 42 |
| Số vòng lặp tối đa | 100 |
| Số pixel fit tối đa | 20.000 |
| Batch dự đoán | 50.000 |

## 7. Quy trình thực hiện

```text
Ảnh đầu vào
     |
     v
Đọc ảnh bằng image_io.py
     |
     v
Chuyển ảnh sang RGB
     |
     v
Chuyển ảnh thành ma trận pixel
     |
     v
Lấy mẫu pixel
     |
     v
Elbow Method
     |
     v
Huấn luyện K-means
     |
     v
Dự đoán nhãn cho toàn bộ pixel
     |
     v
Thay pixel bằng màu tâm cụm
     |
     v
Tạo ảnh phân đoạn
     |
     v
Trực quan hóa bảng màu
     |
     v
Lưu kết quả và tạo báo cáo
```

## 8. Các giai đoạn Pipeline

| Giai đoạn | Nội dung |
|---|---|
| IMAGE_LOADING | Tìm kiếm và đọc ảnh đầu vào |
| ELBOW | Khảo sát Inertia với các giá trị K |
| SEGMENTATION | Phân đoạn ảnh với K = 3, 5, 8 |
| VISUALIZATION | Lưu dữ liệu thực nghiệm và hình ảnh |
| REPORT | Tạo báo cáo Markdown, HTML và PDF |

## 9. Kết quả đầu ra

### 9.1. Ảnh phân đoạn

Với mỗi ảnh đầu vào, hệ thống tạo kết quả tương ứng với K = 3, 5 và 8.

Ví dụ:

```text
image1_segmented_k3.png
image1_segmented_k5.png
image1_segmented_k8.png
```

Ngoài ra, hệ thống tạo ảnh so sánh ảnh gốc với các kết quả phân đoạn.

### 9.2. Kết quả Elbow Method

Lưu biểu đồ Elbow và dữ liệu Inertia cho từng ảnh.

Các trường dữ liệu gồm:

- image
- K
- inertia
- n_iter
- n_samples

### 9.3. Phân tích bảng màu

Mỗi cụm màu được mô tả bằng:

- Tọa độ màu Red, Green, Blue.
- Số lượng pixel thuộc cụm.
- Tỷ lệ pixel của cụm trong ảnh.

Kết quả giúp quan sát màu đại diện và mức độ phân bố màu sắc trong từng ảnh.

## 10. Đánh giá kết quả

- K nhỏ tạo ra ít màu đại diện hơn, giúp đơn giản hóa ảnh nhưng có thể làm mất các sắc thái màu nhỏ.
- K lớn giữ lại nhiều sắc thái màu hơn nhưng làm tăng số cụm màu.
- Elbow Method hỗ trợ quan sát mức giảm Inertia khi tăng K.
- Điểm gấp khúc có thể không rõ ràng, do đó cần kết hợp quan sát trực quan ảnh phân đoạn và bảng màu.

K-means phân đoạn theo độ tương đồng màu RGB, không trực tiếp nhận biết ý nghĩa đối tượng hoặc ranh giới ngữ nghĩa trong ảnh.

## 11. Tracking và báo cáo

Phần Additional sử dụng hệ thống tracking chung của Lab03 thông qua:

- `src/tracking.py`
- `src/figure_manager.py`

Mỗi lần chạy có Run_ID riêng và được quản lý theo pipeline `additional_image_segmentation`.

Báo cáo được tạo tự động sau khi pipeline hoàn thành:

```text
reports/
└── additional_image_segmentation/
    ├── image_segmentation_report.md
    ├── image_segmentation_report.html
    └── image_segmentation_report.pdf
```

Hình ảnh và dữ liệu thực nghiệm được lưu theo Run_ID trong:

```text
reports/figures/additional_image_segmentation/
```

## 12. Kết luận

Phần mở rộng Additional Image Segmentation áp dụng K-means tự cài đặt bằng NumPy vào bài toán phân đoạn ảnh dựa trên màu RGB.

Thông qua việc chuyển ảnh thành ma trận pixel, lấy mẫu dữ liệu, huấn luyện K-means và tái tạo ảnh, hệ thống có thể tạo ra các phiên bản ảnh với số lượng màu đại diện khác nhau.

Thực nghiệm giúp minh họa cách K-means được ứng dụng cho dữ liệu hình ảnh, đồng thời cho thấy ảnh hưởng của số cụm K đến mức độ đơn giản hóa và bảo toàn màu sắc.