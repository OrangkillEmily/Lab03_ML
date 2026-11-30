# Lab03 - Evaluation Summary

## 1. Model Results

Mô hình Customer Segmentation sử dụng K-means với 3 đặc trưng và 6 cụm.

| Metric | Value |
|---|---:|
| n_samples | 15079 |
| n_features | 3 |
| n_clusters | 6 |
| inertia | 14903.291482110133 |
| silhouette_sample | 0.2850621421447773 |
| calinski_harabasz | 6135.825619984679 |
| davies_bouldin | 0.9565635548402845 |
| iterations | 88 |
| converged | True |
| stop_reason | centroid_shift <= tol |

Mô hình hội tụ sau 88 vòng lặp với điều kiện dừng `centroid_shift <= tol`.

## 2. Cluster Sizes

Số lượng khách hàng trong từng cụm:

| Cluster | Customer Count |
|---|---:|
| 0 | 2617 |
| 1 | 2485 |
| 2 | 2471 |
| 3 | 2367 |
| 4 | 2644 |
| 5 | 2495 |
| **Total** | **15079** |

Các cụm có kích thước tương đối cân bằng, dao động từ 2367 đến 2644 khách hàng.

## 3. Cluster Profiles

Bảng thống kê đặc điểm của từng cụm:

| Cluster | Age Mean | Age Median | Annual Income Mean | Annual Income Median | Spending Score Mean | Spending Score Median | Female (%) | Male (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 34.05 | 33.0 | 59563.63 | 56878.0 | 40.78 | 41.0 | 49.33 | 50.67 |
| 1 | 35.65 | 35.0 | 141295.63 | 142719.0 | 78.30 | 79.0 | 49.26 | 50.74 |
| 2 | 72.86 | 74.0 | 78976.24 | 78309.0 | 22.91 | 22.0 | 49.78 | 50.22 |
| 3 | 41.27 | 41.0 | 156024.63 | 158396.0 | 22.83 | 22.0 | 51.16 | 48.84 |
| 4 | 74.57 | 75.0 | 159837.30 | 161532.0 | 58.99 | 59.0 | 48.71 | 51.29 |
| 5 | 65.96 | 66.0 | 64426.78 | 62751.0 | 78.14 | 79.0 | 49.70 | 50.30 |

### 3.1. Cluster Interpretation

- **Cluster 0:** Khách hàng tương đối trẻ, thu nhập trung bình và điểm chi tiêu ở mức trung bình.
- **Cluster 1:** Khách hàng trẻ, thu nhập cao và điểm chi tiêu cao.
- **Cluster 2:** Khách hàng lớn tuổi, thu nhập trung bình và điểm chi tiêu thấp.
- **Cluster 3:** Khách hàng ở độ tuổi trung niên, thu nhập cao nhưng điểm chi tiêu thấp.
- **Cluster 4:** Khách hàng lớn tuổi, thu nhập cao và điểm chi tiêu ở mức trung bình khá.
- **Cluster 5:** Khách hàng lớn tuổi, thu nhập trung bình thấp nhưng điểm chi tiêu cao.

Tỷ lệ nam và nữ trong các cụm tương đối đồng đều.

## 4. Interpretation Notes

- Silhouette càng cao thường thể hiện cụm càng tách biệt.
- Davies-Bouldin càng thấp thường càng tốt.
- Calinski-Harabasz càng cao thường càng tốt.
- Inertia giảm khi số cụm tăng, cần kết hợp Elbow để chọn K.
- Cần xem thêm kích thước và hồ sơ từng cụm.

## 5. Model Selection Rationale

Mô hình chính sử dụng K = 6 với ba đặc trưng Age, Annual Income và Spending Score.

Trong phạm vi thử nghiệm K = 2..8, K = 6 đạt Silhouette Score cao nhất là 0.2843. Mô hình tạo ra 6 cụm có kích thước tương đối cân bằng, hỗ trợ phân tích khách hàng theo cả độ tuổi, thu nhập và hành vi chi tiêu.

Trong các thí nghiệm mở rộng:

| Feature Space | K | Silhouette Score |
|---|---:|---:|
| 2D Core | 4 | 0.3955 |
| 3D Ratio | 3 | 0.3973 |

Mặc dù hai cấu hình trên có Silhouette cao hơn, chúng sử dụng không gian đặc trưng khác với mô hình chính. Vì vậy, không thể chỉ dựa vào Silhouette để kết luận mô hình nào tốt hơn trong mọi mục tiêu phân tích.

K = 6 được giữ làm mô hình chính nhằm bảo toàn thông tin về tuổi khách hàng. Các cấu hình 2D Core và 3D Ratio được xem là những phương án thay thế trong phân tích mở rộng.

## 6. Overall Evaluation

Mô hình K-means với K = 6 đã hội tụ sau 88 vòng lặp và phân chia 15079 khách hàng thành sáu cụm có kích thước tương đối cân bằng.

Các cụm thể hiện sự khác biệt về độ tuổi, thu nhập và mức độ chi tiêu. Việc kết hợp ba đặc trưng giúp phân tích khách hàng theo nhiều khía cạnh thay vì chỉ dựa trên thu nhập hoặc điểm chi tiêu.

K = 6 được giữ làm mô hình chính cho bài toán Customer Segmentation. Các cấu hình mở rộng được sử dụng để khảo sát thêm ảnh hưởng của không gian đặc trưng đến chất lượng phân cụm.