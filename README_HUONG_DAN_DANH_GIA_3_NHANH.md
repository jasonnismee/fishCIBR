# FishCBIR — tối ưu 255 tổ hợp, Optuna và 3 hệ đánh giá

## Mục đích

Bộ bổ sung này **không sửa** `data/fish.db`, `outputs/step3_tuning/tuning_features.db`, dữ liệu chấm điểm hay các script bước 3 cũ. Mã nguồn nhập trực tiếp cấu hình và vector của 25 biến thể mà bạn đã trích xuất.

**Chúng ta lưu kết quả ở ba thư mục khác nhau**, không trộn lẫn các thang đo:

| Nhánh | Dữ liệu đầu vào | Cách đánh giá | Chỉ số | Thư mục đầu ra |
|---|---|---|---|---|
| 1 — Người đánh giá | `outputs/human_ratings.csv`, tùy chọn `outputs/pairwise_preferences.csv` | Top 5 trên tập ứng viên **được chấm** | Human NDCG@5, Precision@5, Human Mean, Pairwise | `outputs/step4_optimization/human/` |
| 2 — Chỉ số ảnh | `images.zip`, 1.000 ảnh từ `fish.db` | Loại chính ảnh truy vấn. Chấm **999 ảnh còn lại** bằng độ giống RGB (trên vùng cá), Mask IoU và độ giống Sobel-edge; chuẩn tham chiếu bằng trung bình 3 chỉ số | Index NDCG@5, Top5 Overlap, Mean Index@5 và 3 chỉ số thành phần | `outputs/step4_optimization/image_indices/` |
| 3 — Độ bền truy hồi | `images.zip`, 1.000 ảnh từ `fish.db` | Tạo bản ảnh đã sửa sáng/tăng mờ/nén JPEG, biết chính xác ảnh gốc; truy tìm ảnh gốc trong 1.000 ảnh | Hit@1, Recall@5, MRR, hạng ảnh gốc | `outputs/step4_optimization/numeric/` |

**Quan trọng:** Chỉ số ảnh ở nhánh 2 là *proxy* tự động do ta định nghĩa, không phải chân lý khách quan về sự giống nhau. Nhánh 3 chỉ đo khả năng tìm lại **cùng một ảnh**, không phải tìm những con cá khác trông giống nhau. Cả 3 nhánh đều dùng những ảnh thuộc gallery nên hiện vẫn là khảo sát nội bộ, chưa phải kiểm định truy vấn độc lập.

## 1. Giải nén đúng chỗ trên Windows

File ZIP này **không có một lớp `fish_step3/` bên trong**. Giải nén toàn bộ file ZIP vào đúng:

`D:\FISHCBIR\fish_step3`

Sau đó phải có:

```text
D:\FISHCBIR\
  images.zip
  .venv\
  fish_step3\
    fishcbir\
    data\fish.db
    step3_tuning.py
    step3_tuning_evaluate.py
    step4_check_setup.py
    step4_dual_common.py
    step4_optimize_human.py
    step4_optimize_image_indices.py
    step4_optimize_numeric.py
    step4_combine_reports.py
    outputs\step3_tuning\tuning_features.db
    outputs\human_ratings.csv
    outputs\step4_optimization\
      image_indices\      (đã kèm kết quả tham khảo, 14 ảnh)
      numeric\            (đã kèm kết quả tham khảo, 14 ảnh)
```

Tại PowerShell:

```powershell
cd D:\FISHCBIR\fish_step3
Test-Path .\step4_optimize_human.py
Test-Path .\outputs\step3_tuning\tuning_features.db
Test-Path .\outputs\human_ratings.csv
```

Mong đợi: cả ba `True`.

Bạn có thể kiểm tra toàn bộ môi trường bằng:

```powershell
..\.venv\Scripts\python.exe .\step4_check_setup.py
```

Nếu thiếu Optuna:

```powershell
..\.venv\Scripts\python.exe -m pip install optuna
```

Hoặc chạy `--trials 0` để bỏ Optuna và vẫn chạy được exhaustive 255 subset.

## 2. NHÁNH 1 — Kết quả theo đánh giá thị giác của bạn

```powershell
..\.venv\Scripts\python.exe .\step4_optimize_human.py --trials 60
```

Khi chạy, chương trình dùng **điểm 0–3 thực tế** của bạn ở 14 ảnh; nếu chưa đủ 6 truy vấn có >=5 ứng viên được chấm thì nó sẽ dừng, không tự bịa điểm. Nếu chỉ có A/B ở `0334`, cột Pairwise vẫn chỉ là chỉ số phụ, không dùng làm mục tiêu học để tránh lệch về một ảnh.

- Exhaustive Search: thử đủ 255 tập con khác rỗng của 8 nhóm, đều trọng số giữa các nhóm đang bật; các nhóm tắt có trọng số 0.
- Optuna TPE: khảo sát đồng thời một trong 25 biến thể của các nhóm, bật/tắt nhóm và trọng số liên tục; tổng trọng số các nhóm bật bằng 1.
- Có baseline 671 chiều và candidate 883 chiều làm đối chứng.
- Chia **theo mã truy vấn** train/validation/test với seed mặc định 2026 (14 truy vấn → 8/3/3). Chọn mô hình trên train và validation; tập test chỉ dùng để báo cáo sau chọn.

Các file được lưu:

- `human/exhaustive_255.csv` — 255 tổ hợp và điểm train.
- `human/optuna_trials.csv` — từng thử nghiệm Optuna.
- `human/selected_models.json` — tên biến thể, trọng số và số chiều chính xác.
- `human/comparison_by_split.csv` — so sánh baseline/883/exhaustive/Optuna trên train, validation và test.
- `human/per_query.csv` — chỉ số theo từng truy vấn, có tên split.
- `human/quality_notes.json` — cảnh báo giới hạn khoa học.

## 3. NHÁNH 2 — Bản chỉ số ảnh kỹ thuật (không cần người chấm)

14 mã ảnh khớp nhóm bạn đã chấm:

```powershell
$ids = '0000,0187,0917,0334,0042,0106,0248,0372,0481,0573,0634,0742,0851,0964'
..\.venv\Scripts\python.exe .\step4_optimize_image_indices.py --ids $ids --trials 60
```

Nhánh này chấm điểm màu, đường bao và cạnh bằng phép toán trên ảnh chuẩn hóa, không đọc `human_ratings.csv`. Điểm tham chiếu gồm:

- `S_RGB`: 1 − sai khác màu RGB trung bình trên **hợp hai mask** (không để nền trắng lấn át).
- `S_shape`: IoU của hai mask sau khi crop, giữ tỷ lệ và đưa vào cùng khung hình.
- `S_edge`: cosine của bản đồ độ lớn gradient Sobel.
- `S_index = (S_RGB + S_shape + S_edge)/3`.

Hệ thống so sánh Top5 của CBIR với Top5 tốt nhất theo `S_index` trên 999 ảnh còn lại. Mục tiêu tối ưu = `0.5 × NDCG@5_index + 0.5 × Overlap@5`; gain cho NDCG được đặt thành `S_index^4` để tăng khả năng phân biệt. Cách chọn thước đo và số mũ này có tính thiết kế, **không mang tính khách quan tuyệt đối**.

Kết quả: `image_indices/comparison_by_split.csv`, `image_indices/exhaustive_255.csv`, `image_indices/optuna_trials.csv`, `image_indices/per_query.csv`, `image_indices/selected_models.json`.

**Đã kèm kết quả thực nghiệm thực tế** của nhánh 2 trên đúng 14 mã ảnh và full gallery 1.000 ảnh (Optuna 60 trials, seed 2026), nên bạn có thể đọc kết quả ngay cả trước khi chạy lại.

## 4. NHÁNH 3 — Chỉ số độ bền kỹ thuật

```powershell
$ids = '0000,0187,0917,0334,0042,0106,0248,0372,0481,0573,0634,0742,0851,0964'
..\.venv\Scripts\python.exe .\step4_optimize_numeric.py --ids $ids --augmentations darken,blur,jpeg --trials 60
```

Sẽ sinh 42 ảnh truy vấn (14 ảnh × 3 biến đổi); **ảnh gốc vẫn nằm trong gallery** và được xem là một match chắc chắn. Chỉ số Hit@1, Recall@5, MRR tính trên tất cả 1.000 ảnh. Các biến đổi tương đối nhẹ nên phép thử có thể ưu ái những đặc trưng ít đổi khi chỉnh ảnh. Không suy diễn điểm này thành khả năng tìm **cá khác nhưng giống**.

Kết quả: `numeric/comparison_by_split.csv`, `numeric/exhaustive_255.csv`, `numeric/optuna_trials.csv`, `numeric/per_probe.csv`, `numeric/selected_models.json`, `numeric/augmentation_example.png`.

**Đã kèm kết quả thực nghiệm thực tế** nhánh 3 trên 14 ảnh (Optuna 60 trials). File cache hàng chục MB không được đóng gói; nếu chạy lại thì chương trình tính lại và lưu cache trong thư mục kết quả của máy bạn.

## 5. Gộp ba **bảng riêng**, không trộn thang đo

```powershell
..\.venv\Scripts\python.exe .\step4_combine_reports.py
```

Mở các file:

```powershell
explorer .\outputs\step4_optimization
Import-Csv .\outputs\step4_optimization\SO_SANH_BA_HE_QUY_CHIEU.csv | Format-Table -AutoSize
```

Báo cáo tổng hợp:

- `outputs/step4_optimization/SO_SANH_BA_HE_QUY_CHIEU.csv`
- `outputs/step4_optimization/SO_SANH_BA_HE_QUY_CHIEU.md`

Ba nhóm chỉ số được giữ thành các phần riêng, **không tính trung bình chéo** để tìm ra một mô hình toàn cục giả tạo.

## 6. Giới hạn và quy tắc lựa chọn

- Điểm của người chấm phù hợp nhất với mục tiêu tìm ảnh cá giống bằng mắt, nhưng chịu ảnh hưởng từ người đánh giá và tập ứng viên được chấm.
- Điểm chỉ số ảnh kỹ thuật có thể tái lập và không cần người, nhưng phụ thuộc cách định nghĩa màu/shape/edge, vốn có thể ưu ái các descriptor tương ứng.
- Điểm độ bền là bằng chứng về tính ổn định khi ảnh bị chỉnh nhẹ, không phản ánh độ giống giữa hai con cá khác nhau.
- Chỉ chọn cấu hình cuối sau khi đánh giá thêm ảnh truy vấn **ngoài gallery**, trên tập test chưa được dùng để chọn cấu hình; hiện tại chỉ công bố kết quả khảo sát nội bộ.
- Tất cả lần chạy cùng `seed` có cách chia train/val/test có thể tái lập. Các phương pháp được so sánh trên **cùng các truy vấn** trong từng nhánh.

