# FishCBIR — So sánh ba hệ quy chiếu đánh giá

Báo cáo này tổng hợp **test partition** của các thí nghiệm, không dùng test để chọn mô hình.
Ba hệ điểm **không có cùng ground truth**, vì vậy không tính trung bình hoặc xếp hạng chung giữa chúng.

## 1. Theo người chấm (0–3 / A-B)

| Chỉ số | Baseline 671 | Candidate 883 | Exhaustive 255 | Optuna TPE |
|---|---:|---:|---:|---:|
| NDCG@5 trên ứng viên đã chấm | 0.7179 | 0.7179 | 0.7378 | 0.6792 |
| Precision@5 (điểm >=2) | 0.6667 | 0.6667 | 0.8000 | 0.7333 |
| Pairwise accuracy | — | — | — | — |

**Giới hạn:** Các ứng viên chưa được chấm không được coi là không liên quan.

## 2. Theo chỉ số ảnh kỹ thuật

| Chỉ số | Baseline 671 | Candidate 883 | Exhaustive 255 | Optuna TPE |
|---|---:|---:|---:|---:|
| NDCG@5 theo chỉ số ảnh | 0.7936 | 0.7932 | 0.7842 | 0.7744 |
| Trùng Top5 chỉ số ảnh | 0.3333 | 0.3333 | 0.2667 | 0.2000 |
| Điểm chỉ số ảnh Top5 | 0.6976 | 0.6976 | 0.7058 | 0.6996 |

**Giới hạn:** Các chỉ số RGB, mask IoU, cạnh là thước đo tự chọn, không có chân lý khách quan về thị giác.

## 3. Theo độ bền trước biến đổi

| Chỉ số | Baseline 671 | Candidate 883 | Exhaustive 255 | Optuna TPE |
|---|---:|---:|---:|---:|
| Hit@1 tìm lại ảnh gốc | 0.7778 | 0.7778 | 1.0000 | 1.0000 |
| Recall@5 tìm lại ảnh gốc | 0.7778 | 0.7778 | 1.0000 | 1.0000 |
| MRR tìm lại ảnh gốc | 0.7804 | 0.7809 | 1.0000 | 1.0000 |

**Giới hạn:** Tìm lại đúng ảnh cá sau chỉnh sửa ảnh không bảo đảm tìm đúng cá khác nhưng trông giống.

## Kết luận phương pháp

- Chỉ chọn cấu hình cho mục tiêu **thị giác con người** dựa trên đánh giá của người ở các truy vấn độc lập.
- Dùng chỉ số ảnh tự động làm **phép kiểm chéo/đối chứng**, không thay thế Ground Truth.
- Dùng phép thử truy hồi ảnh gốc biến đổi để kiểm định **độ bền kỹ thuật**.
- Nếu hai nhánh chọn cấu hình khác nhau, ghi nhận xung đột thay vì ép chúng thành một điểm chung.
- Hiện ảnh truy vấn đều nằm trong gallery; kết quả này vẫn chỉ có giá trị khảo sát nội bộ.
