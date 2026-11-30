# FishCBIR — Giao diện nhỏ gọn và tự học trọng số 3 loại

## 1. Cài đặt

Giải nén **các file bên trong ZIP, không tạo thư mục con** vào:

`D:\FISHCBIR\fish_step3`

Các file mới:
- `step4_gui_compact.py` — GUI compact, mặc định so sánh 2 chế độ; không có scrollbar.
- `step4_search_compact.py` — tìm Top 5 bằng 8 khoảng cách đã hiệu chuẩn, dùng lại vector đã lưu.
- `step4_learn_numeric_weights.py` — tự chọn tỷ lệ theo thước đo ảnh RGB + foreground mask IoU + Sobel edge cosine.
- `step4_learn_group_weights.py` — tự chọn tỷ lệ theo bảng chấm 0–3 từ `outputs/human_ratings.csv`.
- `RUN_FISHCBIR_COMPACT.bat` — nhấp đúp mở giao diện.

**Cần có sẵn** từ các bước trước:
- `step4_baseline.py`
- `step4_search_profiles.py`
- `profiles_step4.json`
- `fishcbir/features.py`, `data/fish.db` và `..\images.zip`
- `.venv` của project (Python, `numpy`, `opencv-python`, `scipy`, `scikit-image`; `optuna` nếu muốn dùng TPE)

**ZIP đã kèm sẵn tỷ lệ tự học theo chỉ số cho 14 truy vấn của bộ dữ liệu hiện tại** (`outputs\step4_weight_learning\group_weights_indices.json`) cùng bảng Grid Search và Optuna. Bạn có thể mở GUI và so sánh ngay; bấm nút tự học khi muốn tính lại trên máy của mình.

Các file mới **không xóa và không cập nhật** `data/fish.db`.

### Kiểm tra

```powershell
cd D:\FISHCBIR\fish_step3
..\.venv\Scripts\python.exe .\step4_gui_compact.py --check
```

### Mở GUI

```powershell
..\.venv\Scripts\python.exe .\step4_gui_compact.py
```

Hoặc nhấp đúp `RUN_FISHCBIR_COMPACT.bat`.

## 2. Chọn tự động tỷ lệ 3 nhóm

Baseline 671 chiều là 8 nhóm con có trọng số đều 12,5%. Gộp thành:
- **Màu sắc:** HSV Histogram, Color Moments, Spatial HSV => **37,5%**.
- **Hình dạng:** Geometry, Contour, Fourier => **37,5%**.
- **Kết cấu:** GLCM, LBP => **25%**.

Sau tối ưu, tổng tỷ trọng 3 nhóm vẫn bằng 100%; các nhóm con trong từng loại chia đều. **Vector vẫn 671 chiều**, chỉ thay trọng số kết hợp khoảng cách.

### Cách A: theo chỉ số tự động (không cần con người chấm)

Trong GUI, chọn `Theo chỉ số` cạnh nút `TỰ HỌC TỶ LỆ`, rồi bấm nút đó.

Hoặc chạy:

```powershell
..\.venv\Scripts\python.exe .\step4_learn_numeric_weights.py --zip ..\images.zip --trials 60
```

Nhãn kỹ thuật ở đây là chỉ số tổng hợp **1/3 RGB sau căn chỉnh cá + 1/3 IoU mask + 1/3 cosine cạnh Sobel**. Nó có thể được tính lặp lại, **nhưng KHÔNG phải chân lý khách quan về việc hai con cá giống thị giác**. Thử 14 ảnh trong gallery, loại chính ảnh truy vấn.

Lưu tại `outputs\step4_weight_learning\group_weights_indices.json`.

### Cách B: theo điểm người chấm (0–3)

Trong GUI chọn `Theo người`, bấm `TỰ HỌC TỶ LỆ`.

Hoặc chạy:

```powershell
..\.venv\Scripts\python.exe .\step4_learn_group_weights.py --trials 60 --annotator judge01
```

Cần ít nhất 9 ảnh truy vấn gallery, mỗi ảnh được chấm ít nhất 5 ứng viên. Chỉ dùng ứng viên đã chấm; **unjudged không được tính là không liên quan**.

Lưu tại `outputs\step4_weight_learning\group_weights_optimized.json`.

Nếu không cài Optuna, hai script tự động dùng Grid Search; bạn có thể cài:

```powershell
..\.venv\Scripts\python.exe -m pip install optuna
```

Hoặc thêm `--trials 0` để dùng Grid Search thuần túy.

## 3. Cách thuật toán chọn tỷ lệ

- Grid Search các tỷ lệ có mỗi loại ít nhất 10%, bước 5%.
- Optuna TPE thử tỷ lệ liên tục (nếu cài và `--trials > 0`).
- Chia truy vấn thành train/validation/test bằng seed cố định 2026.
- Xếp hạng theo train để tạo shortlist, chọn trên validation, chỉ báo cáo test.
- Giữ nguyên tỷ lệ gốc khi validation chưa cải thiện ít nhất 0,01.
- Ảnh test đã được dùng trong các vòng trước của đồ án, nên **không thể coi đây là test hoàn toàn mới**.

Không có một tỷ lệ "tốt nhất" tuyệt đối cho mọi dataset, mọi truy vấn hay mọi quan niệm tương đồng. Điểm tham chiếu kỹ thuật có thể ưu ái một loại đặc trưng; nhìn thấy kết quả 671 tốt hơn qua các lần thử là lý do hợp lý để giữ 671 làm đối chứng.

## 4. Dùng GUI

1. Nhập mã 4 chữ số như `0334`, hoặc chọn ảnh từ máy.
2. Chọn chế độ so sánh (671 gốc vs 671 tự học chỉ số, 671 tự học người, 587, hoặc 259).
3. Bấm `TÌM TOP 5`.
4. Hai cột Top 5 gồm **thumbnail nhỏ**, ID và khoảng cách D. **Không cần cuộn chuột** ở độ phân giải thông dụng; có thể giảm/tăng kích thước cửa sổ và thumbnail sẽ tự giảm theo chiều cao.
5. Bấm vào thumbnail để mở ảnh lớn 800×400 khi cần kiểm tra chi tiết.

Lưu bảng CSV / JSON tại `outputs\step4_compact\`. Bản GUI compact không xuất collage PNG lớn mỗi lần; tiết kiệm thời gian và tránh cuộn.

**Lưu ý:** D của hai chế độ khác nhau không dùng để so trực tiếp; hãy so hạng và các chỉ số đánh giá.

## 5. Chạy bằng dòng lệnh

```powershell
# So baseline với cấu hình 587
..\.venv\Scripts\python.exe .\step4_search_compact.py --query-id 0334 --compare visual --zip ..\images.zip

# So baseline với trọng số tự học từ chỉ số (sau bước 2A)
..\.venv\Scripts\python.exe .\step4_search_compact.py --query-id 0334 --compare indices --zip ..\images.zip

# So baseline với trọng số tự học từ người (sau bước 2B)
..\.venv\Scripts\python.exe .\step4_search_compact.py --query-id 0334 --compare human --zip ..\images.zip
```

Các dòng lệnh có thể xuất collage PNG để lưu hồ sơ; GUI gọi `--no-png` và hiển thị trực tiếp thumbnail.

## 6. Ràng buộc và khuyến nghị

- Tỷ lệ tối ưu chỉ áp dụng cho **671 chiều mặc định**. Không ghi đè `587` hay `259` và không trích xuất vector mới.
- Chế độ theo chỉ số dựa trên một thước đo do ta thiết kế; chưa có bộ đánh giá chuẩn độc lập cho tương đồng ngoại hình cá.
- Với 14 truy vấn cũ, thay đổi trọng số rất dễ quá khớp; hãy xem tỷ lệ được học là **ứng viên thử nghiệm**.
- Khi có ảnh mới, nên đánh giá trên truy vấn ngoài gallery và giữ nguyên các tập test để so sánh công bằng.
