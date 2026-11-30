# FishCBIR — Tích hợp 3 chế độ truy hồi Top 5 (bước tiếp theo)

Hai file cần đặt trực tiếp vào **`D:\FISHCBIR\fish_step3\`**:

- `step4_search_profiles.py` — chương trình chạy và lưu Top 5, CSV, JSON, ảnh ghép
- `profiles_step4.json` — 3 cấu hình đã chọn trong nghiên cứu

**Không ghi đè** `step4_baseline.py`, `fish.db`, hoặc dữ liệu đánh giá. Cần `step4_baseline.py`, thư mục `fishcbir`, `data/fish.db`, và `images.zip` đã có của project. Không cần Optuna hay `tuning_features.db` cho ba chế độ này, vì chúng chỉ dùng các biến thể đặc trưng mặc định từ CSDL gốc.

## Kiểm tra ban đầu

Mở PowerShell trong `D:\FISHCBIR\fish_step3`:

```powershell
Test-Path .\step4_baseline.py
Test-Path .\step4_search_profiles.py
Test-Path .\profiles_step4.json
Test-Path .\data\fish.db
Test-Path ..\images.zip
```

Nếu tất cả là `True`:

```powershell
..\.venv\Scripts\python.exe .\step4_search_profiles.py --query-id 0334 --zip ..\images.zip
explorer .\outputs\step4_profiles
```

Mặc định xuất 2 chế độ **visual_587** và **indices_671**. Để thêm chế độ kiểm định độ bền **robust_259**:

```powershell
..\.venv\Scripts\python.exe .\step4_search_profiles.py --query-id 0334 --zip ..\images.zip --modes all
```

Để thử truy vấn ảnh mới nằm ngoài CSDL (sau này):

```powershell
..\.venv\Scripts\python.exe .\step4_search_profiles.py --query-image ..\query_images\fish01.png --zip ..\images.zip
```

## Kết quả đầu ra

Trong `outputs\step4_profiles\`, mỗi truy vấn có:

- `0334_visual_587_top5.png` — Top 5 theo đánh giá con người, 587 chiều
- `0334_indices_671_top5.png` — Top 5 baseline chỉ số ảnh, 671 chiều
- `0334_robust_259_top5.png` — Top 5 độ bền, 259 chiều (nếu `--modes all`)
- `0334_profiles_side_by_side.png` — ảnh ghép để so sánh trực quan
- `0334_profiles_top5_combined.csv` — thứ hạng, ảnh, khoảng cách của mỗi chế độ
- `0334_profile_comparison.json` — thông số, trọng số, mức trùng Top 5, lưu ý phương pháp

**Quan trọng:** Khoảng cách của hai chế độ **không được so trực tiếp với nhau**, do số và trọng số nhóm khác nhau. Phải so thứ hạng/ảnh truy hồi; không gọi khoảng cách thành phần trăm giống nhau.

## Cấu hình được giữ

| Chế độ | Đặc trưng | Trọng số | Tổng chiều |
|---|---|---|---|
| visual_587 | GLCM40, Geometry3, Contour64, HSV192, Spatial288 | 1/5 mỗi nhóm | 587 |
| indices_671 | 8 nhóm gốc | 1/8 mỗi nhóm | 671 |
| robust_259 | Geometry3, Contour64, HSV192 | 1/3 mỗi nhóm | 259 |

**Giới hạn:** 587 chiều là cấu hình dẫn đầu thử nghiệm nội bộ với 14 truy vấn lấy từ gallery. Không coi đó là cấu hình tối ưu đã chứng minh với ảnh cá mới; 259 chiều chỉ phục vụ kiểm định ảnh gốc sau biến đổi.

## GitHub

Sau khi kiểm tra:

```powershell
git add step4_search_profiles.py profiles_step4.json
git commit -m "Add selectable retrieval profiles for FishCBIR"
git push
```
