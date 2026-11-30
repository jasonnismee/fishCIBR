# FishCBIR — Giao diện tìm kiếm ảnh cá (Tkinter)

## Cài đặt đúng thư mục

Giải nén **3 file trong ZIP** vào thư mục hiện có:

`D:\FISHCBIR\fish_step3\`

Cấu trúc sau khi chép:

```text
D:\FISHCBIR\
|-- images.zip
|-- .venv\Scripts\python.exe
`-- fish_step3\
    |-- RUN_FISHCBIR_GUI.bat        (mới)
    |-- step4_gui.py               (mới)
    |-- README_GUI_FISHCBIR.md     (mới)
    |-- step4_search_profiles.py   (đã có từ bước trước)
    |-- profiles_step4.json        (đã có từ bước trước)
    |-- step4_baseline.py
    |-- fishcbir\
    |-- data\fish.db
    `-- outputs\
```

Không cần ghi đè `.db`, không cần chạy trích xuất lại 1.000 ảnh. Công cụ không ghi đè các file mã nguồn hoặc database có sẵn.

## Khởi động

**Cách dễ nhất:** nhấp đúp `RUN_FISHCBIR_GUI.bat`.

Hoặc mở PowerShell:

```powershell
cd D:\FISHCBIR\fish_step3
..\.venv\Scripts\python.exe .\step4_gui.py --check
..\.venv\Scripts\python.exe .\step4_gui.py
```

Nếu `--check` báo thiếu file thì đặt file tương ứng đúng đường dẫn trước khi chạy.

## Sử dụng

1. Chọn `Ảnh đã lưu (ID)` và nhập mã gồm 4 chữ số, ví dụ `0334`, hoặc nhấn `Chọn ảnh…` để truy vấn từ file trên máy.
2. Chọn `So sánh 587 & 671` hoặc `Cả 3 chế độ (thêm 259)`.
3. Nhấn **TÌM KIẾM TOP 5**. Chương trình tính khoảng cách trong tiến trình riêng, nên giao diện không bị đơ.
4. Quan sát Top 5 của từng chế độ. Mỗi kết quả có mã ảnh và khoảng cách D, D thấp hơn chỉ có nghĩa gần hơn **trong chính chế độ đó**.
5. Nhấn `Mở thư mục kết quả` nếu muốn lấy ảnh PNG, CSV và JSON.

Kết quả lưu trong `outputs\step4_gui\`, ví dụ:

- `0334_visual_587_top5.png`
- `0334_indices_671_top5.png`
- `0334_profiles_side_by_side.png`
- `0334_profiles_top5_combined.csv`
- `0334_profile_comparison.json`

Nếu chọn ba chế độ sẽ có thêm `0334_robust_259_top5.png`.

## Các chế độ

- **587 chiều — thị giác con người:** năm nhóm GLCM 40, Geometry 3, Contour 64, HSV 192, Spatial HSV 288, trọng số đều 0,2; được lựa chọn trên một tập nhỏ ảnh trong gallery.
- **671 chiều — chỉ số ảnh / baseline:** đầy đủ tám nhóm, trọng số đều 0,125; làm đối chứng.
- **259 chiều — độ bền:** Geometry 3, Contour 64, HSV 192, trọng số mỗi nhóm 1/3; chủ yếu thử tìm lại chính ảnh gốc khi ảnh bị biến đổi, **không phải đánh giá độ giống các con cá khác nhau**.

Lưu ý: 14 truy vấn nội bộ chưa đủ chứng minh bộ 587 chiều tối ưu trên ảnh mới. Ảnh mới nên có cá nhìn ngang với nền trắng, tương tự bộ dữ liệu. Không được so sánh trực tiếp khoảng cách D giữa hai chế độ.

## GitHub (sau khi chạy thử)

```powershell
git add step4_gui.py RUN_FISHCBIR_GUI.bat README_GUI_FISHCBIR.md
git commit -m "Add desktop GUI for three FishCBIR retrieval profiles"
git push
```
