# FishCBIR — GUI Spatial GLCM

Add-on dành cho commit 292ee9bf8a62bb0e868d76a0aaffe3ed2a98e0c4. Giải nén toàn bộ file vào thư mục có `step4_baseline.py`, `step4_gui_compact.py`, `fishcbir/`, `data/fish.db`. Không ghi đè file cũ. Dataset phải là `images.zip` gốc, trong thư mục project hoặc thư mục cha. Git LFS cần tải đủ dữ liệu thực, không phải pointer.

## Chạy Windows PowerShell

```powershell
cd D:\FISHCBIR\fish_step3
# Nếu chưa kích hoạt venv cũ (đặt tại D:\FISHCBIR):
..\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pillow
python .\step4_spatial_glcm_gui.py --check
python .\step4_spatial_glcm_gui.py
```

Nếu chưa có venv ở thư mục cha, chạy `py -3.12 -m venv .venv`, `Set-ExecutionPolicy -Scope Process Bypass`, `.\.venv\Scripts\Activate.ps1` trong thư mục project trước khi cài thư viện. Có thể chạy `RUN_SPATIAL_GLCM_GUI.bat` nếu venv đã tồn tại và đã cài thư viện.

## Sử dụng

- Nhập ID (0000–0999) hoặc chọn ảnh ngoài. Nút Dùng ID bỏ lựa chọn file ngoài.
- Chọn 2x1 / 3x1 / 3x2 / 4x2 (cột x hàng). Mặc định 3x2.
- combined: đầy đủ 8 nhóm, chỉ thay GLCM. glcm: chỉ riêng GLCM để đối chứng.
- TÌM TOP 5: hiển thị query, mask, 5 ảnh Global và 5 ảnh chia vùng. Bấm thumbnail để xem lớn.
- Ngưỡng 245 mặc định cho ảnh ngoài, có thể sửa; ảnh nội bộ dùng ngưỡng 250 và vector cũ. Kiểm tra mask trước khi đánh giá. Hệ thống không tự đảo hướng cá; giả định nền sáng và cá quay đầu trái.
- D thấp hơn tốt hơn trong cùng cấu hình, không so D giữa hai cấu hình. CSV có đóng góp màu sắc, hình dạng, kết cấu (tổng bằng D trong combined). Kết quả tự lưu vào `outputs/spatial_glcm_gui/`.

## CLI kiểm thử

```powershell
python .\step4_spatial_glcm_gui.py --query-id 0334 --grid 3x2
python .\step4_spatial_glcm_gui.py --query-image .\spatial_glcm_test_fish.jpg --grid 3x2 --threshold 245
```

## Phương pháp

32 mức xám, d=1,2, 4 hướng, 5 thuộc tính. Chia bounding box theo lưới; cặp pixel phải cùng nằm trong mask và vùng. Vùng/offset có dưới 16 cặp dùng GLCM toàn cục cùng offset. Vector được nối theo thứ tự hàng rồi cột. Không trích xuất lại 7 nhóm còn lại. Mỗi nhóm trong 8 nhóm vẫn chiếm 1/8 sau hiệu chuẩn khoảng cách theo trung vị. GLCM chuẩn hóa theo std và RMS trên chiều, không tăng trọng số do tăng chiều. 671/711/751/871/951 chiều. Cache NPZ đi kèm gồm 1.000 vector mỗi cấu hình, đã tính từ bộ ảnh thật, không phải dữ liệu giả. Manifest kiểm tra metadata gallery, SHA-256 ZIP, hash mã nguồn feature/preprocess và GLCM global. Nếu dataset/mã nguồn thay đổi phải tạo lại cache, không được bỏ kiểm tra để ép chạy. Không sửa SQLite hoặc GUI cũ.

## Kiểm thử đã thực hiện

- So sánh file nguồn với Git blob hash của commit 292ee9bf; ZIP và SQLite khớp LFS SHA-256.
- CLI: ID 0334 (global/4x2); ảnh ngoài đi kèm (global/3x2), kết quả khớp thử nghiệm trước.
- GUI: bấm nút tìm kiếm và hiển thị ảnh trên môi trường Linux với Xvfb. Chưa chạy trực tiếp trên máy Windows của người dùng.
- Cấu hình mặc định 3x2 là lựa chọn thử nghiệm, chưa chứng minh tối ưu trên tập ảnh ngoài độc lập.
