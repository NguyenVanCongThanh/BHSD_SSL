# Danh mục Hạng mục Còn Cần Kiểm chứng (Backlog)

Cập nhật ngày **09/12/2026**. Danh sách tách bạch rõ các hạng mục đã hoàn tất cho khung thực nghiệm Giai đoạn 1 và các giới hạn mở cần xử lý trước hoặc trong Giai đoạn 2 (Đồ án Tốt nghiệp).

## Đã hoàn tất & khóa chuẩn (Giai đoạn 1)

- Chốt tiêu chí chọn checkpoint `macro_positive_dice` cho toàn bộ cấu hình đa lớp 5 phân loại (`bhsd_supervised_vnet5_plus_mc`, `bhsd_mt_vnet5_plus_mc`, `bhsd_bcp_vnet5_plus_mc`), loại bỏ thiên lệch `Dice=1.0` trên lớp rỗng.
- Đồng bộ toàn bộ 8 preset YAML chính thức (`fsl_aligned`, `mc_vnet5_plus`, `unet3d_binary`, `unetr`) cùng hỗ trợ build/push/resume trên Kaggle cho `bcp`, `cps`, `uamt`, `supervised_unetr`.
- Xác minh trùng khớp tiền xử lý cắt hộp sọ Option 1 với nnU-Net v2 và mô phỏng Monte Carlo chọn `p_fg=0.5`, tắt lật trục Z (`aug_mirror_z=false`).

## Hạng mục còn mở (Cần hoàn tất cho Official Benchmark & Giai đoạn 2)

| Ưu tiên | Công việc | Bằng chứng để đóng |
|---|---|---|
| **P0 (GĐ1)** | Chạy trọn 3 đợt Official Runs đồng chuẩn (13 run mới/chạy lại trong [Benchmark Protocol](guides/benchmark-protocol.md)) | Đủ log W&B `15k` bước trên `bhsd-fold0-optimal`, thay thế các run lệch lưới 5mm / dừng sớm `5k*` / lệch backbone |
| **P0 (GĐ1)** | Đo Peak VRAM (GB) và độ trễ suy luận trên 1 GPU T4 (`s/ca CT`) cho bảng độ phức tạp | Bổ sung vào bảng chi phí tính toán thay cho độ trễ CPU 2 luồng |
| **P1 (GĐ2)** | Tái sinh bộ **HDF5 v2** đủ 5 folds kèm siêu dữ liệu `orig_spacing`/`bbox_used` và kích hoạt chấm `--eval_space native` (`HD95`, `NSD`, `RVD`) | Round-trip unit test đạt `DSC = 1.0000` giữa mặt nạ tái tạo và nhãn NIfTI gốc; có bảng 5-fold hoàn chỉnh |
| **P1 (GĐ2)** | Thiết kế cơ chế khử lệch lớp hiếm (Class-Debiased Differential Decoding + Soft Weak-Label Gating) trong `methods/` | Phục hồi Positive-Case DSC của lớp hiếm EDH từ `0%` lên vượt mốc có giám sát trong SSL đa lớp |
| **P2 (GĐ2)** | Kiểm thử tổng quát hóa ngoài phân phối (OOD) trên `INSTANCE 2022` và `Seg-CQ500` + kiểm định thống kê Wilcoxon | Kết quả OOD đa trung tâm và giá trị $p$ trên toàn bộ 192 ca (5 folds) |
| **P2 (GĐ2)** | Đóng băng lockfile môi trường (`requirements.txt` hiện là lower-bound) | Bản lock phiên bản Python/PyTorch/CUDA khớp chính xác với môi trường chạy thực tế |
