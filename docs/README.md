# Tài liệu MedSSL-BHSD

Đối chiếu với mã nguồn và bộ cấu hình thực nghiệm ngày **09/12/2026**. Bắt đầu từ [README dự án](../README.md); sử dụng các hướng dẫn theo chủ đề bên dưới làm nguồn chuẩn. Các báo cáo phân tích run có gắn ngày chỉ phản ánh đúng snapshot tại thời điểm đó.

## 1. Hướng dẫn vận hành & thực nghiệm (Nguồn chuẩn hiện hành)

| Nhu cầu | Tài liệu chuẩn |
|---|---|
| **Dành cho AI Agent:** Hướng dẫn vận hành & Manifest tự động 13 run | [AGENTS.md](../AGENTS.md) · [Official Runs Tracker](agent/official_runs_tracker.md) · [JSON Manifest](agent/official_runs_manifest.json) |
| Giao thức so sánh & Ma trận Official Runs (Đợt 1–3) | [Benchmark protocol](guides/benchmark-protocol.md) |
| Cấu hình YAML, batch size, DDP và ngân sách bước lặp | [Training](guides/training.md) |
| Lưu checkpoint local/cloud và chính sách khôi phục | [Checkpoint & Resume](guides/checkpoint-resume.md) |
| Đánh giá checkpoint (best/latest, strict load, legacy) | [Checkpoint evaluation](guides/checkpoint-evaluation.md) |
| Định nghĩa metrics, support, FPV và theo dõi W&B | [Metrics & W&B](guides/metrics-and-wandb.md) |
| Trực quan hóa dự đoán 4 cột và bản đồ lỗi | [Validation visualization](guides/validation-visualization.md) |
| Trích xuất snapshot W&B và lưu trữ dữ liệu thực nghiệm | [Experiment data](guides/experiment-data.md) |
| Build bundle, quản lý tài khoản và submit Kaggle | [Kaggle operations](guides/kaggle.md) |
| Xử lý lỗi NCCL, log trống và OOM trên Kaggle | [Kaggle troubleshooting](guides/kaggle-troubleshooting.md) |

## 2. Kiến trúc & Dữ liệu

- [Kiến trúc training và phân định trách nhiệm module](architecture/training.md)
- [Tiền xử lý dữ liệu Option 1 và phạm vi đối chiếu nnU-Net](architecture/dataset-preprocessing.md)
- [Thiết kế đối chứng V-Net 7 tầng vs. nnU-Net 3D](architecture/vnet-7stage-ablation-benchmark.md)
- [Danh mục hạng mục còn cần kiểm chứng (Backlog)](backlog.md)

## 3. Phân tích dữ liệu & Nhật ký điều tra run lịch sử (`analysis/`)

- [Rà soát EDA BHSD Fold 0](analysis/bhsd-fold0-eda-review.md)
- [Run `9tvq8qld` (16.250 iters — 28/10)](analysis/run-9tvq8qld-16250-2026-10-28.md) và [snapshot sớm 3.500 iters (27/10)](analysis/run-9tvq8qld-3500-2026-10-27.md)
- [Run `o6s4pex3` (30/10)](analysis/run-o6s4pex3-2026-10-30.md) và [điều tra NCCL timeout `s9i9nsui` (26/10)](analysis/run-s9i9nsui-termination-2026-10-26.md)
- [Rà soát chính sách lưu trữ checkpoint (29/10)](analysis/run-retention-audit-2026-10-29.md)

## 4. Tài liệu tham khảo phụ & Lưu trữ lịch sử

- **Thiết kế Research Management Portal (tài liệu kế hoạch tách biệt, chưa triển khai trong pipeline huấn luyện lõi):** xem [docs/research-portal/README.md](research-portal/README.md) và [Kaggle/W&B capability audit](research-portal/provider-capabilities.md).
- **Hồ sơ lịch sử (`archive/`):** xem [docs/archive/README.md](archive/README.md). Không sử dụng số lượng test, danh sách cấu hình hoặc hướng dẫn cũ trong `archive/` làm chuẩn hiện hành.

---
*Quy tắc bảo trì:* Giữ một nguồn chuẩn duy nhất cho mỗi hợp đồng kỹ thuật; luôn ghi rõ ngày đối chiếu, phạm vi dữ liệu (Fold 0 vs. 5-fold, HDF5 vs. Native NIfTI) và phân tách rõ kết quả đã chạy xong với kế hoạch dự kiến.
