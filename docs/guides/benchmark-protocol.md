# Giao thức Benchmark & Ma trận Thực nghiệm Chính thức

Đối chiếu pipeline và cấu hình trong repo ngày **09/12/2026**. Hỗ trợ một tùy chọn inference không chứng minh toàn pipeline đã tương đương nnU-Net. Các ghi chú thiết kế cũ được lưu tại [archive](../archive/plans/benchmark-alignment-before-doc-review-2026-10-29.md).

## 1. Điều kiện bắt buộc phải cố định khi đối sánh

| Hạng mục | Yêu cầu chuẩn hóa & báo cáo |
|---|---|
| **Dữ liệu** | Cùng phân hoạch bệnh nhân (Fold 0), cùng tập có nhãn/không nhãn, cùng lưới tiền xử lý **BHSD-Opt** (`[2.715, 0.488, 0.488]` mm) |
| **Không gian metric** | Hiện tại đánh giá trên lưới HDF5 tiền xử lý; ghi rõ quy ước tập rỗng, Positive-Case DSC, Case-Mean DSC, Micro Prec/Rec và FPV (mL) |
| **Inference** | Cùng cửa sổ trượt 3D (`step=0.5`, Gaussian mặc định bật, TTA tắt trừ khi ablation), AMP FP16, cùng nguồn trọng số (EMA/Student) |
| **Chọn checkpoint** | Nhị phân: `val_mDice`; Đa lớp 5 phân loại: `macro_positive_dice` (tránh thiên lệch `Dice=1.0` trên lớp rỗng) |
| **Ngân sách** | Cùng số bước cập nhật (**15.000 bước**), cùng `batch_size` (`4` cho Supervised; `8 = 4L+4U` cho SSL), cùng `aug_preset=nnunet` (`aug_mirror_z=false`, `p_fg=0.5`), cùng `seed=1337` |

> [!IMPORTANT]
> Pipeline hiện đánh giá trên lưới HDF5 (`bhsd-fold0-optimal`), trong đó `test.list` trùng với `val.list` (38 ca). Mọi kết quả Fold 0 phải báo cáo trung thực là **Validation Benchmark**. Đánh giá trên không gian NIfTI gốc (`--eval_space native` + `HD95/NSD`) yêu cầu bộ HDF5 v2 có đủ `orig_spacing`/`bbox_used` (kế hoạch Giai đoạn 2).

## 2. Binary v2 từ 13/12/2026

[Manifest](../agent/official_runs_manifest.json) và [tracker](../agent/official_runs_tracker.md) quy định các run hiện hành. Đợt 1 huấn luyện SupOnly 8L và 31L từ đầu. Đợt 2 so sánh MT, CPS, UA-MT và BCP cùng số nhãn. Đợt 3 báo cáo LeFeD và SWDL riêng vì khác kiến trúc. Hai run multiclass giữ giao thức cũ.

Dùng cấu hình kiến trúc của `fkhmrszp` (10.707.154 tham số mỗi mạng) cho hai đợt đầu. Không nạp trọng số 154L. Cố định patch 32×256², step 0,5, Dice từng mẫu, CE/Dice 0,5/0,5 và cùng danh sách ca phân tầng. UA-MT bật dropout 0,5. CPS dùng hai mạng. BCP chia 3k + 12k. Đối chiếu fingerprint và labeled_indices với SupOnly trước khi tổng hợp. Kiểm tra VRAM CPS và SWDL trên GPU trước khi chạy đủ ngân sách.

Bảng toàn phương pháp dùng nguồn trọng số định trước trong tracker, không chọn nguồn theo điểm cao nhất. Khi phân tích riêng tác động của SSL cùng nguồn trọng số, đánh giá thêm student/net1. Đối sánh mới ưu tiên Final 15k và chênh DSC với SupOnly cùng L và seed. Ghi riêng Best@step, P/R tại chính bước tương ứng, GPU-giờ, peak VRAM và số bước tối ưu thực hiện được. Best trên 38 ca là kết quả xác thực. Khi dùng BCP để đánh giá ngoài fold phải cố định chuyển pha tại 3k, thay vì chọn theo điểm outer fold.

Bộ chọn stratified dùng mặt nạ toàn pool trước khi che U. Chỉ diễn giải binary v2 theo danh sách đã chọn. Kế hoạch đa lớp 31L sẽ rút ID không dùng mask và khóa L/U theo fold, so SupOnly với MT V-Net 5+ nf16 không bật và bật cả trọng số lớp lẫn lọc bất định. Hai cấu hình W2 với 154L đo riêng hiệu ứng thêm kho ảnh. Không dùng các đối chứng Plain cũ để suy ra mức cải thiện v2.

### Ma trận cũ trước v2 (chỉ phần multiclass còn áp dụng)

Để tránh lỗi so sánh lệch chuẩn (khác lưới 5mm vs. 2,715mm, khác backbone 5 tầng vs. 7 tầng, hoặc cắt ngang ở 5k bước), toàn bộ thực nghiệm chính thức được tổ chức thành 3 đợt sử dụng chung bộ preset `fsl_aligned` / `mc_vnet5_plus`:

| Đợt | Nhiệm vụ & Dữ liệu | Backbone chuẩn | Patch / Bước | Các cấu hình YAML chuẩn |
|---|---|---|---|---|
| **Đợt 1** | Binary 3D SSL mốc **5%** (`8L + 146U`) | V-Net 5t Plain (`9.91M`; riêng LeFeD/SWDL dùng giải mã kép) | `32×256²` (`32×192²` cho CPS/SWDL) · **15k** | `bhsd_mt_vnet5_fsl_aligned_fold0`, `bhsd_uamt_vnet5_fsl_aligned_fold0`, `bhsd_cps_vnet5_fsl_aligned_fold0`, `bhsd_bcp_vnet5_fsl_aligned_fold0`, `bhsd_lefed_vnet5_binary_fold0`, `bhsd_swdl_binary_fsl_aligned_fold0` |
| **Đợt 2** | Multi-class **5 phân loại** (`154L` vs. `154L + 1.978U`) | **Cùng 1 backbone** V-Net 5+ Overlap (`24.09M`) | `32×256²` · **15k** | `bhsd_supervised_vnet5_plus_mc_fold0` (đã có), `bhsd_mt_vnet5_plus_mc_fold0`, `bhsd_bcp_vnet5_plus_mc_fold0` |
| **Đợt 3** | Supervised đối chứng (`154L`) & Binary SSL **20%** (`31L + 123U`) | 3D U-Net (`26.24M`), UNETR (`146.35M`); SSL 20% trên V-Net 5t | `32×256²` (`32×160²` UNETR) · **15k** | `bhsd_supervised_unet3d_binary_fold0`, `bhsd_supervised_unetr_binary_fold0`; và MT / BCP / LeFeD với `--data.labelnum 31` |

*Các mốc chuẩn đã đạt điều kiện và được giữ nguyên:* `SupOnly` 5%–100% trên V-Net 5t Plain (`15k` bước), `nnU-Net 3D 5 tầng` (`15k`), `V-Net 5+ Overlap` nhị phân & đa lớp (`15k`), và `SWDL 20%` (`15k`). Không đưa các run chạy bằng script PICK rời cũ hoặc các run dừng sớm chưa đủ pha giảm LR vào bảng đối sánh chính thức.

## 3. Chạy Evaluation chuẩn hóa

```bash
python evaluate.py --dataset bhsd_multiclass \
  --root_path /path/to/BHSD_fold0_optimal \
  --checkpoint /path/to/best_model.pth \
  --patch_size 32 256 256 \
  --metrics_output evaluation_results.json
```

- Model được dựng từ checkpoint spec khi có; không ép `--model` sai kiến trúc.
- Chỉ bật `--surface_metrics` khi tệp dữ liệu cung cấp `orig_spacing` hợp lệ.
- Không gọi hai cấu hình là *matched-budget* nếu khác số optimizer updates, khác kích thước patch hoặc khác số ca có nhãn. Xem thêm [Metrics & W&B](metrics-and-wandb.md) và [Training](training.md).
