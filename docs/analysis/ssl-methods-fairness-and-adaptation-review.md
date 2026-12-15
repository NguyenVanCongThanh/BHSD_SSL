# Kiểm toán Công bằng Thực nghiệm & Đề xuất Thích nghi hóa 6 Phương pháp SSL trên BHSD 3D

- **Ngày cập nhật:** 2026-12-15
- **Phạm vi:** Đánh giá toàn diện tính công bằng phương pháp luận, đối chiếu mã nguồn/bài báo gốc (`~/SSL_method/`), và đề xuất kế hoạch thích nghi hóa đồng đều cho **6 phương pháp SSL** (`Mean Teacher`, `UA-MT`, `CPS`, `BCP`, `LeFeD`, `SWDL`) trên bài toán phân đoạn xuất huyết não 3D nhị phân (`BHSD`, Fold 0, `bhsd-fold0-optimal`, `patch_size=[32, 256, 256]`, `15.000` iters).
- **Tệp cấu hình & mã nguồn đối chiếu:**
  - `Mean Teacher`: [`bhsd_mt_vnet5_fsl_aligned_fold0.yaml`](../../configs/experiments/bhsd_mt_vnet5_fsl_aligned_fold0.yaml) · [`methods/mean_teacher.py`](../../methods/mean_teacher.py)
  - `UA-MT`: [`bhsd_uamt_vnet5_fsl_aligned_fold0.yaml`](../../configs/experiments/bhsd_uamt_vnet5_fsl_aligned_fold0.yaml) · [`methods/uamt.py`](../../methods/uamt.py)
  - `CPS`: [`bhsd_cps_vnet5_fsl_aligned_fold0.yaml`](../../configs/experiments/bhsd_cps_vnet5_fsl_aligned_fold0.yaml) · [`methods/cps.py`](../../methods/cps.py)
  - `BCP`: [`bhsd_bcp_vnet5_fsl_aligned_fold0.yaml`](../../configs/experiments/bhsd_bcp_vnet5_fsl_aligned_fold0.yaml) · [`methods/bcp.py`](../../methods/bcp.py)
  - `LeFeD`: [`bhsd_lefed_vnet5_binary_fold0.yaml`](../../configs/experiments/bhsd_lefed_vnet5_binary_fold0.yaml) · [`methods/lefed.py`](../../methods/lefed.py)
  - `SWDL`: [`bhsd_swdl_binary_fsl_aligned_fold0.yaml`](../../configs/experiments/bhsd_swdl_binary_fsl_aligned_fold0.yaml) · [`methods/swdl.py`](../../methods/swdl.py)

---

## 1. Bức tranh tổng thể 6 phương pháp SSL (Trạng thái hiện tại)

Toàn bộ 6 phương pháp đã **đồng bộ 100% ở lớp Shared Protocol** (`bhsd-fold0-optimal`, `fold=0`, `seed=1337`, `InstanceNorm3d`, `patch_size=[32, 256, 256]`, `batch_size=8 (4L+4U)`, `aug_preset=nnunet`, `extended_aug=true`, `aug_mirror_z=false`, `foreground_prob=0.5`, `amp=true`, `batch_dice=false`, `15.000` iters).

Tuy nhiên, ở lớp **Method-Specific (Consistency Loss, Regularization, EMA/Feedback)**, 6 phương pháp đang tách thành **2 nhóm không đối xứng (Asymmetric Tuning)**:
- **Nhóm A — Đã thích nghi hóa sâu cho BHSD mất cân bằng lớp (`>98%` nền):** `Mean Teacher`, `LeFeD`, `BCP`.
- **Nhóm B — Giữ nguyên hàm loss / cơ chế nguyên bản của bài báo gốc:** `UA-MT`, `CPS`, `SWDL`.

| Phương pháp | Nhóm | Dropout | Supervised Loss | Consistency / Unsupervised Loss | Cơ chế đặc thù (EMA / Feedback) |
|---|---|---|---|---|---|
| **Mean Teacher** | **BHSD-Adapted** | `False` | `0.5 CE + 0.5 MaskDice` | **`hybrid`** (FG Dice + MSE, **`bg_w=0.05`**), `w=0.1` | EMA `0.999` (`cosine`), nhiễu nhẹ Student |
| **LeFeD** | **BHSD-Adapted** | `True` (**`0.15`**) | **`soft_differential`** (Dec1: Dice; Dec2: `0.8 CE + 0.2 Dice`) + DS | **`hybrid`** (`0.8` Dice + `0.2` MSE, **`bg_w=0.05`**), `w=0.1` | Dual-decoder feedback (`2 steps`, `accumulate`, `A-B`) |
| **BCP** | **BHSD-Adapted** | `False` | `0.5 CE + 0.5 MaskDice` (Stage 1) + Region-sep `CE + BatchDice` | **`0.5` Masked CE + `0.5` Aggregated `batch_dice`** + **`conf >= 0.85`**, `u_w=0.5` (`rampup 2500`) | 2-stage (`3k+12k`), continuous global LR, EMA `0.995` |
| **UA-MT** | **Canonical** *(MICCAI 2019)* | `True` (**`0.5`**) | `0.5 CE + 0.5 MaskDice` | **Softmax MSE thuần** (không `bg_w`, lọc entropy `T=8`), `w=0.1` | EMA `0.99` cố định |
| **CPS** | **Canonical** *(CVPR 2021)* | `False` | `0.5 CE + 0.5 MaskDice` (2 mạng) | **Cross-Entropy thuần** trên hard `argmax` pseudo-label, `w=1.5` | 2 mạng độc lập, không EMA |
| **SWDL** | **Canonical** *(arXiv 2025)* | `True` (Enc `0.3`, Dec `0.5`) | **`original_loss_mode=true`** (Dec1: Squared-Dice; Dec2: CE) + DS (Squared-Dice) | **Softmax MSE thuần** (`mean((p1-p2)^2)` không `bg_w`), `w=1.0` | Dual-decoder feedback (`3 steps`, `sequential`, DelPU $\mu=1.5$) |

---

## 2. Kết quả thực nghiệm hiện có trên W&B (đến 15/12/2026)

| Mức nhãn | Phương pháp | W&B Run ID | Trạng thái | Best Val mDice (%) | Best Iter | Precision / Recall (%) | Ghi chú chẩn đoán |
|---|---|---|:---:|---:|---:|---:|---|
| **8L (5%)** | SupOnly *(v1 ref)* | `xlgxzpzw` | `finished` | 48,58 | 9.000 | 58,99 / 63,70 | Mốc tham chiếu v1 (chờ `V2-SUPERVISED-8L`) |
| **8L (5%)** | Mean Teacher *(Adapted)* | `nnl423ai` | `finished` | 48,82 | 7.000 | 54,24 / 67,08 | Overfit sớm ở 7k (không dropout), FP = `911k` |
| **8L (5%)** | UA-MT *(Canonical)* | `2y587z1i` | `finished` | 50,29 | 15.000 | 63,31 / 67,93 | `Dropout 0.5` chống overfit tốt ở 8L, FP = `634k` |
| **8L (5%)** | CPS *(Canonical)* | `l91bwufn` | `finished` | **52,83** | 6.000 | **76,95** / 57,73 | Cao nhất ở 8L, nhưng CE thuần làm tụt Recall & đỉnh sớm |
| **8L (5%)** | BCP *(Adapted)* | `odd8flh2` | `running` | 43,15* | — | 51,02 / 65,52 | Bản mới (`conf=0.85` + aggregated Dice) đang chạy; sửa lỗi sập `33,08%` của `ozpa6zrb` |
| **8L (5%)** | SWDL *(Canonical)* | `snrm1c2q` | `finished` *(10k)* | 47,31* | 10.000 | 63,06 / 59,46 | Mới chạy 10k/15k và đang tăng đều; sẵn sàng resume 5k (~5,2h) |
| **31L (20%)** | SupOnly *(v1 ref)* | `0tce9gg3` | `finished` | 55,59 | 15.000 | 65,08 / 71,27 | Mốc tham chiếu v1 (chờ `V2-SUPERVISED-31L`) |
| **31L (20%)** | Mean Teacher *(Adapted)* | `6hizxqy8` | `finished` | **55,60** | 14.000 | **67,71** / 69,35 | Nhảy `+6,78%` từ 8L → 31L; FP giảm mạnh còn `532k` |
| **31L (20%)** | UA-MT *(Canonical)* | `x4f75pam` | `finished` | 51,51 | 10.500 | 60,92 / 70,08 | Chỉ tăng `+1,22%`, thua MT `−4,09%`; FP tăng lên `724k` |

---

## 3. Phân tích chuyên sâu: Case study đảo chiều `MT` vs `UA-MT` (8L → 31L)

Tại sao `UA-MT` thắng `MT` (`+1,47%`) ở `8L` nhưng lại thua sâu (`−4,09%`) ở `31L` dù cả hai đều cùng họ Mean Teacher? Kiểm toán mã nguồn và log W&B chỉ ra **4 yếu tố cộng hưởng**:

1. **Hàm Consistency Loss (yếu tố tác động mạnh nhất trên BHSD):**
   - `MT` dùng `ConsistencyLoss(consistency_type="hybrid")` với `bg_consistency_weight=0.05` → `train/consistency ≈ 0.0101` ở `31L`.
   - `UA-MT` ([`methods/uamt.py`](../../methods/uamt.py#L137-L142)) dùng **Softmax MSE thuần** chia đều cho toàn thể tích (`>98%` nền) → `train/consistency` bị pha loãng chỉ còn **`0.00048`** (nhỏ hơn MT ~21 lần).
2. **Lọc bất định vô tình loại bỏ vùng biên tổn thương nhỏ:**
   - Trên ảnh xuất huyết não, entropy cao nhất nằm tại **ranh giới ổ xuất huyết nhỏ/mờ**. Ngưỡng lọc cứng `(uncertainty < threshold)` trong nửa đầu quá trình train loại bỏ đúng các voxel biên giàu thông tin nhất, làm Precision của `UA-MT 31L` chỉ đạt `60,92%` (`FP = 724k` vs MT `532k`).
3. **`Dropout3d(p=0.5)` trên Student đảo chiều tác dụng từ 8L sang 31L:**
   - Đối chiếu với bài báo gốc Yu et al. (MICCAI 2019, Mục 2.3) và codebase gốc (`~/SSL_method/UA-MT/code/train_LA_meanteacher_certainty_unlabel.py`): `UA-MT` **bật Dropout trong suốt quá trình train cho cả Student (nhánh supervised lẫn consistency) và chỉ tắt khi testing (`eval()`)**. Trong [`vnet_classic.py`](../../models/backbones/vnet_classic.py#L85-L165), `Dropout3d(p=0.5)` đặt tại **2 vị trí**: cuối Encoder (`block_five`) và ngay trước `out_conv` (`block_nine`, chỉ 16 channels).
   - Ở **8L**, `Dropout 0.5` chống overfit rất tốt (MT không dropout bị overfit từ iter `7.000`). Nhưng lên **31L**, khi dữ liệu nhãn đã đa dạng và đã có `nnunet` augmentation mạnh (khớp kết luận Mục 3.4 bài báo Mean Teacher — Tarvainen & Valpola, NIPS 2017: *có input augmentation thì không cần thiết bật dropout*), `Dropout3d(0.5)` lại gây **underfitting nhẹ** trên nhánh supervised (`train/supervised`: `0.304` vs `0.286` của MT).
4. **Lịch cập nhật EMA của Teacher (`0.999 cosine` vs `0.99` cố định):**
   - `ema_decay=0.999` (`cosine`) giúp Teacher của `MT` hội tụ mượt tới tận iter `14.000` (`55,60%`, cuối run `55,54%`), còn `ema_decay=0.99` của `UA-MT` dao động hơn (đỉnh ở `10.500`: `51,51%`, cuối run `50,57%`).

---

## 4. Đánh giá phương pháp luận khoa học: Nên so sánh theo hướng nào?

Trong nghiên cứu khoa học chuẩn (MICCAI / IEEE TMI / MedIA), **lỗi cần tránh nhất là *Asymmetric Tuning*** — tức đặt chung một bảng và so sánh trực tiếp `MT`/`LeFeD`/`BCP` (đã được tùy biến hàm consistency cho mất cân bằng >98% nền) với `UA-MT`/`CPS`/`SWDL` (còn giữ MSE/CE thuần nguyên bản) mà không phân tách rõ.

Có **2 chiến lược hợp lệ về mặt khoa học**:
- **Chiến lược 1 — Minh bạch phân nhóm (nếu giữ nguyên kết quả hiện có):**
  - Tách hoặc gắn nhãn rõ trong bảng kết quả: **Nhóm Canonical Baselines** (`UA-MT`, `CPS`, `SWDL`) vs **Nhóm BHSD-Adapted** (`MT-Hybrid`, `BCP-Adapted`, `LeFeD-Adapted`), kèm cột `Consistency Loss` và `Dropout`.
  - Biến sự chênh lệch thành **phát hiện thực nghiệm**: chứng minh trên dữ liệu xuất huyết não 3D mất cân bằng cực nặng, việc thích nghi hóa hàm consistency (`hybrid + bg_w=0.05` hoặc `Dice + confidence`) và kiểm soát regularization đóng vai trò quyết định hơn cả kiến trúc SSL đơn lẻ ở mốc 20% nhãn.
- **Chiến lược 2 — Equal-Footed Adaptation (tinh chỉnh đồng đều nhóm còn lại để so sánh ngang cơ):**
  - Nâng cấp nốt 3 phương pháp `UA-MT`, `CPS`, `SWDL` lên cùng mặt bằng xử lý mất cân bằng lớp của BHSD, **giữ nguyên bản sắc thuật toán cốt lõi** của từng bài báo gốc (chi tiết tại Mục 5).

---

## 5. Đề xuất tinh chỉnh chi tiết cho nhóm Canonical (`UA-MT`, `CPS`, `SWDL`)

### 5.1. UA-MT *(Ưu tiên #1 — giải quyết trực tiếp nghịch lý 31L)*
- **Cốt lõi giữ nguyên (Yu et al., MICCAI 2019):** MC-Dropout `T=8` trên EMA Teacher + ước lượng entropy + lọc ngưỡng tăng dần `0.75 → 1.0 * ln(C)`.
- **Điều chỉnh đề xuất:**
  1. **Consistency Loss:** Nâng cấp sang **Masked Class-Balanced MSE** (áp `bg_consistency_weight=0.05` trong `reliable_mask`) hoặc **Masked Hybrid Consistency** (Masked FG Dice + Weighted MSE).
  2. **Dropout:** Giảm `dropout_prob` từ `0.5` → **`0.15–0.2`** (tương đồng `LeFeD`), hoặc chỉ giữ Dropout ở bottleneck `block_five` và tắt ở tầng cuối `block_nine` trước `out_conv`.
  3. **EMA:** Đồng bộ **`ema_decay: 0.999`** + **`ema_schedule: "cosine"`** như MT.
  4. *(Tùy chọn)* Thử **Soft Uncertainty Weighting** (`1 - u / U_max` có sàn `0.1–0.2`) thay cho hard binary mask để bảo toàn tín hiệu ranh giới ổ xuất huyết nhỏ.

### 5.2. CPS *(Ưu tiên #2 — `V2-CPS-31L` chưa chạy, có thể áp dụng ngay)*
- **Cốt lõi giữ nguyên (Chen et al., CVPR 2021):** 2 mạng khởi tạo độc lập, dùng hard one-hot pseudo-label (`argmax`) giám sát chéo nhau trên cả labeled và unlabeled (`L_cps = L_cps^l + L_cps^u`).
- **Cơ sở từ bài báo gốc & W&B:** Paper gốc CPS phải dùng **OHEM** trên Cityscapes để chống mất cân bằng pixel và **CutMix** ở chế độ ít nhãn (`+3,8–4,2%`). Trên BHSD 8L (`l91bwufn`), CE thuần + `cps_weight=1.5` tạo Precision rất cao (`76,95%`) nhưng kéo Recall xuống `57,73%` và đỉnh quá sớm ở iter `6.000`.
- **Điều chỉnh đề xuất:**
  1. **Cross Pseudo-Supervision Loss:** Thay CE thuần bằng **`0.5` Masked CE + `0.5` Aggregated `batch_dice`** trên hard pseudo-label (tương đương nhánh pseudo-label của BCP).
  2. **Confidence Filtering:** Thêm **`confidence_thresh: 0.80–0.85`** để lọc pseudo-label nhiễu ở giai đoạn đầu.
  3. **Trọng số `cps_weight`:** Hạ từ `1.5` → **`0.5–1.0`** để cân bằng biên độ khi đã cộng thêm Dice loss.

### 5.3. SWDL *(Ưu tiên #3 — nên resume nốt `snrm1c2q` 10k → 15k trước)*
- **Cốt lõi giữ nguyên (Wang et al., arXiv 2025):** Dual-Decoder (DC + DelPU Laplacian Pyramid $\mu=1.5$), Stratum-Wise Difference Learning ($T=3, \xi=10^{-3}$), và Deep Supervision 5 tầng.
- **Cơ sở từ bài báo gốc & W&B:** Paper gốc đạt `51,81%` trên BHSD 5% nhờ tiền xử lý **Skull Stripping + cắt ROI (20–40 HU) + patch nhỏ `16×64×64`**. Trên `bhsd-fold0-optimal` full-brain `32×256×256` (>98% nền), `original_loss_mode: true` để Decoder 2 dùng CE thuần + consistency MSE thuần (`consistency=1.0`, `train/consistency=0.00176`) bị nền áp đảo.
- **Điều chỉnh đề xuất (sau khi hoàn tất mốc Canonical `snrm1c2q` ở 15k):**
  1. **Supervised Loss:** Chuyển Decoder 2 sang **`soft_differential` (`0.8 CE + 0.2 MaskDice`)** — giữ nguyên tính bổ trợ khác biệt giữa 2 decoder theo Eq. 7 của paper nhưng có neo `0.2 Dice` chống sập nền như `LeFeD`.
  2. **Consistency Loss:** Nâng cấp sang **`ConsistencyLoss(consistency_type="hybrid", bg_consistency_weight=0.05)`** (`consistency: 0.1`, giống MT và LeFeD).
  3. **Dropout:** Hạ `dropout_prob` trong `swdl_net` từ `Enc 0.3 / Dec 0.5` về **`0.15–0.2`** (tương đồng `LeFeD`), đặc biệt cần thiết cho mốc `31L`.

---

## 6. Lộ trình thực thi đề xuất (Thứ tự tối ưu hóa quota GPU)

1. **Bước 1 (Ngay lập tức):** Resume `SWDL` 8L (`snrm1c2q`) từ `10.000 → 15.000` iters (~5,2 giờ) để chốt mốc **Canonical SWDL 8L** đối chiếu trực tiếp với paper gốc; đồng thời chờ `BCP` 8L (`odd8flh2`) hoàn tất.
2. **Bước 2 (Khóa công bằng cặp quan trọng nhất):** Tinh chỉnh và chạy lại **`UA-MT (Adapted)`** ở `31L` (và `8L` nếu đủ quota) để đối chiếu trực tiếp, công bằng tuyệt đối với `MT (Hybrid)` (`55,60%`).
3. **Bước 3 (Trước khi chạy `V2-CPS-31L`):** Áp dụng **`CPS (Adapted)`** (`0.5 Masked CE + 0.5 BatchDice + conf 0.85`) cho `31L` (và đối chứng lại `8L` với `l91bwufn` `52,83%`).
4. **Bước 4 (Nếu còn quota):** Chạy thêm **`SWDL (Adapted)`** ở `8L`/`31L` để đối chiếu ngang cơ hoàn toàn với `LeFeD (Adapted)`.
