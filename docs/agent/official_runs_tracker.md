# Official Runs Tracker (Human & AI Agent Runbook)

- **Nguồn dữ liệu máy đọc đồng bộ:** [`official_runs_manifest.json`](official_runs_manifest.json)
- **Cập nhật lần cuối:** 2026-12-17
- **Chuẩn khóa chung:** `bhsd-fold0-optimal` (`[2.715, 0.488, 0.488]` mm), Fold 0, `InstanceNorm3d`, `aug_preset=nnunet` (`aug_mirror_z=false`, `p_fg=0.5`), `AMP FP16`, **15.000 bước**, `seed=1337`.

---

## Binary v2 · V-Net 5+ Overlap nf16 · 13/12/2026

Chỉ lấy lệnh mới từ `official_runs` trong manifest. Các mục binary ở bảng cũ được lưu theo commit `5f7306a`, kể cả mục còn chờ. Multiclass W2-01 và W2-02 giữ nguyên.

| Đợt | ID | L | U | Trọng số validation | Trạng thái | Tài khoản / thời gian | W&B / DSC / P / R |
|---|---|---:|---:|---|---|---|---|
| 1 | V2-SUPERVISED-8L | 8 | 0 | net | done | — | `di71mqfd` / 48.52 / 62.21 / 62.77 @ 10000 |
| 1 | V2-SUPERVISED-31L | 31 | 0 | net | done | — | `b7bk0w1a` / 52.76 / 63.17 / 67.66 @ 14000 |
| 2 | V2-MEAN_TEACHER-8L | 8 | 146 | ema_net | done | — | `nnl423ai` / 48.82 / 57.19 / 66.42 @ 7000 |
| 2 | V2-CPS-8L | 8 | 146 | net | done | — | `l91bwufn` / 52.83 / 69.09 / 63.23 @ 6000 |
| 2 | V2-UAMT-8L | 8 | 146 | ema_net | done | — | `2y587z1i` / 50.29 / 63.31 / 67.93 @ 15000 |
| 2 | V2-BCP-8L | 8 | 146 | ema_net (self_train) | pending | — | — |
| 2 | V2-MEAN_TEACHER-31L | 31 | 123 | ema_net | done | — | `6hizxqy8` / 55.60 / 67.94 / 69.09 @ 14000 |
| 2 | V2-CPS-31L | 31 | 123 | net | pending | — | — |
| 2 | V2-UAMT-31L | 31 | 123 | ema_net | done | — | `x4f75pam` / 51.51 / 59.80 / 71.55 @ 10500 |
| 2 | V2-BCP-31L | 31 | 123 | ema_net (self_train) | pending | — | — |
| 3 | V2-LEFED-8L | 8 | 146 | net | done | — | `ly1vu780` / 50.74 / 59.16 / 68.40 @ 13500 · Final 49.88 |
| 3 | V2-SWDL-8L | 8 | 146 | net | pending | — | — |
| 3 | V2-LEFED-31L | 31 | 123 | net | running | — | `z6rxg9i9` / 53.21 / 69.55 / 64.83 @ 10500 |
| 3 | V2-SWDL-31L | 31 | 123 | net | pending | — | — |

Đối chiếu [W&B ngày 16/12](../analysis/binary-v2-20261216.md). DSC/P/R cùng bước Best, tạm thời nếu còn chạy. Chưa xác nhận tài khoản và thời điểm submit Kaggle. Manifest lưu riêng thời điểm tạo run W&B. UA-MT dùng dropout 0,5 theo giao thức. BCP 8L có hai bản triển khai, BCP 31L khác cấu hình, SWDL 8L cũ dừng ở 10k. Các phiên này có trong báo cáo, chưa chốt cho hàng 15k tương ứng. Kiểm tra trước khi gửi lại bất kỳ hàng pending nào.

Ngày 17/12, LeFeD 31L đã tiếp tục tới mục tiêu 15k. SWDL mới cần chạy từ đầu với 2 lượt forward và 1 cập nhật mỗi batch. Nếu tách 8k + 7k, đặt `--lr-max-iteration 15000` ngay từ đầu rồi resume `latest` của chính phiên mới với `--max-iteration 15000`.

### Thứ tự đối sánh trong luận văn

Ưu tiên SupOnly 8L và 31L, sau đó MT và CPS ở cả hai mức. Các hàng R2-01 đến R2-06 trong luận văn dùng seed 1337. R3-01 đến R3-04 là đề xuất lặp SupOnly và CPS ở 8L, lần lượt với 1338 và 1339, chưa có lệnh trong manifest. Không cộng các phiên v1 vào R3. R6–R8 là nghiên cứu 31L đa lớp riêng, không dùng hai cấu hình W2 làm đối chứng ít nhãn.

## Lịch sử binary v1 và kế hoạch multiclass

## 1. Bảng theo dõi các Official Runs cần chạy (Đồng bộ với Chương 5 & Phụ lục B.3)

*Ký hiệu trạng thái:* `[ ] Pending` · `[~] Running` · `[x] Done`

Đối chiếu theo ID W&B với [lịch sử MT](../analysis/mt-v2-history.csv) và [bản xuất 21 phiên](../analysis/fkhmrszp-wandb.csv). B1 dùng P/R tại Best bước 5.000. Tại bước 15.000, DSC/P/R là 41,79/45,57/62,96. Phiên CPS 256 `d2aetgi5` và MT 31L `q9k5ig5e` dùng Batch Dice, còn chờ đối chiếu checkpoint và chuỗi khôi phục với B3b và B7. Các mã cũ đã đổi trong nhóm retained được lưu ở `legacy_thesis_id`.

### Đợt 1 — Binary 3D SSL mốc 5% (`8L + 146U`, `15k` bước)
| Mã | Trạng thái | Phương pháp & Cấu hình | Patch | Kaggle Acc | W&B ID | Best DSC (%) | Prec / Rec (%) | Thay thế / Cập nhật Thesis |
|---|:---:|---|---|:---:|:---:|---:|---:|---|
| **W1-01** | `[x]` | Mean Teacher (`fsl_aligned`, V-Net 5t) | `32×256²` | `acc6` | `yzdw5mfg` | 43,51 | 47,55 / 65,01 | `B1` (Bảng 5.5B, Bảng B.3) |
| **W1-02** | `[x]` | UA-MT (`fsl_aligned`, V-Net 5t, `T=8`) | `32×256²` | `acc6` | `skifv276` | 45,18 | 53,11 / 64,57 | `B2` (Bảng 5.5B, Bảng B.3) |
| **W1-03** | `[x]` | CPS (`fsl_aligned`, V-Net 5t × 2) | `32×192²` | `acc7` | `qge411lq` | 50,80 | 65,76 / 59,06 | `B3` (Bảng 5.5B, Bảng B.3) |
| **W1-04** | `[x]` | BCP (`fsl_aligned`, V-Net 5t, `3k+12k`) | `32×256²` | `acc7` | `6sc8wkq6` | 43,27 | 42,18 / 69,78 | `B4` (Bảng 5.5B, Bảng B.3) |
| **W1-05** | `[ ]` | LeFeD 5% (`vnet5`, đủ `15k`) | `32×256²` | — | — | — | — | `B5` (Bảng 5.5B, Bảng B.3) |
| **W1-06** | `[x]` | SWDL 5% (`fsl_aligned`, đủ `15k`) | `32×192²` | `acc6` | `txon996g` | 43,89 | 56,26 / 62,65 | `B6` (Bảng 5.5B, Bảng B.3) |
| **W1-07** | `[ ]` | CPS 5% (`fsl_aligned`, V-Net 5t × 2, đối chứng patch) | `32×256²` | — | — | — | — | `B3b` (Bảng 5.5B, Bảng B.3) |

### Đợt 2 — Multi-class 5 phân loại cùng backbone `V-Net 5+ Overlap` (`154L + 1.978U`, `15k` bước)
| Mã | Trạng thái | Phương pháp & Cấu hình | Patch | Kaggle Acc | W&B ID | Macro Pos. DSC (%) | EDH / SAH / SDH (%) | Thay thế / Cập nhật Thesis |
|---|:---:|---|---|:---:|:---:|---:|---:|---|
| **W2-01** | `[ ]` | Mean Teacher 5 lớp (`mc_vnet5_plus`) | `32×256²` | — | — | — | — | `MC1` (Bảng 5.5D, Bảng B.3) |
| **W2-02** | `[ ]` | BCP 5 lớp (`mc_vnet5_plus`, `3k+12k`) | `32×256²` | — | — | — | — | `MC2` (Bảng 5.5D, Bảng B.3) |
| **W2-03** | `[ ]` | CPS 5 lớp (`mc_vnet5_plus`, `2×V-Net 5+`) | `32×256²` | — | — | — | — | `MC3` (Bảng 5.5D, Bảng B.3) |

### Đợt 3 — Supervised kiến trúc bổ sung (`154L`) & Binary SSL mốc 20% (`31L + 123U`, `15k` bước)
| Mã | Trạng thái | Phương pháp & Cấu hình | Patch | Kaggle Acc | W&B ID | Best DSC (%) | Prec / Rec (%) | Cập nhật Thesis |
|---|:---:|---|---|:---:|:---:|---:|---:|---|
| **W3-01** | `[x]` | 3D U-Net (`unet3d_binary`, `154L`) | `32×256²` | `acc8` | `wlv6e7l8` | 58,26 | 69,21 / 70,81 | `S7` (Bảng 5.2, Bảng B.3) |
| **W3-02** | `[x]` | UNETR (`unetr`, `154L`, AdamW `1e-4`) | `32×160²` | `acc8` | `cufxrtfp` | 42,01 | 47,61 / 67,19 | `S8` (Bảng 5.2, Bảng B.3) |
| **W3-03** | `[ ]` | Mean Teacher 20% (`fsl_aligned`, `31L`) | `32×256²` | — | — | — | — | `B7` (Bảng 5.5C, Bảng B.3) |
| **W3-04** | `[ ]` | BCP 20% (`fsl_aligned`, `31L`) | `32×256²` | — | — | — | — | `B8` (Bảng 5.5C, Bảng B.3) |
| **W3-05** | `[ ]` | LeFeD 20% (`vnet5`, `31L`) | `32×256²` | — | — | — | — | `B9` (Bảng 5.5C, Bảng B.3) |
| **W3-06** | `[ ]` | CPS 20% (`fsl_aligned`, V-Net 5t × 2, `31L`) | `32×256²` | — | — | — | — | `B11` (Bảng 5.5C, Bảng B.3) |
| **W3-07** | `[ ]` | UA-MT 20% (`fsl_aligned`, `T=8`, `31L`) | `32×256²` | — | — | — | — | `B12` (Bảng 5.5C, Bảng B.3) |

### Đợt 4 & Đo đạc — Đa hạt giống, Thống kê & Hồ sơ phần cứng
| Mã | Trạng thái | Nội dung thực nghiệm / đo đạc | Patch | Kaggle Acc | W&B ID | Kết quả tóm tắt | Cập nhật Thesis |
|---|:---:|---|---|:---:|:---:|---|---|
| **W4-01** | `[ ]` | CPS 5% đa hạt giống (seeds `1338`, `1339`) | `32×256²` | — | — | — | `MS1` (Bảng 5.5E, Bảng B.3) |
| **W4-02** | `[ ]` | SupOnly 5% đa hạt giống (seeds `1338`, `1339`) | `32×256²` | — | — | — | `MS1` (Bảng 5.5E, Bảng B.3) |
| **P-01** | `[ ]` | Đo Peak VRAM (2×T4) cho 8 mô hình + trọn bộ UNETR (`S8`) | — | — | — | — | `P1` / Bảng 5.7, Bảng B.3 |
| **P-02** | `[ ]` | Kiểm định thống kê ca-theo-ca (Wilcoxon + KS–Holm, HD95, PR-AUC/AUROC trên 38 ca val) | — | — | — | — | `ST1` / `P2` (Bảng 5.5E, Bảng B.3) |

---

## 2. Các mốc chuẩn đã hoàn tất (GIỮ NGUYÊN — KHÔNG CHẠY LẠI)

| Mã Thesis | Cấu hình | W&B Run ID | Best DSC (%) |
|---|---|---|---:|
| `S1` | nnU-Net 3D 5 tầng No-DS (`154L`, `15k`) | `x3kjf1lh` | 61,46 |
| `S2` | V-Net 5+ Overlap Binary nf16 (`154L`, `15k`) | `fkhmrszp` | 61,28 |
| `S3` / `S5` | V-Net 5 tầng Plain (`154L`, `25k` / `15k`) | `va78ky70` / `b6ddcq54` | 60,25 / 58,51 |
| `L1`–`L4` | SupOnly 5% / 10% / 20% / 50% (`15k`) | `xlgxzpzw` / `kq94xum2` / `0tce9gg3` / `3cer2hf2` | 48,58 / 53,49 / 55,59 / 59,93 |
| `M1` / `M2` | V-Net 5+ Multi-class Sample / Batch (`154L`, `15k`) | `y8zmcp58` / `t9r692oe` | 45,41 / 40,10 |
| `B10` | SWDL 20% (`31L+123U`, `15k`) | `o3zjydi2` | 51,06 |

---

## 3. Quy trình thực thi cho AI Agent

1. Kiểm tra `git status` và đảm bảo các file YAML mới đã được `git push` lên `origin/main`.
2. Đọc `official_runs_manifest.json`, lấy các run `status == "pending"` theo thứ tự `wave: 1 -> 2 -> 3`.
3. Chạy `build_cmd` để dry-run kiểm tra cú pháp, sau đó chạy `push_cmd_template` (thay `<ACCOUNT>` bằng tài khoản còn quota từ `kaggle_ctl.py account list`).
4. Cập nhật trạng thái (`running` → `done`) và điền `wandb_run_id`, `best_dsc`, `precision`, `recall` vào **cả hai file** `official_runs_manifest.json` và `official_runs_tracker.md`.
5. Khi hoàn tất một đợt, cập nhật trực tiếp số liệu vào `/home/thanh/ResearchPaper/thesis/HCMUT_Thesis/chapter/chapter5-ketquadatduoc.tex`, `chapter/appendix.tex` (Bảng B.3), vẽ lại biểu đồ liên quan và biên dịch lại `thesis.pdf`.
