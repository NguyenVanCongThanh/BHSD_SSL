# Official Runs Tracker (Human & AI Agent Runbook)

- **Nguồn dữ liệu máy đọc đồng bộ:** [`official_runs_manifest.json`](official_runs_manifest.json)
- **Cập nhật lần cuối:** 2026-12-11
- **Chuẩn khóa chung:** `bhsd-fold0-optimal` (`[2.715, 0.488, 0.488]` mm), Fold 0, `InstanceNorm3d`, `aug_preset=nnunet` (`aug_mirror_z=false`, `p_fg=0.5`), `AMP FP16`, **15.000 bước**, `seed=1337`.

---

## 1. Bảng theo dõi 13 Official Runs cần chạy

*Ký hiệu trạng thái:* `[ ] Pending` · `[~] Running` · `[x] Done`

### Đợt 1 — Binary 3D SSL mốc 5% (`8L + 146U`, `15k` bước)
| Mã | Trạng thái | Phương pháp & Cấu hình | Patch | Kaggle Acc | W&B ID | Best DSC (%) | Prec / Rec (%) | Thay thế / Cập nhật Thesis |
|---|:---:|---|---|:---:|:---:|---:|---:|---|
| **W1-01** | `[x]` | Mean Teacher (`fsl_aligned`, V-Net 5t) | `32×256²` | `acc6` | `yzdw5mfg` | 43,51 | 45,57 / 62,96 | Thay `B1/B2` (Bảng 5.5B, Hình 5.6, Bảng B.2) |
| **W1-02** | `[x]` | UA-MT (`fsl_aligned`, V-Net 5t, `T=8`) | `32×256²` | `acc6` | `skifv276` | 45,18 | 53,11 / 64,57 | Mới (Bảng 5.5B, Hình 5.6, Bảng B.2) |
| **W1-03** | `[x]` | CPS (`fsl_aligned`, V-Net 5t × 2) | `32×192²` | `acc7` | `qge411lq` | 50,80 | 65,76 / 59,06 | Mới (Bảng 5.5B, Hình 5.6, Bảng B.2) |
| **W1-04** | `[x]` | BCP (`fsl_aligned`, V-Net 5t, `3k+12k`) | `32×256²` | `acc7` | `6sc8wkq6` | 43,27 | 42,18 / 69,78 | Mới (Bảng 5.5B, Hình 5.6, Bảng B.2) |
| **W1-05** | `[ ]` | LeFeD 5% (`vnet5`, đủ `15k`) | `32×256²` | — | — | — | — | Nâng cấp `B6` từ `5k*` (Bảng 5.5B, Hình 5.6) |
| **W1-06** | `[x]` | SWDL 5% (`fsl_aligned`, đủ `15k`) | `32×192²` | `acc6` | `txon996g` | 43,89 | 56,26 / 62,65 | Thay `B3/B4` `5k*` (Bảng 5.5B, Hình 5.6) |

### Đợt 2 — Multi-class 5 phân loại cùng backbone `V-Net 5+ Overlap` (`154L + 1.978U`, `15k` bước)
| Mã | Trạng thái | Phương pháp & Cấu hình | Patch | Kaggle Acc | W&B ID | Macro Pos. DSC (%) | EDH / SAH / SDH (%) | Thay thế / Cập nhật Thesis |
|---|:---:|---|---|:---:|:---:|---:|---:|---|
| **W2-01** | `[ ]` | Mean Teacher 5 lớp (`mc_vnet5_plus`) | `32×256²` | — | — | — | — | Thay `MC1` lệch backbone (Bảng 5.5C, Hình 5.7) |
| **W2-02** | `[ ]` | BCP 5 lớp (`mc_vnet5_plus`, `3k+12k`) | `32×256²` | — | — | — | — | Thay `MC2` chưa đồng bộ (Bảng 5.5C, Hình 5.7) |

### Đợt 3 — Supervised kiến trúc bổ sung (`154L`) & Binary SSL mốc 20% (`31L + 123U`, `15k` bước)
| Mã | Trạng thái | Phương pháp & Cấu hình | Patch | Kaggle Acc | W&B ID | Best DSC (%) | Prec / Rec (%) | Cập nhật Thesis |
|---|:---:|---|---|:---:|:---:|---:|---:|---|
| **W3-01** | `[x]` | 3D U-Net (`unet3d_binary`, `154L`) | `32×256²` | `acc8` | `wlv6e7l8` | 58,26 | 69,21 / 70,81 | Mới (Bảng 5.2, Bảng B.2) |
| **W3-02** | `[x]` | UNETR (`unetr`, `154L`, AdamW `1e-4`) | `32×160²` | `acc8` | `cufxrtfp` | 42,01 | 47,61 / 67,19 | Mới (Bảng 5.2, Bảng B.2) |
| **W3-03** | `[ ]` | Mean Teacher 20% (`fsl_aligned`, `31L`) | `32×256²` | — | — | — | — | Mới (Bảng 5.5B, Hình 5.6, Bảng B.2) |
| **W3-04** | `[ ]` | BCP 20% (`fsl_aligned`, `31L`) | `32×256²` | — | — | — | — | Mới (Bảng 5.5B, Hình 5.6, Bảng B.2) |
| **W3-05** | `[ ]` | LeFeD 20% (`vnet5`, `31L`) | `32×256²` | — | — | — | — | Mới (Bảng 5.5B, Hình 5.6, Bảng B.2) |

---

## 2. Các mốc chuẩn đã hoàn tất (GIỮ NGUYÊN — KHÔNG CHẠY LẠI)

| Mã Thesis | Cấu hình | W&B Run ID | Best DSC (%) |
|---|---|---|---:|
| `S2` | nnU-Net 3D 5 tầng No-DS (`154L`, `15k`) | `x3kjf1lh` | 61,46 |
| `S4` | V-Net 5+ Overlap Binary (`154L`, `15k`) | `fkhmrszp` | 61,28 |
| `S5` / `S7` | V-Net 5 tầng Plain (`154L`, `25k` / `15k`) | `va78ky70` / `b6ddcq54` | 60,25 / 58,51 |
| `L1`–`L4` | SupOnly 5% / 10% / 20% / 50% (`15k`) | `xlgxzpzw` / `kq94xum2` / `0tce9gg3` / `3cer2hf2` | 48,58 / 53,49 / 55,59 / 59,93 |
| `M1` / `M2` | V-Net 5+ Multi-class Sample / Batch (`154L`, `15k`) | `y8zmcp58` / `t9r692oe` | 45,41 / 40,10 |
| `B5` | SWDL 20% (`31L+123U`, `15k`) | `o3zjydi2` | 51,06 |

---

## 3. Quy trình thực thi cho AI Agent

1. Kiểm tra `git status` và đảm bảo các file YAML mới đã được `git push` lên `origin/main`.
2. Đọc `official_runs_manifest.json`, lấy các run `status == "pending"` theo thứ tự `wave: 1 -> 2 -> 3`.
3. Chạy `build_cmd` để dry-run kiểm tra cú pháp, sau đó chạy `push_cmd_template` (thay `<ACCOUNT>` bằng tài khoản còn quota từ `kaggle_ctl.py account list`).
4. Cập nhật trạng thái (`running` → `done`) và điền `wandb_run_id`, `best_dsc`, `precision`, `recall` vào **cả hai file** `official_runs_manifest.json` và `official_runs_tracker.md`.
5. Khi hoàn tất một đợt, cập nhật trực tiếp số liệu vào `/home/thanh/ResearchPaper/thesis/HCMUT_Thesis/chapter/chapter5-ketquadatduoc.tex`, `chapter/appendix.tex` (Bảng B.2), vẽ lại biểu đồ liên quan và biên dịch lại `thesis.pdf`.
