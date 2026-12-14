# MedSSL-BHSD

A modular 3D Semi-Supervised Learning (SSL) experimental framework for volumetric Intracranial Hemorrhage (ICH) segmentation on Non-Contrast Head CT (NCCT), developed and benchmarked on the Brain Hemorrhage Segmentation Dataset (BHSD).

MedSSL-BHSD standardizes 3D preprocessing, data augmentation, capability-checked backbone–method pairing, DDP + AMP training, and 3D sliding-window evaluation so that supervised and SSL methods can be compared under controlled, reproducible protocols.

---

## Key Capabilities & Current Scope

- **Supported Training Paradigms (`methods/`):** **Supervised** (Dice+CE, Focal Tversky), **Mean Teacher**, **UA-MT** (Uncertainty-Aware Mean Teacher), **CPS** (Cross Pseudo Supervision), **BCP** (Bidirectional Copy-Paste), **LeFeD** (Learning From the Feature-level Discrepancy), **SWDL** (Stratum-Wise Difference Learning), **PICK** (Predict and Mask), **URPC**, and **FixMatch**.
- **Supported 3D Backbones (`models/backbones/`):** **V-Net** (5-stage Plain / Residual / Plus-Overlap, and 7-stage Anisotropic), **nnU-Net 3D** (5-stage & 7-stage anisotropic), **3D U-Net**, **UNETR** (3D ViT Transformer), **LeFeDNet**, **SWDLNet**, and **PICK-VNet**.
- **Static Capability Validation (`core/model_builder.py`):** Backbones declare provided structural capabilities (`segmentation`, `dual_decoder`, `dual_feedback`, `mim`, `aux`) and methods declare prerequisites; incompatible pairings fail fast before GPU allocation.
- **Standardized 3D Evaluation (`evaluation/`):** Sliding-window inference with Gaussian patch blending, optional 3D TTA, case-level and positive-case DSC, Micro Precision/Recall, and False-Positive Volume (FPV). Native-space NIfTI restoration and surface metrics (`HD95`, `ASD`) are implemented in `evaluation/native_space.py` and require raw spacing/crop metadata in HDF5 files.
- **Distributed Execution & Reproducibility (`train.py`, `tools/kaggle/`):** Single-GPU and 2×T4 DDP (`torchrun`) with AMP FP16, split-hash verified checkpoint resume, W&B logging, and unified Kaggle bundle generation via `tools/kaggle/kaggle_ctl.py`.

> [!NOTE]
> **Current Benchmark Scope (Phase 1):** Active official presets target **BHSD Fold 0** (`bhsd-fold0-optimal`, nnU-Net Option 1 spacing `[2.715, 0.488, 0.488]` mm, 154 train / 38 val / 1,978 unlabeled) evaluated in preprocessed HDF5 space. Multi-fold (5-fold) native-space NIfTI evaluation and OOD testing (INSTANCE 2022, Seg-CQ500) are scheduled for Phase 2.

---

## Model & Method Compatibility Matrix

| Method | Supported Backbones | Required Capabilities | Core Mechanism |
|---|---|---|---|
| `supervised` | V-Net (5/7-stage), nnU-Net 3D, 3D U-Net, UNETR | `segmentation` | Fully supervised Dice+CE or Focal Tversky; optional Deep Supervision |
| `mean_teacher` / `uamt` | V-Net (5/7-stage), nnU-Net 3D, 3D U-Net, UNETR | `segmentation` | EMA Teacher consistency; UA-MT adds MC-Dropout ($T=8$) entropy filtering |
| `dycon` | V-Net 5+ Overlap (binary) | `segmentation`, `contrastive` | [DyCON-BHSD](docs/guides/dycon.md) with EMA pseudo-labels, UnCL and FeCL |
| `cps` / `bcp` | V-Net (5/7-stage), nnU-Net 3D, 3D U-Net, UNETR | `segmentation` | Dual-network Cross Pseudo Supervision (`cps`) or Bidirectional Copy-Paste (`bcp`) |
| `swdl` | SWDLNet | `segmentation`, `dual_decoder` | Dual-decoder with 3D Deep Laplacian Pyramid high-frequency boundary feedback |
| `lefed` | LeFeDNet | `segmentation`, `dual_feedback` | Dual-decoder feature-level discrepancy feedback into shared encoder |
| `pick` | PICK-VNet | `segmentation`, `mim`, `aux` | Masked Image Modeling (MIM) pre-training + pseudo-label guided self-training |

---

## Installation

```bash
git clone https://github.com/NguyenVanCongThanh/BHSD_SSL.git
cd BHSD_SSL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Optional: profiling, EDA, and W&B dashboard tools
pip install -r requirements-tools.txt
```

---

## Dataset Structure

Volumes are stored as compressed HDF5 files (`.h5`) with patient-level split lists:

```text
/path/to/BHSD_fold0_optimal/
├── data/
│   ├── <case_id>.h5         # Datasets: "image" [Z, Y, X], "label" [Z, Y, X]
│   └── ...
├── train_labeled.list       # 154 voxel-labeled training volumes (Fold 0)
├── train_unlabeled.list     # 1,978 unlabeled volumes
├── val.list                 # 38 validation volumes (Fold 0)
└── test.list                # Currently identical to val.list (no separate held-out test set in Fold 0)
```

- **Binary (`--task binary`):** Background (`0`) vs. Hemorrhage (`1`).
- **Multiclass (`--task multiclass`):** `0` Background, `1` EDH, `2` IPH, `3` IVH, `4` SAH, `5` SDH.

---

## Quickstart

### 1. Official Aligned Training Presets (`configs/experiments/`)

All official benchmark presets share the same **BHSD-Opt** grid, `InstanceNorm3d`, nnU-Net 3D augmentation (`aug_mirror_z=false`, `foreground_prob=0.5`), AMP FP16, and **15,000-iteration** budget (see [Benchmark Protocol](docs/guides/benchmark-protocol.md)):

```bash
# Binary 3D SSL (5% = 8L+146U; override --data.labelnum 31 for 20%)
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_mt_vnet5_fsl_aligned_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_uamt_vnet5_fsl_aligned_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_cps_vnet5_fsl_aligned_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_bcp_vnet5_fsl_aligned_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_lefed_vnet5_binary_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_swdl_binary_fsl_aligned_fold0.yaml --ddp

# Multiclass 5-Subtype (same VNet5+ Overlap nf=24 backbone: 154L vs 154L+1,978U)
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_supervised_vnet5_plus_mc_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_mt_vnet5_plus_mc_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_bcp_vnet5_plus_mc_fold0.yaml --ddp

# Supervised Architecture Baselines (154L, Binary)
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_supervised_unet3d_binary_fold0.yaml --ddp
torchrun --nproc_per_node=2 train.py \
  --config configs/experiments/bhsd_supervised_unetr_binary_fold0.yaml --ddp
```

> [!IMPORTANT]
> Always use the unified `train.py` entrypoint for official runs. Legacy standalone scripts (`BHSD_binary_PICK_train.py`, `BHSD_multiclass_PICK_train.py`) are deprecated and do not share the unified W&B/metric schema.

### 2. Evaluation & Complexity Profiling

```bash
# 3D sliding-window evaluation
python evaluate.py --dataset bhsd_multiclass \
  --checkpoint /path/to/best_model.pth \
  --root_path /path/to/BHSD_fold0_optimal \
  --patch_size 32 256 256 \
  --metrics_output evaluation_results.json

# Model parameters, GFLOPs, latency, and peak memory profiling
python tools/profile_model.py --model nnunet3d --num_classes 2 --patch_size 32 256 256
```

### 3. Kaggle Bundle Build & Submission

```bash
# Dry-run build & validate notebook bundle locally
python3 tools/kaggle/kaggle_ctl.py build --notebook bcp --setting fsl_aligned \
  --task binary --labelnum 8 --max-iteration 15000

# Push to Kaggle Dual-T4 (replace <account> with configured profile)
python3 tools/kaggle/kaggle_ctl.py push --account <account> \
  --notebook bcp --setting fsl_aligned --task binary --labelnum 8 --max-iteration 15000
```

### 4. Automated Verification Tests

```bash
python -m unittest discover -s tests -v
python -m unittest tests.test_golden_baseline tests.test_batching tests.test_kaggle_resume -v
```

---

## Project Structure

```text
BHSD_SSL/
├── configs/                 # Hierarchical YAML configs (datasets, models, methods, experiments, kaggle)
├── core/                    # Config parser, model builder, capability contracts, batching, DDP
├── data/                    # HDF5 dataset loader, stratified samplers, nnU-Net 3D transforms
├── models/backbones/        # vnet, vnet_7stage, nnunet3d, unet3d, unetr, swdl_net, lefed_net, pick
├── methods/                 # base_method, supervised, mean_teacher, uamt, cps, bcp, swdl, lefed, pick, urpc, fixmatch
├── losses/                  # Soft/Batch Dice, Compound Dice+CE, Focal Tversky, Consistency, Deep Supervision
├── training/                # Checkpoint manager, AMP gradient handler, validation coordinator
├── evaluation/              # Sliding-window inference, metrics, complexity profiler, native_space
├── tools/                   # EDA, model profiling, Option-1 converter, Kaggle CLI (tools/kaggle/)
├── tests/                   # Automated unit and integration test suite (unittest)
├── train.py                 # Unified training entrypoint (Single-GPU / DDP)
└── evaluate.py              # Unified evaluation entrypoint
```

---

## Documentation Index

See [docs/README.md](docs/README.md) for the complete documentation index:
- [Benchmark Protocol & Official Run Matrix](docs/guides/benchmark-protocol.md)
- [Training, Batching & DDP Guide](docs/guides/training.md)
- [Checkpoint & Resume Policy](docs/guides/checkpoint-resume.md)
- [Checkpoint Evaluation Guide](docs/guides/checkpoint-evaluation.md)
- [Metrics & W&B Tracking](docs/guides/metrics-and-wandb.md)
- [Kaggle Operations & Troubleshooting](docs/guides/kaggle.md)
- [Open Verification Backlog](docs/backlog.md)

## License

Apache 2.0 License.
