# AI Agent Operating Guide (`AGENTS.md`) — MedSSL-BHSD

This file is the canonical entry point for AI agents working in `/home/thanh/BHSD_SSL`.

## 1. Source of Truth for Official Experiments

- **Machine-Readable Run Manifest (automatable):** [`docs/agent/official_runs_manifest.json`](docs/agent/official_runs_manifest.json)
- **Human & Agent Runbook / Live Checklist:** [`docs/agent/official_runs_tracker.md`](docs/agent/official_runs_tracker.md)
- **Benchmark Protocol & Hyperparameter Lock:** [`docs/guides/benchmark-protocol.md`](docs/guides/benchmark-protocol.md)
- **Thesis LaTeX Target Workspace:** `/home/thanh/ResearchPaper/thesis/HCMUT_Thesis/` (Tables 5.2, 5.4, 5.5, B.2; Figures 5.6, 5.7)

## 2. Standard Agent Execution Workflow

When asked to **prepare, submit, check, or record official runs**:

1. **Read the manifest first:** Load `docs/agent/official_runs_manifest.json` and filter by `status == "pending"` in wave order (`wave: 1 -> 2 -> 3`).
2. **Never re-run retained baselines:** Do NOT re-submit runs listed under `retained_reference_runs` (`S2`, `S4`, `S7`, `L1–L5`, `M1–M2`, `B5`) unless explicitly instructed.
3. **Pre-flight before Kaggle submission:**
   - Ensure all local YAML/code changes are committed and pushed to `origin/main` (Kaggle notebooks clone the remote repo).
   - Dry-run validate with `build_cmd` before running `push_cmd_template`.
   - Check available Kaggle accounts via `python3 tools/kaggle/kaggle_ctl.py account list`.
4. **Update state immediately after every action:**
   - On submission: set `status: "running"`, fill `kaggle_account` and `submitted_at` in both `official_runs_manifest.json` and `official_runs_tracker.md`.
   - On completion: set `status: "done"`, record `wandb_run_id`, `best_dsc`, `precision`, `recall` (and per-class Pos. DSC + FPV for Wave 2 multiclass).
   - After updating LaTeX tables/figures in `/home/thanh/ResearchPaper/thesis/HCMUT_Thesis/`, set `thesis_synced: true`.

## 3. Hard Guardrails

- **Always use `train.py`** (or `tools/kaggle/kaggle_ctl.py`). **Never** use deprecated standalone scripts (`BHSD_binary_PICK_train.py`, `BHSD_multiclass_PICK_train.py`).
- **Keep protocol locked:** `bhsd-fold0-optimal`, `InstanceNorm3d`, `aug_preset=nnunet`, `aug_mirror_z=false`, `foreground_prob=0.5`, `amp=true`, `15,000` total iterations, `seed=1337`.
- **Never commit secrets:** Keep `.env` and `configs/kaggle/accounts.json` untracked.
- **Verify changes:** Run `python3 -m unittest tests.test_kaggle_resume tests.test_phase1_contracts tests.test_batching` after editing training or Kaggle code.
