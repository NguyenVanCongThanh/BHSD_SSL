#!/usr/bin/env python3
"""
Targeted cleanup tool for deleting specific failed/redundant W&B runs,
their logged W&B artifacts, and matching checkpoint folders on Hugging Face Hub.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _candidate_hf_prefixes(run_name: str) -> List[str]:
    prefixes = [f"{run_name}/"]
    for suffix in ("_lefed_fold0", "_mean_teacher_fold0", "_supervised_fold0", "_fold0"):
        if run_name.endswith(suffix):
            base = run_name[: -len(suffix)]
            if base:
                prefixes.append(f"{base}/")
    return list(dict.fromkeys(prefixes))


def cleanup_runs(
    project: str,
    run_ids: List[str],
    entity: Optional[str] = None,
    hf_repo_id: Optional[str] = None,
    dry_run: bool = True,
) -> None:
    import wandb
    from huggingface_hub import CommitOperationDelete, HfApi

    load_dotenv()
    api = wandb.Api()
    entity = entity or os.environ.get("MEDSSL_WANDB_ENTITY") or os.environ.get("WANDB_ENTITY") or api.default_entity

    hf_token = os.environ.get("HF_TOKEN")
    hf_repo_id = hf_repo_id or os.environ.get("HF_REPO_ID") or "NguyenVanCongThanh/BHSD_checkpoints"
    hf = HfApi(token=hf_token)
    hf_files = hf.list_repo_files(repo_id=hf_repo_id, repo_type="model")

    hf_paths_to_delete: List[str] = []

    for rid in run_ids:
        run_path = f"{entity}/{project}/{rid}"
        try:
            run = api.run(run_path)
        except Exception as exc:
            logging.warning("Run %s not found or inaccessible: %s", run_path, exc)
            continue

        run_name = run.name or ""
        arts = list(run.logged_artifacts())
        prefixes = _candidate_hf_prefixes(run_name) if run_name else []
        matched_hf = [f for f in hf_files if any(f.startswith(p) for p in prefixes)]

        logging.info(
            "Target %s | state=%s | name=%s | wandb_artifacts=%d | hf_files=%d",
            run_path,
            run.state,
            run_name,
            len(arts),
            len(matched_hf),
        )
        for p in matched_hf:
            logging.info("  [HF] %s", p)
            if p not in hf_paths_to_delete:
                hf_paths_to_delete.append(p)

        if dry_run:
            for art in arts:
                logging.info("  [W&B DRY-RUN] would delete artifact %s (%s)", art.name, art.type)
            logging.info("  [W&B DRY-RUN] would delete run %s", run_path)
            continue

        for art in arts:
            if art.type in ("wandb-history",):
                continue
            try:
                art.delete(delete_aliases=True)
                logging.info("  [W&B] Deleted artifact %s (%s)", art.name, art.type)
            except Exception as exc:
                logging.warning("  [W&B] Could not delete artifact %s directly: %s", art.name, exc)

        run.delete(delete_artifacts=True)
        logging.info("  [W&B] Deleted run %s", run_path)

    if hf_paths_to_delete:
        if dry_run:
            logging.info("[HF DRY-RUN] Would delete %d file(s) from %s.", len(hf_paths_to_delete), hf_repo_id)
        else:
            ops = [CommitOperationDelete(path_in_repo=p) for p in hf_paths_to_delete]
            hf.create_commit(
                repo_id=hf_repo_id,
                repo_type="model",
                operations=ops,
                commit_message=f"chore(cleanup): remove {len(hf_paths_to_delete)} file(s) for deleted runs {','.join(run_ids)}",
            )
            logging.info("[HF] Deleted %d file(s) from %s.", len(hf_paths_to_delete), hf_repo_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete specific W&B runs, their artifacts, and matching HF files.")
    parser.add_argument("--project", required=True, help="W&B project name (e.g. BHSD_LeFeD)")
    parser.add_argument("--run-ids", nargs="+", required=True, help="Exact W&B run IDs to delete")
    parser.add_argument("--entity", default=None, help="W&B entity (defaults to env/default entity)")
    parser.add_argument("--hf-repo-id", default=None, help="Hugging Face model repo ID")
    parser.add_argument("--yes", action="store_true", help="Execute deletion (default is dry-run)")
    args = parser.parse_args()

    cleanup_runs(
        project=args.project,
        run_ids=args.run_ids,
        entity=args.entity,
        hf_repo_id=args.hf_repo_id,
        dry_run=not args.yes,
    )


if __name__ == "__main__":
    main()
