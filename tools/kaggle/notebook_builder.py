#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
notebook_builder.py: Chuẩn bị và đóng gói notebook cùng kernel-metadata.json
chuẩn hóa cho từng tài khoản và từng phương pháp (Mean Teacher, PICK, ...).
Đảm bảo giải quyết triệt để vấn đề: Tự động khởi tạo notebook trên tài khoản mới
nếu tài khoản đó chưa từng có notebook này trên Kaggle.
"""

import os
import sys
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS_CONFIG_FILE = PROJECT_ROOT / "configs" / "kaggle" / "notebooks.json"
RUNS_BASE_DIR = PROJECT_ROOT / "kaggle_runs"

class NotebookBuilder:
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = Path(config_path) if config_path else NOTEBOOKS_CONFIG_FILE
        self.notebooks_data = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return {"default_notebook": "mean_teacher", "notebooks": {}}
        with open(self.config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def get_notebook_spec(self, notebook_type: str) -> Dict[str, Any]:
        specs = self.notebooks_data.get("notebooks", {})
        if notebook_type not in specs:
            # Tìm gần đúng
            for k, v in specs.items():
                if notebook_type.lower() in k.lower() or notebook_type.lower() in v.get("slug", "").lower():
                    return v
            raise KeyError(f"Không tìm thấy cấu hình notebook loại: '{notebook_type}'. Các loại hỗ trợ: {list(specs.keys())}")
        return specs[notebook_type]

    def build_bundle(self,
                     notebook_type: str,
                     target_username: str,
                     custom_slug: Optional[str] = None,
                     custom_title: Optional[str] = None,
                     custom_datasets: Optional[List[str]] = None,
                     enable_gpu: Optional[bool] = None,
                     wandb_key: Optional[str] = None,
                     hf_token: Optional[str] = None,
                     hf_repo_id: Optional[str] = None,
                     resume_run: Optional[str] = None,
                     resume_checkpoint: Optional[str] = None,
                     resume_mode: Optional[str] = None,
                     render_options: Optional[Any] = None,
                     embed_local_patches: bool = False) -> Path:
        """
        Chuẩn bị thư mục bundle hoàn chỉnh gồm file .ipynb và file kernel-metadata.json
        cho tài khoản target_username.
        """
        if (resume_checkpoint or resume_mode or embed_local_patches) and not resume_run:
            raise ValueError("--resume-checkpoint/--resume-mode/--embed-local-patches requires --resume-run")
        supported_resume_notebooks = (
            "mean_teacher",
            "lefed",
            "swdl",
            "bcp",
            "cps",
            "uamt",
            "dycon",
            "supervised",
            "supervised_vnet",
            "supervised_vnet_v2",
            "supervised_vnet7_plain",
            "supervised_vnet5_plain",
            "supervised_vnet5_res",
            "supervised_unet3d",
            "supervised_unetr",
            "supervised_nnunet_v2_auto",
        )
        if resume_run and notebook_type not in supported_resume_notebooks:
            raise ValueError(f"--resume-run supports {', '.join(supported_resume_notebooks)}")
        if resume_checkpoint not in (None, "latest", "best"):
            raise ValueError("Invalid resume checkpoint kind")
        if resume_mode not in (None, 'same-run', 'new-run'):
            raise ValueError('Invalid resume mode')
        spec = self.get_notebook_spec(notebook_type)
        slug = custom_slug or spec.get("slug", f"bhsd-{notebook_type}")
        # A new Kaggle notebook derives its slug from its title. Keeping the
        # template title with a custom slug can collide with the original notebook.
        title = custom_title or (slug if custom_slug else spec.get("title", slug.replace("-", "_")))
        code_file_name = spec.get("code_file", f"{slug}.ipynb")

        # Thư mục bundle cô lập cho tài khoản và notebook này
        bundle_dir = RUNS_BASE_DIR / notebook_type / target_username
        bundle_dir.mkdir(parents=True, exist_ok=True)

        target_code_path = bundle_dir / code_file_name

        # 1. Render in-process via unified renderer when typed render_options are provided;
        # otherwise fall back to generator_script for backward compatibility (e.g. nnunet_plan).
        from tools.kaggle.render_notebook import NOTEBOOK_TYPE_TO_METHOD, render_training_notebook
        if render_options is not None and notebook_type in NOTEBOOK_TYPE_TO_METHOD:
            method_key, default_setting = NOTEBOOK_TYPE_TO_METHOD[notebook_type]
            if getattr(render_options, "setting", None) in (None, "", "default") and default_setting != "default":
                render_options.setting = default_setting
            notebook_dict = render_training_notebook(method_key, options=render_options)
            target_code_path.write_text(json.dumps(notebook_dict, indent=1, ensure_ascii=False), encoding="utf-8")
        else:
            gen_script = spec.get("generator_script")
            if gen_script:
                gen_path = PROJECT_ROOT / gen_script
                if gen_path.exists():
                    try:
                        subprocess.run([sys.executable, str(gen_path)], cwd=str(PROJECT_ROOT), check=True, timeout=30)
                    except Exception as e:
                        raise RuntimeError(f"Lỗi khi chạy generator script {gen_script}: {e}")

            possible_sources = [
                PROJECT_ROOT / "scripts" / code_file_name,
                PROJECT_ROOT / f"kaggle_{notebook_type}" / code_file_name,
                PROJECT_ROOT / code_file_name
            ]

            found_source = None
            for p in possible_sources:
                if p.exists():
                    found_source = p
                    break

            # Đồng bộ file notebook vào bundle
            if found_source and found_source.exists():
                shutil.copy2(target_code_path if target_code_path.exists() and found_source == target_code_path else found_source, target_code_path)
            else:
                raise FileNotFoundError(f"Không tìm thấy file notebook nguồn {code_file_name} trong dự án!")

        # Tự động nạp W&B API Key và HF Token vào notebook bundle (được bảo vệ trong kaggle_runs/ qua .gitignore)
        # Đảm bảo mọi tài khoản mới hoặc cũ đều tự động đồng bộ W&B Cloud và HF Storage mà không phụ thuộc Kaggle Secrets
        need_inject_wb = bool(wandb_key and wandb_key.strip())
        need_inject_hf = bool(hf_token and hf_token.strip())
        need_inject_hf_repo = bool(hf_repo_id and hf_repo_id.strip())

        if need_inject_wb or need_inject_hf or need_inject_hf_repo:
            with target_code_path.open("r", encoding="utf-8") as stream:
                notebook = json.load(stream)

            injected_wb = False
            injected_hf = False
            injected_hf_repo = False

            for cell in notebook.get("cells", []):
                if cell.get("cell_type") == "code":
                    raw_lines = cell.get("source", [])
                    lines = raw_lines if isinstance(raw_lines, list) else raw_lines.splitlines(keepends=True)
                    new_lines = []
                    cell_changed = False
                    for line in lines:
                        if need_inject_wb and not injected_wb and line.startswith('WANDB_API_KEY = ""'):
                            new_lines.append(f'WANDB_API_KEY = "{wandb_key.strip()}"\n')
                            cell_changed = True
                            injected_wb = True
                        elif need_inject_hf and not injected_hf and line.startswith('HF_TOKEN = ""'):
                            new_lines.append(f'HF_TOKEN = "{hf_token.strip()}"\n')
                            cell_changed = True
                            injected_hf = True
                        elif need_inject_hf_repo and not injected_hf_repo and line.startswith('HF_REPO_ID = ""'):
                            new_lines.append(f'HF_REPO_ID = "{hf_repo_id.strip()}"\n')
                            cell_changed = True
                            injected_hf_repo = True
                        else:
                            new_lines.append(line)
                    if cell_changed:
                        cell["source"] = new_lines

            # Nếu template chưa có biến khai báo sẵn, chèn vào cell code đầu tiên
            if (need_inject_wb and not injected_wb) or (need_inject_hf and not injected_hf) or (need_inject_hf_repo and not injected_hf_repo):
                for cell in notebook.get("cells", []):
                    if cell.get("cell_type") == "code":
                        prefix = []
                        if need_inject_wb and not injected_wb:
                            prefix.append(f'import os\nos.environ["WANDB_API_KEY"] = "{wandb_key.strip()}"\n')
                        if need_inject_hf and not injected_hf:
                            prefix.append(f'import os\nos.environ["HF_TOKEN"] = "{hf_token.strip()}"\n')
                        if need_inject_hf_repo and not injected_hf_repo:
                            prefix.append(f'import os\nos.environ["HF_REPO_ID"] = "{hf_repo_id.strip()}"\n')
                        raw_src = cell.get("source", [])
                        lines = raw_src if isinstance(raw_src, list) else raw_src.splitlines(keepends=True)
                        cell["source"] = prefix + lines
                        break

            target_code_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")

        if resume_run:
            from tools.kaggle.resume import inject_resume
            with target_code_path.open(encoding="utf-8") as stream:
                notebook = json.load(stream)
            inject_resume(
                notebook,
                resume_run,
                resume_checkpoint or "latest",
                resume_mode or "same-run",
                max_iteration=getattr(render_options, "max_iteration", None) if render_options is not None else None,
                lr_max_iteration=getattr(render_options, "lr_max_iteration", None) if render_options is not None else None,
                embed_local_patches=bool(embed_local_patches),
            )
            target_code_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")

        # 2. Xử lý dataset sources
        datasets = custom_datasets if custom_datasets is not None else spec.get("dataset_sources", [])
        resolved_datasets = []
        for ds in datasets:
            # Thay thế biến {username} nếu có
            resolved_ds = ds.replace("{username}", target_username)
            resolved_datasets.append(resolved_ds)

        # 3. Tạo file kernel-metadata.json chuẩn xác cho Kaggle API
        # id dạng: <username>/<kernel_slug>
        kernel_id = f"{target_username}/{slug}"
        metadata = {
            "id": kernel_id,
            "title": title,
            "code_file": code_file_name,
            "language": spec.get("language", "python"),
            "kernel_type": spec.get("kernel_type", "notebook"),
            "is_private": spec.get("is_private", True),
            "enable_gpu": spec.get("enable_gpu", True) if enable_gpu is None else enable_gpu,
            "enable_tpu": spec.get("enable_tpu", False),
            "enable_internet": spec.get("enable_internet", True),
            "keywords": spec.get("keywords", []),
            "dataset_sources": resolved_datasets,
            "kernel_sources": spec.get("kernel_sources", []),
            "competition_sources": spec.get("competition_sources", []),
            "model_sources": spec.get("model_sources", [])
        }

        metadata_path = bundle_dir / "kernel-metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return bundle_dir
