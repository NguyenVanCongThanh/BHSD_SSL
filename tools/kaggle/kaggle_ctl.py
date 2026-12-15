#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kaggle_ctl.py: CLI điều khiển trung tâm quản lý tài khoản & submit Kaggle Notebook.
Cung cấp giao diện trực quan, chuyên nghiệp và mở rộng không giới hạn cho mọi
tài khoản và mọi notebook sau này.
"""

import sys
import json
import ast
import re
import argparse
from pathlib import Path

# Đảm bảo import được module local
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.kaggle.accounts_manager import AccountsManager
from tools.kaggle.notebook_builder import NotebookBuilder
from tools.kaggle.kaggle_executor import KaggleExecutor
from tools.kaggle.render_notebook import NOTEBOOK_TYPE_TO_METHOD, NotebookRenderOptions

def cmd_account_list(args):
    mgr = AccountsManager()
    accounts = mgr.list_accounts()
    print("\n" + "=" * 80)
    print("DANH SÁCH TÀI KHOẢN KAGGLE ĐƯỢC QUẢN LÝ (MedSSL-BHSD)")
    print("=" * 80)
    print(f"{'ID':<4} | {'Slug':<10} | {'Username':<18} | {'Credential Status':<18} | {'Tên hiển thị'}")
    print("-" * 80)
    for acc_id, acc in accounts.items():
        key = (acc.get("key") or "").strip()
        status_str = "Configured" if key else "(from env/global)"
        print(f"{acc_id:<4} | {acc.get('slug', ''):<10} | {acc.get('username', ''):<18} | {status_str:<18} | {acc.get('name', '')}")
    print("=" * 80 + "\n")

def cmd_account_test(args):
    mgr = AccountsManager()
    target_ids = [args.account] if args.account else list(mgr.list_accounts().keys())
    print("\n" + "=" * 80)
    print("KIỂM TRA KẾT NỐI TÀI KHOẢN KAGGLE API")
    print("=" * 80)
    for acc_id in target_ids:
        acc = mgr.get_account(acc_id)
        if not acc:
            print(f"[!] Không tìm thấy tài khoản với id: {acc_id}")
            continue
        print(f"[*] Kiểm tra: {acc.get('name')} (User: {acc.get('username')})...", end=" ", flush=True)
        try:
            executor = mgr.get_executor(acc_id)
            ok, msg = executor.test_connection()
            if ok:
                print(f"[✓ HỢP LỆ]")
            else:
                print(f"[X THẤT BẠI] ({msg})")
        except Exception as e:
            print(f"[X LỖI] {e}")
    print("=" * 80 + "\n")

def cmd_account_add(args):
    mgr = AccountsManager()
    updated = mgr.add_or_update_account(
        acc_id=args.id,
        username=args.username,
        key=args.key,
        name=args.name,
        slug=args.slug,
        description=args.desc,
        wandb_key=getattr(args, "wandb_key", None),
        default_dataset_owner=getattr(args, "dataset_owner", None)
    )
    print(f"\n[✓] Đã lưu thành công tài khoản ID '{args.id}' (User: {updated['username']}) vào registry.")
    print(f"    Profile cô lập đã được tạo sẵn sàng.\n")

def _apply_build_env_overrides(args):
    """Apply CLI notebook generation overrides to process environment variables."""
    import os
    task = getattr(args, 'task', None)
    setting = getattr(args, 'setting', None)
    if task:
        os.environ["BHSD_TASK"] = task
    if setting:
        os.environ["BHSD_SETTING"] = setting
    else:
        os.environ.pop("BHSD_SETTING", None)
    for env_key, attr_name in [
        ("BHSD_LABELNUM", "labelnum"),
        ("BHSD_MAX_SAMPLES", "max_samples"),
        ("BHSD_LABELED_SAMPLING", "labeled_sampling"),
        ("BHSD_MAX_ITER", "max_iteration"),
        ("BHSD_LR_MAX_ITER", "lr_max_iteration"),
        ("BHSD_BASE_LR", "base_lr"),
        ("BHSD_BATCH_SIZE", "batch_size"),
        ("BHSD_LABELED_BS", "labeled_bs"),
        ("BHSD_PATCH_SIZE", "patch_size"),
        ("BHSD_HAS_RESIDUAL", "has_residual"),
        ("BHSD_HAS_DROPOUT", "has_dropout"),
        ("BHSD_NORMALIZATION", "normalization"),
        ("BHSD_FOREGROUND_PROB", "foreground_prob"),
        ("BHSD_LOSS_TYPE", "loss_type"),
        ("BHSD_ANISOTROPIC_KERNELS", "anisotropic_kernels"),
        ("BHSD_N_FILTERS", "n_filters"),
        ("BHSD_BATCH_DICE", "batch_dice"),
        ("BHSD_AUG_PRESET", "aug_preset"),
        ("BHSD_EXTENDED_AUG", "extended_aug"),
        ("BHSD_OPTIMIZER", "optimizer"),
        ("BHSD_LR_SCHEDULER", "lr_scheduler"),
        ("BHSD_WARMUP_ITERS", "warmup_iters"),
        ("BHSD_RUN_NAME", "run_name"),
    ]:
        val = getattr(args, attr_name, None)
        if val is not None:
            os.environ[env_key] = str(val)
        else:
            os.environ.pop(env_key, None)
    overrides = getattr(args, "override", None) or []
    if overrides:
        parsed_overrides = []
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"--override must be in KEY=VALUE format, got {item!r}")
            k, v = item.split("=", 1)
            k = k.strip().lstrip("-")
            v = v.strip()
            if not k or not re.fullmatch(r"[A-Za-z0-9_.-]+", k):
                raise ValueError(f"Invalid --override key {k!r}")
            parsed_overrides.append([k, v])
        os.environ["BHSD_EXTRA_OVERRIDES"] = json.dumps(parsed_overrides)
    else:
        os.environ.pop("BHSD_EXTRA_OVERRIDES", None)
    for env_key, attr_name in [
        ("BHSD_USE_SYNC_BN", "use_sync_bn"),
        ("BHSD_SINGLE_GPU", "single_gpu"),
    ]:
        if getattr(args, attr_name, False):
            os.environ[env_key] = "true"
        else:
            os.environ.pop(env_key, None)
    return task, setting


def cmd_push(args):
    mgr = AccountsManager()
    builder = NotebookBuilder()

    account_id = args.account or mgr.get_default_account_id()
    acc = mgr.get_account(account_id)
    if not acc:
        print(f"[X] Lỗi: Không tìm thấy tài khoản '{account_id}' trong danh sách!")
        sys.exit(1)

    username, _ = mgr.resolve_credentials(acc)
    executor = mgr.get_executor(account_id)

    notebook_type = args.notebook or "mean_teacher"
    default_setting = NOTEBOOK_TYPE_TO_METHOD.get(notebook_type, (None, "default"))[1]
    render_options = NotebookRenderOptions.from_cli_args(args, default_setting=default_setting)
    embed_local_patches = bool(getattr(args, "embed_local_patches", False))
    task, setting = render_options.task, render_options.setting

    print("\n" + "=" * 80)
    print(f"SUBMIT NOTEBOOK '{notebook_type.upper()}' LÊN KAGGLE")
    print(f"Tài khoản đích: {acc.get('name')} (Username: {username})")
    if task:
        print(f"Task:          [✓ {task.upper()}]")
    if setting:
        print(f"Setting:       [✓ {setting.upper()}]")
    print("=" * 80)

    # Đóng gói notebook và kernel-metadata.json tự động tạo mới theo username
    wandb_key = mgr.resolve_wandb_key(acc, cli_key=getattr(args, 'wandb_key', None))
    if wandb_key:
        print(f"[*] W&B Cloud:   [✓ Đã nạp API Key thành công (Key: {wandb_key[:12]}...)]")
    else:
        print("[!] W&B Cloud:   [Chưa cấu hình API Key - Sẽ chạy offline nếu không có Kaggle Secrets]")

    hf_token = mgr.resolve_hf_token(acc, cli_token=getattr(args, 'hf_token', None))
    if hf_token:
        print(f"[*] HF Hub:      [✓ Đã nạp HF Token thành công (Token: {hf_token[:10]}...)]")
    else:
        print("[!] HF Hub:      [Chưa cấu hình HF Token - Checkpoint có thể không được upload lên HF]")

    hf_repo_id = mgr.resolve_hf_repo_id(acc, cli_repo_id=getattr(args, 'hf_repo_id', None))
    if hf_repo_id:
        print(f"[*] HF Repo:     [✓ Đã nạp HF_REPO_ID: {hf_repo_id}]")
    else:
        print("[!] HF Repo:     [Chưa cấu hình HF_REPO_ID - Thiết lập trong .env, accounts.json hoặc Kaggle Secrets]")

    if embed_local_patches:
        print("[!] WARNING: --embed-local-patches enabled; uncommitted local files will be embedded (experimental testing only).")

    custom_datasets = [args.dataset] if args.dataset else None
    bundle_dir = builder.build_bundle(
        notebook_type=notebook_type,
        target_username=username,
        custom_slug=args.slug,
        custom_title=args.title,
        custom_datasets=custom_datasets,
        enable_gpu=not args.no_gpu,
        wandb_key=wandb_key,
        hf_token=hf_token,
        hf_repo_id=hf_repo_id,
        resume_run=getattr(args, "resume_run", None),
        resume_checkpoint=getattr(args, "resume_checkpoint", None),
        resume_mode=getattr(args, "resume_mode", None),
        render_options=render_options,
        embed_local_patches=embed_local_patches,
    )

    print(f"[*] Thư mục bundle đã chuẩn bị: {bundle_dir}")
    with open(bundle_dir / "kernel-metadata.json", "r", encoding="utf-8") as f:
        meta_info = json.load(f)
        print("    Kernel ID:", meta_info.get("id"))

    # Thực hiện push
    result = executor.push_kernel(bundle_dir)

    print("\n" + "=" * 80)
    if result.get("success"):
        print(f"[✓ THÀNH CÔNG] Notebook đã được đẩy lên Kaggle cho tài khoản {username}!")
        print(f"[*] Kernel ID: {result.get('kernel_id')}")
        print(f"[*] Link trực tiếp: {result.get('url')}")
        print(f"\n[*] Để kiểm tra tiến trình chạy, dùng lệnh:")
        print(f"    python3 tools/kaggle/kaggle_ctl.py status --account {account_id} --kernel {result.get('kernel_id')}")
    else:
        print(f"[X THẤT BẠI] Quá trình push gặp lỗi:")
        print(result.get("error") or result.get("message"))
        print("\n--> Gợi ý: Hãy kiểm tra tính hợp lệ của API key hoặc quyền truy cập dataset nguồn.")
    print("=" * 80 + "\n")

def cmd_status(args):
    mgr = AccountsManager()
    account_id = args.account or mgr.get_default_account_id()
    acc = mgr.get_account(account_id)
    if not acc:
        print(f"[X] Không tìm thấy tài khoản '{account_id}'")
        sys.exit(1)
        
    username, _ = mgr.resolve_credentials(acc)
    executor = mgr.get_executor(account_id)

    kernel_id = args.kernel
    if not kernel_id:
        notebook_type = args.notebook or "mean_teacher"
        builder = NotebookBuilder()
        spec = builder.get_notebook_spec(notebook_type)
        slug = spec.get("slug", "kaggle-bhsd-mean-teacher-dual-gpu")
        kernel_id = f"{username}/{slug}"

    print(f"[*] Đang kiểm tra trạng thái kernel: {kernel_id}...")
    status = executor.get_status(kernel_id)
    print(f"[>] Trạng thái: {status}")

def cmd_log(args):
    mgr = AccountsManager()
    acc = mgr.get_account(args.account)
    if not acc:
        print(f"[X] Không tìm thấy tài khoản với định danh: {args.account}")
        sys.exit(1)
    account_id = acc.get("id", args.account)
    username, _ = mgr.resolve_credentials(acc)
    executor = mgr.get_executor(account_id)

    kernel_id = args.kernel
    if not kernel_id:
        notebook_type = args.notebook or "mean_teacher"
        builder = NotebookBuilder()
        spec = builder.get_notebook_spec(notebook_type)
        slug = spec.get("slug", "kaggle-bhsd-mean-teacher-dual-gpu")
        kernel_id = f"{username}/{slug}"
    else:
        slug = kernel_id.split("/")[-1]

    print(f"[*] Đang kéo log từ Kaggle cho kernel: {kernel_id}...")
    ok, content = executor.get_log(kernel_id)
    if not ok:
        print(f"[X] {content}")
        sys.exit(1)

    if args.output:
        out_path = Path(args.output)
    else:
        logs_dir = PROJECT_ROOT / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        out_path = logs_dir / f"{slug}.log"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)

    lines = content.splitlines()
    print(f"[✓] Đã lưu log thành công: {out_path} ({len(lines):,} dòng, {len(content):,} bytes)")

    tail_n = args.tail if args.tail is not None else 25
    if tail_n > 0 and lines:
        print(f"\n--- {min(tail_n, len(lines))} DÒNG CUỐI CỦA LOG ---")
        for line in lines[-tail_n:]:
            print(line)
        print("=" * 60)

def cmd_build(args):
    mgr = AccountsManager()
    builder = NotebookBuilder()
    notebook_type = args.notebook or "mean_teacher"
    username = args.username or "dry_run_user"
    default_setting = NOTEBOOK_TYPE_TO_METHOD.get(notebook_type, (None, "default"))[1]
    render_options = NotebookRenderOptions.from_cli_args(args, default_setting=default_setting)
    embed_local_patches = bool(getattr(args, "embed_local_patches", False))
    task, setting = render_options.task, render_options.setting

    print("\n" + "=" * 80)
    print(f"BUILD & VALIDATE NOTEBOOK '{notebook_type.upper()}' CỤC BỘ (DRY-RUN)")
    print(f"Target Username: {username}")
    if task:
        print(f"Task:            [✓ {task.upper()}]")
    if setting:
        print(f"Setting:         [✓ {setting.upper()}]")
    print("=" * 80)

    acc = mgr.get_account(username)
    wandb_key = mgr.resolve_wandb_key(acc, cli_key=getattr(args, 'wandb_key', None))
    if wandb_key:
        print(f"[*] W&B Cloud:   [✓ Đã nạp API Key thành công (Key: {wandb_key[:12]}...)]")
    else:
        print("[!] W&B Cloud:   [Chưa cấu hình API Key - Sẽ chạy offline nếu không có Kaggle Secrets]")

    hf_token = mgr.resolve_hf_token(acc, cli_token=getattr(args, 'hf_token', None))
    if hf_token:
        print(f"[*] HF Hub:      [✓ Đã nạp HF Token thành công (Token: {hf_token[:10]}...)]")
    else:
        print("[!] HF Hub:      [Chưa cấu hình HF Token - Checkpoint có thể không được upload lên HF]")

    hf_repo_id = mgr.resolve_hf_repo_id(acc, cli_repo_id=getattr(args, 'hf_repo_id', None))
    if hf_repo_id:
        print(f"[*] HF Repo:     [✓ Đã nạp HF_REPO_ID: {hf_repo_id}]")
    else:
        print("[!] HF Repo:     [Chưa cấu hình HF_REPO_ID - Thiết lập trong .env, accounts.json hoặc Kaggle Secrets]")

    if embed_local_patches:
        print("[!] WARNING: --embed-local-patches enabled; uncommitted local files will be embedded (experimental testing only).")

    bundle_dir = builder.build_bundle(
        notebook_type=notebook_type,
        target_username=username,
        custom_slug=args.slug,
        custom_title=args.title,
        custom_datasets=[args.dataset] if args.dataset else None,
        enable_gpu=not args.no_gpu,
        wandb_key=wandb_key,
        hf_token=hf_token,
        hf_repo_id=hf_repo_id,
        resume_run=getattr(args, "resume_run", None),
        resume_checkpoint=getattr(args, "resume_checkpoint", None),
        resume_mode=getattr(args, "resume_mode", None),
        render_options=render_options,
        embed_local_patches=embed_local_patches,
    )

    metadata_file = bundle_dir / "kernel-metadata.json"
    if not metadata_file.exists():
        print(f"[X] Lỗi: kernel-metadata.json không tồn tại trong {bundle_dir}")
        sys.exit(1)

    with open(metadata_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    required_keys = ["id", "code_file", "language", "kernel_type", "is_private", "enable_gpu"]
    for k in required_keys:
        if k not in meta:
            print(f"[X] Metadata thiếu key bắt buộc: {k}")
            sys.exit(1)

    code_path = bundle_dir / meta["code_file"]
    if not code_path.exists():
        print(f"[X] File notebook không tồn tại: {code_path}")
        sys.exit(1)

    with open(code_path, "r", encoding="utf-8") as f:
        nb_data = json.load(f)
        if "cells" not in nb_data:
            print("[X] Notebook JSON không hợp lệ (thiếu cells)")
            sys.exit(1)

    # Validate Python code syntax and secrets in all code cells
    secret_patterns = [r"KGAT_[a-f0-9]{32}"]
    for idx, cell in enumerate(nb_data.get("cells", [])):
        if cell.get("cell_type") == "code":
            raw_src = cell.get("source", "")
            source = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
            # Check for embedded credentials
            for pat in secret_patterns:
                if re.search(pat, source):
                    print(f"[X] Phát hiện token nhạy cảm trong cell code #{idx}!")
                    sys.exit(1)
            # Filter IPython magics and shell commands (!pip, %cd, %%writefile, etc.)
            clean_lines = []
            for line in source.splitlines():
                stripped = line.strip()
                if stripped.startswith(('!', '%')):
                    indent = len(line) - len(line.lstrip())
                    clean_lines.append(" " * indent + "pass  # " + stripped)
                else:
                    clean_lines.append(line)
            py_code = "\n".join(clean_lines)
            try:
                ast.parse(py_code)
            except SyntaxError as e:
                print(f"[X] Lỗi cú pháp Python trong cell code #{idx}: {e}")
                sys.exit(1)

    print(f"[✓ HỢP LỆ] Bundle xây dựng thành công tại: {bundle_dir}")
    print(f"    Kernel ID:   {meta.get('id')}")
    print(f"    Code File:   {meta.get('code_file')} ({len(nb_data.get('cells', []))} cells)")
    print(f"    GPU Enabled: {meta.get('enable_gpu')}")
    print("=" * 80 + "\n")

def main():
    parser = argparse.ArgumentParser(
        description="MedSSL-BHSD Kaggle Controller: Quản lý đa tài khoản & submit notebook Kaggle chuyên nghiệp",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", help="Lệnh cần thực hiện")

    # Subcommand: account
    parser_acc = subparsers.add_parser("account", help="Quản lý tài khoản Kaggle")
    sub_acc = parser_acc.add_subparsers(dest="acc_command")
    
    sub_acc.add_parser("list", help="Liệt kê danh sách tài khoản")
    
    test_acc = sub_acc.add_parser("test", help="Kiểm tra kết nối và tính hợp lệ của tài khoản")
    test_acc.add_argument("--account", "-a", help="ID hoặc slug tài khoản cụ thể cần test")
    
    add_acc = sub_acc.add_parser("add", help="Thêm mới hoặc cập nhật tài khoản")
    add_acc.add_argument("--id", required=True, help="ID tài khoản (ví dụ: 3)")
    add_acc.add_argument("--username", "-u", required=True, help="Kaggle username")
    add_acc.add_argument("--key", "-k", required=True, help="Kaggle API Key (KGAT_...)")
    add_acc.add_argument("--name", "-n", help="Tên hiển thị dễ nhớ")
    add_acc.add_argument("--slug", "-s", help="Slug viết tắt (ví dụ: user3)")
    add_acc.add_argument("--desc", "-d", help="Mô tả bổ sung")
    add_acc.add_argument("--wandb-key", "-w", help="W&B API Key riêng (tùy chọn; mặc định sẽ dùng default_wandb_key của hệ thống)")
    add_acc.add_argument("--dataset-owner", help="Owner của dataset nguồn (mặc định thnhnguynvncng)")

    # Subcommand: build
    parser_build = subparsers.add_parser("build", help="Xây dựng và kiểm tra tính hợp lệ của bundle notebook cục bộ (không gọi mạng)")
    parser_build.add_argument("--notebook", "-n", default="mean_teacher", help="Loại notebook ('mean_teacher', 'pick', 'lefed', 'swdl', 'supervised', 'supervised_vnet', 'supervised_vnet_v2', 'supervised_vnet7_plain', 'supervised_vnet5_plain', 'supervised_vnet5_res')")
    parser_build.add_argument("--task", "-t", choices=["multiclass", "binary"], default="multiclass", help="Loại task ('multiclass' hoặc 'binary')")
    parser_build.add_argument("--username", "-u", default="dry_run_user", help="Username giả định để build metadata")
    parser_build.add_argument("--slug", help="Ghi đè slug của kernel")
    parser_build.add_argument("--title", help="Ghi đè title của notebook")
    parser_build.add_argument("--dataset", "-d", help="Ghi đè dataset source")
    parser_build.add_argument("--wandb-key", "-w", help="W&B API Key (wandb_v1_...) để cấu hình online")
    parser_build.add_argument("--hf-token", help="Hugging Face User Access Token (hf_...) để cấu hình cloud storage")
    parser_build.add_argument("--hf-repo-id", help="Hugging Face Model Repo ID (vd: username/BHSD_checkpoints)")
    parser_build.add_argument("--no-gpu", action="store_true", help="Vô hiệu hóa GPU")

    # Subcommand: push
    parser_push = subparsers.add_parser("push", help="Đẩy notebook lên Kaggle")
    parser_push.add_argument("--account", "-a", default="1", help="Tài khoản để submit (ID '1', '2' hoặc slug 'thanh', 'khanh')")
    parser_push.add_argument("--notebook", "-n", default="mean_teacher", help="Loại notebook ('mean_teacher', 'pick', 'lefed', 'swdl', 'supervised', 'supervised_vnet', 'supervised_vnet_v2', 'supervised_vnet7_plain', 'supervised_vnet5_plain', 'supervised_vnet5_res')")
    parser_push.add_argument("--task", "-t", choices=["multiclass", "binary"], default="multiclass", help="Loại task ('multiclass' hoặc 'binary')")
    parser_push.add_argument("--slug", help="Ghi đè slug của kernel trên Kaggle")
    parser_push.add_argument("--title", help="Ghi đè title của notebook")
    parser_push.add_argument("--dataset", "-d", help="Ghi đè dataset source (mặc định thnhnguynvncng/bhsd-fold0-optimal)")
    parser_push.add_argument("--wandb-key", "-w", help="W&B API Key (wandb_v1_...) để đồng bộ online")
    parser_push.add_argument("--hf-token", help="Hugging Face User Access Token (hf_...) để cấu hình cloud storage")
    parser_push.add_argument("--hf-repo-id", help="Hugging Face Model Repo ID (vd: username/BHSD_checkpoints)")
    parser_push.add_argument("--no-gpu", action="store_true", help="Vô hiệu hóa GPU")

    for command_parser in (parser_build, parser_push):
        command_parser.add_argument("--setting", choices=["default", "swdl", "fsl_aligned", "vnet", "vnet_swdl", "opt1_nnunet", "vnet_v2", "vnet_legacy", "vnet7_plain", "vnet5_plain", "vnet5_res", "vnet5", "unet3d", "mc_vnet5_plus", "unet3d_binary", "unetr", "nnunet_v2_auto"], default="default",
                                    help="Cấu hình hyperparameter: 'default', 'swdl', 'fsl_aligned', 'vnet', 'vnet_swdl', 'opt1_nnunet', 'vnet_v2', 'vnet_legacy', 'vnet7_plain', 'vnet5_plain', 'vnet5_res', 'vnet5', 'unet3d', 'mc_vnet5_plus', 'unet3d_binary', 'unetr', hoặc 'nnunet_v2_auto'")
        command_parser.add_argument("--labelnum", type=int, default=None,
                                    help="Số mẫu có nhãn (ví dụ: 8 cho 5%% của 154 mẫu; mặc định: 154)")
        command_parser.add_argument("--max-samples", type=int, default=None,
                                    help="Giới hạn tổng pool huấn luyện (ví dụ: 154 để bỏ 1,978 ca unlabeled; mặc định: 2200)")
        command_parser.add_argument("--labeled-sampling", choices=["first", "stratified"], default=None,
                                    help="Chiến lược chọn mẫu có nhãn: 'first' (mặc định) hoặc 'stratified' (cân bằng đủ 5 class)")
        command_parser.add_argument("--resume-run", help="Resume Mean Teacher run: ID hoặc entity/project/id")
        command_parser.add_argument("--resume-mode", choices=["same-run", "new-run"],
                                    help="W&B tracking mode (default same-run); requires --resume-run")
        command_parser.add_argument("--resume-checkpoint", choices=["latest", "best"],
                                    help="Checkpoint cloud để resume (mặc định latest); cần --resume-run")
        command_parser.add_argument(
            "--embed-local-patches",
            action="store_true",
            default=False,
            help=(
                "Opt-in experimental flag (requires --resume-run): embed local uncommitted "
                "core/config_parser.py, utils/wandb_manager.py, utils/hf_storage.py, and prepare_resume "
                "into the Kaggle bundle. Default is False (clean reproducible GIT_COMMIT execution)."
            ),
        )
        command_parser.add_argument("--max-iteration", type=int, default=None,
                                    help="Ghi đè số iteration tối đa (vd 9994)")
        command_parser.add_argument("--lr-max-iteration", type=int, default=None,
                                    help="Ghi đè max_iteration dùng riêng cho lịch LR (vd 25000)")
        command_parser.add_argument("--base-lr", type=float, default=None,
                                    help="Ghi đè base_lr (vd 0.01, 0.02, 0.005)")
        command_parser.add_argument("--batch-size", type=int, default=None,
                                    help="Ghi đè global batch_size (vd 4 hoặc 2)")
        command_parser.add_argument("--labeled-bs", type=int, default=None,
                                    help="Ghi đè labeled_bs (vd 4 hoặc 2)")
        command_parser.add_argument("--use-sync-bn", action="store_true",
                                    help="Bật SyncBatchNorm khi chạy DDP đa GPU")
        command_parser.add_argument("--single-gpu", action="store_true",
                                    help="Ép chạy đơn GPU (--gpu 0) thay vì DDP 2 GPU")
        command_parser.add_argument("--patch-size", default=None,
                                    help="Ghi đè data.patch_size và patch_size eval (vd: 32,192,192)")
        command_parser.add_argument("--has-residual", choices=["true", "false"], default=None,
                                    help="Ghi đè model.has_residual (true/false)")
        command_parser.add_argument("--has-dropout", choices=["true", "false"], default=None,
                                    help="Ghi đè model.has_dropout (true/false)")
        command_parser.add_argument("--normalization", choices=["batchnorm", "instancenorm", "groupnorm", "none"], default=None,
                                    help="Ghi đè model.normalization (dành cho 5-stage V-Net)")
        command_parser.add_argument("--foreground-prob", type=float, default=None,
                                    help="Ghi đè data.foreground_prob trong [0.0, 1.0] (vd: 0.33, 0.50, 0.66)")
        command_parser.add_argument("--loss-type", choices=["ce_dice", "focal_tversky"], default=None,
                                    help="Ghi đè method.loss_type ('ce_dice' hoặc 'focal_tversky')")
        command_parser.add_argument("--anisotropic-kernels", choices=["true", "false"], default=None,
                                    help="Ghi đè model.anisotropic_kernels (true/false)")
        command_parser.add_argument("--n-filters", type=int, default=None,
                                    help="Ghi đè model.n_filters cho 5-stage V-Net (vd: 16, 32)")
        command_parser.add_argument("--batch-dice", choices=["true", "false"], default=None,
                                    help="Ghi đè method.batch_dice (true/false)")
        command_parser.add_argument("--aug-preset", choices=["nnunet", "legacy"], default=None,
                                    help="Ghi đè data.aug_preset ('nnunet' hoặc 'legacy')")
        command_parser.add_argument("--extended-aug", choices=["true", "false"], default=None,
                                    help="Ghi đè data.extended_aug (true/false)")
        command_parser.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default=None,
                                    help="Ghi đè method.optimizer ('sgd', 'adam', 'adamw')")
        command_parser.add_argument("--lr-scheduler", choices=["poly", "cosine", "constant"], default=None,
                                    help="Ghi đè method.lr_scheduler ('poly', 'cosine', 'constant')")
        command_parser.add_argument("--warmup-iters", type=int, default=None,
                                    help="Ghi đè method.warmup_iters (vd: 500)")
        command_parser.add_argument("--run-name", default=None,
                                    help="Tên run đồng bộ 1:1 cho cả EXP_NAME và W&B run name (bỏ trống sẽ tự động sinh theo setting + flags)")
        command_parser.add_argument("--wandb-project", default=None,
                                    help="Ghi đè tên W&B project (vd: BHSD_FSL để gom chung tất cả các run FSL vào 1 project)")
        command_parser.add_argument("--override", action="append", default=None,
                                    help="Ghi đè tổng quát dạng KEY=VALUE (lặp được nhiều lần, vd: --override method.tversky_alpha=0.3)")

    # Subcommand: status
    parser_status = subparsers.add_parser("status", help="Kiểm tra trạng thái notebook đang chạy")
    parser_status.add_argument("--account", "-a", default="1", help="Tài khoản thực hiện kiểm tra")
    parser_status.add_argument("--notebook", "-n", default="mean_teacher", help="Loại notebook")
    parser_status.add_argument("--kernel", "-k", help="Định danh kernel đầy đủ (username/slug)")

    # Subcommand: log
    parser_log = subparsers.add_parser("log", help="Kéo riêng file log văn bản từ Kaggle về (nhẹ, nhanh, không tải checkpoint)")
    parser_log.add_argument("--account", "-a", default="1", help="Tài khoản (ID hoặc slug, mặc định: 1)")
    parser_log.add_argument("--notebook", "-n", default="mean_teacher", help="Loại notebook ('mean_teacher', 'pick', 'supervised', 'supervised_vnet', 'supervised_vnet_v2', 'supervised_vnet7_plain', 'supervised_vnet5_plain', 'supervised_vnet5_res')")
    parser_log.add_argument("--kernel", "-k", help="Định danh kernel đầy đủ (username/slug)")
    parser_log.add_argument("--output", "-o", help="Đường dẫn file đích để lưu log (mặc định: logs/<kernel_slug>.log)")
    parser_log.add_argument("--tail", "-t", type=int, default=25, help="Số dòng cuối cần in ra màn hình sau khi tải (mặc định: 25, 0 để tắt)")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "account":
        if args.acc_command == "list" or not args.acc_command:
            cmd_account_list(args)
        elif args.acc_command == "test":
            cmd_account_test(args)
        elif args.acc_command == "add":
            cmd_account_add(args)
    elif args.command == "build":
        cmd_build(args)
    elif args.command == "push":
        cmd_push(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "log":
        cmd_log(args)

if __name__ == "__main__":
    main()
