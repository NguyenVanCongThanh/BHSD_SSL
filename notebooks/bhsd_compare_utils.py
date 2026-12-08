"""Utilities for forensic comparison of BHSD 2023 (Wendy-Fly/BHSD) and BHSD 2025 (mbhseg/mbhseg25).

Designed to be imported by notebooks/EDA_BHSD_2023_vs_2025_Comparison.ipynb.
Uses only standard scientific Python libraries (numpy, scipy, nibabel, pandas, matplotlib, huggingface_hub).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from huggingface_hub import hf_hub_download
from scipy import ndimage

CLASS_NAMES: Dict[int, str] = {
    0: "BG",
    1: "EDH",
    2: "IPH",
    3: "IVH",
    4: "SAH",
    5: "SDH",
}

CLASS_FULL_NAMES: Dict[int, str] = {
    0: "Background",
    1: "Epidural (EDH)",
    2: "Intraparenchymal (IPH)",
    3: "Intraventricular (IVH)",
    4: "Subarachnoid (SAH)",
    5: "Subdural (SDH)",
}

# Distinct high-contrast palette for multi-class CT overlays (classes 1..5)
CLASS_COLORS: Dict[int, Tuple[float, float, float, float]] = {
    0: (0.0, 0.0, 0.0, 0.0),
    1: (1.0, 0.25, 0.25, 0.65),   # EDH: Red
    2: (0.20, 0.85, 0.30, 0.65),  # IPH: Green
    3: (0.20, 0.60, 1.00, 0.65),  # IVH: Blue
    4: (1.00, 0.85, 0.15, 0.65),  # SAH: Yellow
    5: (0.90, 0.30, 0.95, 0.65),  # SDH: Magenta
}

REMOTE_ZIP_URLS: Dict[str, str] = {
    "2023_unlabel_1980": "https://huggingface.co/datasets/Wendy-Fly/BHSD/resolve/main/unlabel_1980.zip",
    "2025_case_label_1980": "https://huggingface.co/datasets/mbhseg/mbhseg25/resolve/main/MBH_Train_2025_case-label.zip",
}

HF_DOWNLOAD_SPECS: List[Tuple[str, str, str, str]] = [
    ("Wendy-Fly/BHSD", "main", "dataset.json", "bhsd2023"),
    ("Wendy-Fly/BHSD", "main", "label_192.zip", "bhsd2023"),
    ("Wendy-Fly/BHSD", "main", "FirstStage_test.zip", "bhsd2023"),
    ("mbhseg/mbhseg25", "main", "MBH_Train_2025_voxel-label.zip", "bhsd2025"),
    ("mbhseg/mbhseg25", "valset", "MBH_Val_2025_voxel-label.zip", "bhsd2025"),
]

HF_LARGE_SPECS: List[Tuple[str, str, str, str]] = [
    ("Wendy-Fly/BHSD", "main", "unlabel_1980.zip", "bhsd2023"),
    ("mbhseg/mbhseg25", "main", "MBH_Train_2025_case-label.zip", "bhsd2025"),
]


# ---------------------------------------------------------------------------
# Download & Extraction Helpers
# ---------------------------------------------------------------------------

def ensure_hf_downloads(
    raw_root: str | Path,
    download_large_archives: bool = False,
    extract: bool = True,
) -> Dict[str, Path]:
    """Download required archives from Hugging Face (cached/idempotent) and extract voxel-label zips."""
    raw_root = Path(raw_root)
    raw_root.mkdir(parents=True, exist_ok=True)

    specs = list(HF_DOWNLOAD_SPECS)
    if download_large_archives:
        specs.extend(HF_LARGE_SPECS)

    paths: Dict[str, Path] = {}
    for repo_id, revision, filename, subdir in specs:
        out_dir = raw_root / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / filename
        if not target.exists():
            print(f"[HF] Downloading {repo_id}@{revision}:{filename} -> {out_dir}")
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                repo_type="dataset",
                local_dir=str(out_dir),
            )
        else:
            print(f"[HF] Cached: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        paths[f"{subdir}/{filename}"] = target

    if extract:
        extracted_root = raw_root / "extracted"
        extracted_root.mkdir(parents=True, exist_ok=True)
        zip_targets = [
            ("bhsd2023/label_192.zip", extracted_root / "bhsd2023_label_192"),
            ("bhsd2023/FirstStage_test.zip", extracted_root / "bhsd2023_FirstStage_test"),
            ("bhsd2025/MBH_Train_2025_voxel-label.zip", extracted_root / "bhsd2025_train_voxel"),
            ("bhsd2025/MBH_Val_2025_voxel-label.zip", extracted_root / "bhsd2025_val_voxel"),
        ]
        for key, dest in zip_targets:
            sentinel = dest / ".extracted_ok"
            if sentinel.exists():
                print(f"[ZIP] Already extracted: {dest}")
            else:
                dest.mkdir(parents=True, exist_ok=True)
                print(f"[ZIP] Extracting {paths[key].name} -> {dest}")
                with zipfile.ZipFile(paths[key], "r") as zf:
                    members = [m for m in zf.namelist() if not m.startswith("__MACOSX")]
                    zf.extractall(dest, members=members)
                sentinel.write_text("ok\n", encoding="utf-8")
            paths[f"extracted/{dest.name}"] = dest

    return paths


# ---------------------------------------------------------------------------
# Remote ZIP (HTTP Range) Inspector — no need to download 31 GB!
# ---------------------------------------------------------------------------

def _parse_zip64_extra(extra: bytes, comp_sz: int, uncomp_sz: int, rel_off: int) -> Tuple[int, int, int]:
    """Parse ZIP64 extended information extra field (tag 0x0001) when 32-bit fields overflow."""
    pos = 0
    while pos + 4 <= len(extra):
        tag, length = struct.unpack_from("<HH", extra, pos)
        pos += 4
        if tag == 0x0001:
            epos = pos
            if uncomp_sz == 0xFFFFFFFF and epos + 8 <= pos + length:
                (uncomp_sz,) = struct.unpack_from("<Q", extra, epos)
                epos += 8
            if comp_sz == 0xFFFFFFFF and epos + 8 <= pos + length:
                (comp_sz,) = struct.unpack_from("<Q", extra, epos)
                epos += 8
            if rel_off == 0xFFFFFFFF and epos + 8 <= pos + length:
                (rel_off,) = struct.unpack_from("<Q", extra, epos)
                epos += 8
            break
        pos += length
    return comp_sz, uncomp_sz, rel_off


def list_remote_zip_entries(url: str, timeout: int = 30) -> List[Dict[str, Any]]:
    """Read the Central Directory of a remote ZIP/ZIP64 file via HTTP Range requests."""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total_size = int(resp.headers["Content-Length"])

    tail_size = min(total_size, 65557)
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={total_size - tail_size}-{total_size - 1}"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        tail = resp.read()

    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError(f"ZIP EOCD signature not found in {url}")

    z64_loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
    if z64_loc_pos != -1:
        _, _, z64_eocd_offset, _ = struct.unpack("<4sIQI", tail[z64_loc_pos : z64_loc_pos + 20])
        req = urllib.request.Request(
            url, headers={"Range": f"bytes={z64_eocd_offset}-{z64_eocd_offset + 55}"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            z64 = resp.read()
        cd_size, cd_offset = struct.unpack("<QQ", z64[40:56])
    else:
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack(
            "<4sHHHHIIH", tail[eocd_pos : eocd_pos + 22]
        )

    req = urllib.request.Request(
        url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cd_data = resp.read()

    entries: List[Dict[str, Any]] = []
    pos = 0
    while pos + 46 <= len(cd_data):
        if cd_data[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _sig,
            _ver_made,
            _ver_need,
            _flag,
            comp_type,
            _mtime,
            _mdate,
            crc32,
            comp_sz,
            uncomp_sz,
            fn_len,
            ex_len,
            cm_len,
            _disk,
            _iattr,
            _eattr,
            rel_off,
        ) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd_data, pos)
        fn_start = pos + 46
        ex_start = fn_start + fn_len
        filename = cd_data[fn_start:ex_start].decode("utf-8", errors="replace")
        extra = cd_data[ex_start : ex_start + ex_len]
        if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or rel_off == 0xFFFFFFFF:
            comp_sz, uncomp_sz, rel_off = _parse_zip64_extra(extra, comp_sz, uncomp_sz, rel_off)
        entries.append(
            {
                "filename": filename,
                "crc32": crc32,
                "compressed_size": comp_sz,
                "uncompressed_size": uncomp_sz,
                "compress_type": comp_type,
                "local_header_offset": rel_off,
            }
        )
        pos = ex_start + ex_len + cm_len
    return entries


def extract_remote_zip_file(url: str, entry: Dict[str, Any], timeout: int = 30) -> bytes:
    """Extract a single file from a remote ZIP archive using HTTP Range requests."""
    offset = int(entry["local_header_offset"])
    # Fetch local file header (30 bytes)
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{offset + 29}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        lh = resp.read()
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local file header at offset {offset}")
    fn_len, ex_len = struct.unpack_from("<HH", lh, 26)
    data_start = offset + 30 + fn_len + ex_len
    comp_sz = int(entry["compressed_size"])
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={data_start}-{data_start + comp_sz - 1}"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()

    comp_type = int(entry["compress_type"])
    if comp_type == 0:  # stored
        data = raw_bytes
    elif comp_type == 8:  # deflate
        data = zlib.decompress(raw_bytes, -zlib.MAX_WBITS)
    else:
        raise NotImplementedError(f"Unsupported ZIP compression method: {comp_type}")
    return data


# ---------------------------------------------------------------------------
# Dataset Discovery (handles actual extracted layouts)
# ---------------------------------------------------------------------------

def normalize_case_id(name: str) -> str:
    """Strip .nii.gz / .nii extensions and folder prefixes to get canonical case ID."""
    base = Path(name).name
    if base.endswith(".nii.gz"):
        return base[:-7]
    if base.endswith(".nii"):
        return base[:-4]
    return base


def discover_bhsd2023(raw_root: str | Path) -> Dict[str, Any]:
    """Discover extracted BHSD 2023 images, labels, FirstStage_test, and dataset.json splits."""
    raw_root = Path(raw_root)
    ext_192 = raw_root / "extracted" / "bhsd2023_label_192"
    ext_fs = raw_root / "extracted" / "bhsd2023_FirstStage_test"
    ds_json_path = raw_root / "bhsd2023" / "dataset.json"

    # Find images/ and ground truths/
    img_dir = next(ext_192.rglob("images"), None)
    gt_dir = next(ext_192.rglob("ground truths"), None)
    if img_dir is None or gt_dir is None:
        raise FileNotFoundError(f"Could not find images/ and ground truths/ under {ext_192}")

    images = {normalize_case_id(p.name): p for p in sorted(img_dir.glob("*.nii*"))}
    labels = {normalize_case_id(p.name): p for p in sorted(gt_dir.glob("*.nii*"))}
    all_ids = sorted(set(images) | set(labels))
    cases_192 = {
        cid: {"image": images.get(cid), "label": labels.get(cid)}
        for cid in all_ids
    }

    fs_cases = {
        normalize_case_id(p.name): p
        for p in sorted(ext_fs.rglob("*.nii*"))
        if not p.name.startswith(".")
    }

    dataset_json = json.loads(ds_json_path.read_text(encoding="utf-8")) if ds_json_path.exists() else {}
    split_train = {
        normalize_case_id(item["image"] if isinstance(item, dict) else item)
        for item in dataset_json.get("training", [])
    }
    split_test = {
        normalize_case_id(item["image"] if isinstance(item, dict) else item)
        for item in dataset_json.get("test", [])
    }

    return {
        "cases_192": cases_192,
        "first_stage_test": fs_cases,
        "dataset_json": dataset_json,
        "json_train_ids": split_train,
        "json_test_ids": split_test,
    }


def _scan_mbh2025_dir(root_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Scan a BHSD 2025 directory containing per-case folders with image.nii.gz and label_annot_k.nii.gz."""
    cases: Dict[str, Dict[str, Any]] = {}
    annot_re = re.compile(r"label_(annot_\d+)\.nii(\.gz)?$")
    for img_path in sorted(root_dir.rglob("image.nii*")):
        case_dir = img_path.parent
        cid = case_dir.name
        annots: Dict[str, Path] = {}
        for f in sorted(case_dir.glob("label_annot_*.nii*")):
            m = annot_re.match(f.name)
            if m:
                annots[m.group(1)] = f
        cases[cid] = {"image": img_path, "annots": annots}
    return cases


def discover_bhsd2025(raw_root: str | Path) -> Dict[str, Any]:
    """Discover extracted BHSD 2025 train (192) and val (48) multi-rater cases."""
    raw_root = Path(raw_root)
    train_root = raw_root / "extracted" / "bhsd2025_train_voxel"
    val_root = raw_root / "extracted" / "bhsd2025_val_voxel"
    return {
        "train_cases": _scan_mbh2025_dir(train_root),
        "val_cases": _scan_mbh2025_dir(val_root),
    }


# ---------------------------------------------------------------------------
# Image & Mask Comparison Metrics
# ---------------------------------------------------------------------------

def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_nifti_mask(path: str | Path) -> Tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(str(path))
    arr = np.rint(np.asanyarray(img.dataobj)).astype(np.int16)
    return arr, img


def compare_nifti_images(path_a: str | Path, path_b: str | Path) -> Dict[str, Any]:
    """Compare two NIfTI CT volumes across file hash, header metadata, and voxel arrays."""
    sha_a = sha256_file(path_a)
    sha_b = sha256_file(path_b)
    img_a = nib.load(str(path_a))
    img_b = nib.load(str(path_b))

    shape_a, shape_b = img_a.shape, img_b.shape
    zooms_a = tuple(round(float(z), 5) for z in img_a.header.get_zooms()[:3])
    zooms_b = tuple(round(float(z), 5) for z in img_b.header.get_zooms()[:3])
    aff_diff = float(np.max(np.abs(img_a.affine - img_b.affine)))
    ax_a = "".join(nib.aff2axcodes(img_a.affine))
    ax_b = "".join(nib.aff2axcodes(img_b.affine))

    arr_a = np.asanyarray(img_a.dataobj)
    arr_b = np.asanyarray(img_b.dataobj)

    if shape_a == shape_b:
        arr_equal = bool(np.array_equal(arr_a, arr_b))
        max_vox_diff = 0.0 if arr_equal else float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64))))
        arr_equal_flipy = bool(np.array_equal(arr_a[:, ::-1, :], arr_b))
        max_vox_diff_flipy = (
            0.0 if arr_equal_flipy
            else float(np.max(np.abs(arr_a[:, ::-1, :].astype(np.float64) - arr_b.astype(np.float64))))
        )
    else:
        arr_equal = False
        max_vox_diff = float("nan")
        arr_equal_flipy = False
        max_vox_diff_flipy = float("nan")

    # Detect gantry tilt (non-zero off-diagonal terms in 3x3 rotation/shear submatrix)
    rot_a = img_a.affine[:3, :3]
    off_diag_a = float(np.max(np.abs(rot_a - np.diag(np.diag(rot_a)))))
    has_gantry_tilt = off_diag_a > 1e-3

    return {
        "sha256_equal": sha_a == sha_b,
        "shape_a": shape_a,
        "shape_b": shape_b,
        "shape_equal": shape_a == shape_b,
        "zooms_a": zooms_a,
        "zooms_b": zooms_b,
        "zooms_equal": zooms_a == zooms_b,
        "affine_max_diff": aff_diff,
        "affine_close": bool(np.allclose(img_a.affine, img_b.affine, atol=1e-4)),
        "axcodes_a": ax_a,
        "axcodes_b": ax_b,
        "axcodes_equal": ax_a == ax_b,
        "has_gantry_tilt": has_gantry_tilt,
        "off_diag_max_a": off_diag_a,
        "dtype_a": str(arr_a.dtype),
        "dtype_b": str(arr_b.dtype),
        "array_equal": arr_equal,
        "max_voxel_diff": max_vox_diff,
        "array_equal_flipY": arr_equal_flipy,
        "max_voxel_diff_flipY": max_vox_diff_flipy,
        "min_a": float(np.min(arr_a)),
        "max_a": float(np.max(arr_a)),
        "min_b": float(np.min(arr_b)),
        "max_b": float(np.max(arr_b)),
    }


def align_mask_2023_to_2025(
    img_m23: nib.Nifti1Image,
    img_m25_ref: nib.Nifti1Image,
) -> Tuple[np.ndarray, str]:
    """Align BHSD 2023 mask into BHSD 2025 voxel grid.

    - If shapes match and orientation flips Y (LAS -> LPS), uses exact lossless Y-axis flip.
    - If shapes match and orientations match, uses raw array directly.
    - If shapes differ (gantry-tilt reconstruction difference), resamples with nearest-neighbor (order=0).
    """
    m23 = np.rint(np.asanyarray(img_m23.dataobj)).astype(np.int16)
    ax23 = "".join(nib.aff2axcodes(img_m23.affine))
    ax25 = "".join(nib.aff2axcodes(img_m25_ref.affine))

    if m23.shape == img_m25_ref.shape:
        if ax23 == ax25:
            return m23, "exact_direct"
        if ax23[0] == ax25[0] and ax23[2] == ax25[2] and ax23[1] != ax25[1]:
            return m23[:, ::-1, :].copy(), "exact_flipY"
        # General axis reorientation if needed
        res = resample_from_to(img_m23, img_m25_ref, order=0)
        return np.rint(np.asanyarray(res.dataobj)).astype(np.int16), f"resample_{ax23}_to_{ax25}"

    # Different shapes (e.g. gantry tilt Z-slice difference) -> nearest-neighbor resample into 2025 grid
    res = resample_from_to(img_m23, img_m25_ref, order=0)
    return np.rint(np.asanyarray(res.dataobj)).astype(np.int16), "affine_resample_nn"


def _dice_bool(a: np.ndarray, b: np.ndarray) -> float:
    sa = int(np.count_nonzero(a))
    sb = int(np.count_nonzero(b))
    if sa == 0 and sb == 0:
        return 1.0
    inter = int(np.count_nonzero(a & b))
    return (2.0 * inter) / (sa + sb)


def compare_masks(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    num_classes: int = 6,
    compute_boundary: bool = False,
) -> Dict[str, Any]:
    """Compute exact, binary, per-class, macro Dice, and confusion matrix between two 3D label masks."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Mask shape mismatch: {mask_a.shape} vs {mask_b.shape}")

    diff_mask = mask_a != mask_b
    diff_voxels = int(np.count_nonzero(diff_mask))
    exact_equal = diff_voxels == 0

    fg_a = mask_a > 0
    fg_b = mask_b > 0
    fg_union = fg_a | fg_b
    fg_union_voxels = int(np.count_nonzero(fg_union))
    fg_inter_voxels = int(np.count_nonzero(fg_a & fg_b))

    binary_dice = _dice_bool(fg_a, fg_b)
    binary_iou = 1.0 if fg_union_voxels == 0 else fg_inter_voxels / fg_union_voxels
    fg_diff_ratio = 0.0 if fg_union_voxels == 0 else diff_voxels / fg_union_voxels

    per_class_dice: Dict[int, float] = {}
    present_dices: List[float] = []
    for c in range(1, num_classes):
        ca = mask_a == c
        cb = mask_b == c
        sa = int(np.count_nonzero(ca))
        sb = int(np.count_nonzero(cb))
        if sa == 0 and sb == 0:
            per_class_dice[c] = float("nan")
        else:
            d = (2.0 * int(np.count_nonzero(ca & cb))) / (sa + sb)
            per_class_dice[c] = d
            present_dices.append(d)

    macro_dice = 1.0 if not present_dices else float(np.mean(present_dices))
    same_fg_diff_class = (binary_dice == 1.0) and (not exact_equal)

    # 6x6 confusion matrix (clipped to 0..num_classes-1 for safety)
    a_clip = np.clip(mask_a.ravel(), 0, num_classes - 1)
    b_clip = np.clip(mask_b.ravel(), 0, num_classes - 1)
    cm = np.bincount(a_clip * num_classes + b_clip, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )

    boundary_diff_fraction = float("nan")
    if compute_boundary and diff_voxels > 0:
        # Check what fraction of differing voxels sit within 1-voxel shell of mask_b's foreground boundary
        struct3d = ndimage.generate_binary_structure(3, 1)
        dil = ndimage.binary_dilation(fg_b, structure=struct3d)
        ero = ndimage.binary_erosion(fg_b, structure=struct3d)
        shell = dil ^ ero
        boundary_diff_fraction = float(np.count_nonzero(diff_mask & shell) / diff_voxels)

    return {
        "exact_equal": exact_equal,
        "diff_voxels": diff_voxels,
        "fg_a_voxels": int(np.count_nonzero(fg_a)),
        "fg_b_voxels": int(np.count_nonzero(fg_b)),
        "fg_union_voxels": fg_union_voxels,
        "fg_diff_ratio": fg_diff_ratio,
        "binary_dice": binary_dice,
        "binary_iou": binary_iou,
        "macro_dice": macro_dice,
        "per_class_dice": per_class_dice,
        "same_fg_diff_class": same_fg_diff_class,
        "boundary_diff_fraction": boundary_diff_fraction,
        "confusion_matrix": cm,
    }


def build_consensus_masks(
    masks_dict: Dict[str, np.ndarray],
    num_classes: int = 6,
) -> Dict[str, np.ndarray]:
    """Construct Majority Vote (strict & fg-tiebreak), Binary Union, and Binary Intersection masks."""
    keys = sorted(masks_dict.keys())
    stack = np.stack([masks_dict[k] for k in keys], axis=0)  # (R, H, W, D)
    n_raters = stack.shape[0]
    shape = stack.shape[1:]

    # Voxel-wise counts per class (num_classes, H, W, D)
    counts = np.zeros((num_classes,) + shape, dtype=np.uint8)
    for c in range(num_classes):
        counts[c] = np.sum(stack == c, axis=0, dtype=np.uint8)

    # Strict majority (> n_raters / 2); otherwise background (0)
    max_cnt = np.max(counts, axis=0)
    argmax_cls = np.argmax(counts, axis=0).astype(np.int16)
    majority_strict = np.where(max_cnt > (n_raters / 2.0), argmax_cls, 0).astype(np.int16)

    # Foreground-favoring majority: if foreground votes >= n_raters/2, pick highest-vote foreground class
    fg_counts = counts[1:]  # (5, H, W, D)
    fg_total = np.sum(fg_counts, axis=0)
    fg_best_cls = (np.argmax(fg_counts, axis=0) + 1).astype(np.int16)
    majority_fg = np.where(fg_total >= (n_raters / 2.0), fg_best_cls, 0).astype(np.int16)

    union_bin = (fg_total > 0).astype(np.int16)
    inter_bin = (fg_total == n_raters).astype(np.int16)

    return {
        "majority_strict": majority_strict,
        "majority_fg": majority_fg,
        "union_binary": union_bin,
        "intersection_binary": inter_bin,
    }


def check_slice_level_mixing(
    mask_2023: np.ndarray,
    masks_2025: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Check whether 2D axial slices of mask_2023 individually match different 2025 annotators."""
    annot_names = sorted(masks_2025.keys())
    depth = mask_2023.shape[2]

    fg_slices = 0
    exact_matched_slices = 0
    per_annot_exact = {a: 0 for a in annot_names}
    unique_exact_winner = {a: 0 for a in annot_names}
    slice_best_annots: List[str] = []

    for z in range(depth):
        s23 = mask_2023[:, :, z]
        has_fg = np.any(s23 > 0) or any(np.any(masks_2025[a][:, :, z] > 0) for a in annot_names)
        if not has_fg:
            continue
        fg_slices += 1
        exact_hits = []
        best_a = annot_names[0]
        best_d = -1.0
        for a in annot_names:
            sa = masks_2025[a][:, :, z]
            if np.array_equal(s23, sa):
                exact_hits.append(a)
                per_annot_exact[a] += 1
            d = _dice_bool(s23 > 0, sa > 0)
            if d > best_d:
                best_d = d
                best_a = a
        if exact_hits:
            exact_matched_slices += 1
            if len(exact_hits) == 1:
                unique_exact_winner[exact_hits[0]] += 1
        slice_best_annots.append(best_a)

    # True slice-level mixing: >=2 distinct annotators uniquely own exact slices
    distinct_unique_winners = [a for a, cnt in unique_exact_winner.items() if cnt > 0]
    exact_slice_frac = 1.0 if fg_slices == 0 else exact_matched_slices / fg_slices

    return {
        "fg_slices": fg_slices,
        "exact_matched_slices": exact_matched_slices,
        "exact_slice_fraction": exact_slice_frac,
        "per_annot_exact_slices": per_annot_exact,
        "unique_exact_winner_slices": unique_exact_winner,
        "is_slice_mixed": (exact_slice_frac >= 0.95) and (len(distinct_unique_winners) >= 2),
    }


def classify_case_verdict(
    best_exact: bool,
    best_macro_dice: float,
    best_binary_dice: float,
    best_same_fg_diff_class: bool,
    consensus_macro_dice: float,
    is_slice_mixed: bool,
) -> str:
    """Assign a human-readable forensic verdict category to a single case."""
    if best_exact:
        return "Exact Match (3D)"
    if best_same_fg_diff_class:
        return "Exact FG / Relabeled Class"
    if is_slice_mixed:
        return "Slice-Mixed Exact"
    if best_macro_dice >= 0.99:
        return "Near-Exact (>=0.99 Dice)"
    if consensus_macro_dice >= 0.99 and consensus_macro_dice > best_macro_dice + 0.01:
        return "Consensus Match (>=0.99)"
    if best_macro_dice >= 0.95:
        return "High Similarity (0.95-0.99)"
    if best_binary_dice >= 0.95 and best_macro_dice < 0.90:
        return "High FG Match / Class Shift"
    return "Distinct / Divergent (<0.95)"


# ---------------------------------------------------------------------------
# Visualization Helper
# ---------------------------------------------------------------------------

def apply_brain_window(ct_slice: np.ndarray, wl: float = 40.0, ww: float = 80.0) -> np.ndarray:
    """Normalize CT Hounsfield Units to [0, 1] using standard brain window (WL=40, WW=80)."""
    lo = wl - ww / 2.0
    hi = wl + ww / 2.0
    return np.clip((ct_slice.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)


def mask_to_rgba(mask_2d: np.ndarray) -> np.ndarray:
    """Convert a 2D integer label slice (0..5) to an RGBA overlay image."""
    h, w = mask_2d.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for c, color in CLASS_COLORS.items():
        if c == 0:
            continue
        rgba[mask_2d == c] = color
    return rgba


def plot_case_forensic_panel(
    ct_vol: np.ndarray,
    mask_2023: np.ndarray,
    masks_2025: Dict[str, np.ndarray],
    case_id: str,
    best_annot: str,
    title_suffix: str = "",
    slice_idx: Optional[int] = None,
) -> plt.Figure:
    """Plot CT + BHSD 2023 + all available 2025 annotators + Diff-Map on the most informative slice."""
    if slice_idx is None:
        # Pick slice with largest diff against best_annot (or largest foreground if exact match)
        diff_per_z = np.sum(mask_2023 != masks_2025[best_annot], axis=(0, 1))
        if int(np.max(diff_per_z)) > 0:
            slice_idx = int(np.argmax(diff_per_z))
        else:
            fg_per_z = np.sum(mask_2023 > 0, axis=(0, 1))
            slice_idx = int(np.argmax(fg_per_z)) if int(np.max(fg_per_z)) > 0 else ct_vol.shape[2] // 2

    ct_win = np.rot90(apply_brain_window(ct_vol[:, :, slice_idx]))
    m23 = np.rot90(mask_2023[:, :, slice_idx])

    annot_keys = sorted(masks_2025.keys())
    n_cols = 2 + len(annot_keys) + 1  # CT, 2023, annot_1..k, Diff vs best
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.6), dpi=110)

    axes[0].imshow(ct_win, cmap="gray")
    axes[0].set_title(f"CT (z={slice_idx})")

    axes[1].imshow(ct_win, cmap="gray")
    axes[1].imshow(mask_to_rgba(m23))
    axes[1].set_title("BHSD 2023")

    for idx, ak in enumerate(annot_keys):
        ax = axes[2 + idx]
        ma = np.rot90(masks_2025[ak][:, :, slice_idx])
        ax.imshow(ct_win, cmap="gray")
        ax.imshow(mask_to_rgba(ma))
        star = " ★" if ak == best_annot else ""
        ax.set_title(f"2025 {ak}{star}")

    # Diff map: Green = agree FG, Red = only 2023, Blue = only 2025, Yellow = both FG but diff class
    mb = np.rot90(masks_2025[best_annot][:, :, slice_idx])
    diff_rgba = np.zeros(m23.shape + (4,), dtype=np.float32)
    both_fg = (m23 > 0) & (mb > 0)
    diff_rgba[both_fg & (m23 == mb)] = (0.15, 0.85, 0.25, 0.55)
    diff_rgba[(m23 > 0) & (mb == 0)] = (1.00, 0.15, 0.15, 0.80)
    diff_rgba[(m23 == 0) & (mb > 0)] = (0.15, 0.50, 1.00, 0.80)
    diff_rgba[both_fg & (m23 != mb)] = (1.00, 0.90, 0.00, 0.85)

    axes[-1].imshow(ct_win, cmap="gray")
    axes[-1].imshow(diff_rgba)
    axes[-1].set_title(f"Diff vs {best_annot}")

    for ax in axes:
        ax.axis("off")

    # Legend
    patches = [
        mpatches.Patch(color=CLASS_COLORS[c][:3], label=CLASS_NAMES[c])
        for c in range(1, 6)
    ]
    patches.extend([
        mpatches.Patch(color=(1.0, 0.15, 0.15), label="Diff: 2023 only"),
        mpatches.Patch(color=(0.15, 0.50, 1.0), label="Diff: 2025 only"),
        mpatches.Patch(color=(1.0, 0.90, 0.0), label="Diff: Class shift"),
    ])
    fig.legend(handles=patches, loc="lower center", ncol=8, fontsize=8, frameon=False)
    fig.suptitle(f"{case_id} {title_suffix}".strip(), fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    return fig


# ---------------------------------------------------------------------------
# Self-Tests (synthetic data verification)
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    """Verify metric functions on synthetic 3D masks."""
    shape = (16, 16, 6)
    a1 = np.zeros(shape, dtype=np.int16)
    a1[4:10, 4:10, 1:4] = 2  # IPH

    a2 = np.zeros(shape, dtype=np.int16)
    a2[4:10, 4:10, 1:4] = 5  # Same FG, relabeled SDH

    a3 = a1.copy()
    a3[10, 4:10, 2] = 2  # 1-voxel boundary expansion

    # 1. Exact match
    r_exact = compare_masks(a1, a1.copy())
    assert r_exact["exact_equal"] is True
    assert r_exact["binary_dice"] == 1.0
    assert r_exact["macro_dice"] == 1.0

    # 2. Same FG, different class
    r_shift = compare_masks(a1, a2)
    assert r_shift["exact_equal"] is False
    assert r_shift["binary_dice"] == 1.0
    assert r_shift["same_fg_diff_class"] is True
    assert r_shift["macro_dice"] == 0.0

    # 3. Boundary diff check
    r_bnd = compare_masks(a3, a1, compute_boundary=True)
    assert r_bnd["exact_equal"] is False
    assert r_bnd["boundary_diff_fraction"] == 1.0

    # 4. Consensus majority vote
    cons = build_consensus_masks({"annot_1": a1, "annot_2": a1, "annot_3": a1, "annot_4": a2})
    assert np.array_equal(cons["majority_strict"], a1)

    # 5. Slice-level mixing
    mixed = np.zeros(shape, dtype=np.int16)
    mixed[:, :, 1] = a1[:, :, 1]
    mixed[:, :, 2] = a2[:, :, 2]
    mixed[:, :, 3] = a1[:, :, 3]
    sm = check_slice_level_mixing(mixed, {"annot_1": a1, "annot_2": a2})
    assert sm["is_slice_mixed"] is True
    assert sm["exact_slice_fraction"] == 1.0

    print("All bhsd_compare_utils self-tests PASSED.")


if __name__ == "__main__":
    run_self_tests()
