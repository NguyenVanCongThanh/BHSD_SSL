#!/usr/bin/env python3
"""
Patch missing `target_spacing` HDF5 root attribute into preprocessed BHSD `.h5` files.

Preserves 100% of voxel arrays (`image`, `label`) and directory layout (`BHSD_fold0_optimal/`),
enabling physical-unit evaluation metrics (HD95 in mm, ASD in mm, FPV in mL) on preprocessed space.
"""

import argparse
import ast
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Sequence, Tuple


DEFAULT_TARGET_SPACING: Tuple[float, float, float] = (2.715, 0.488, 0.488)


def parse_spacing(raw: Sequence[float]) -> Tuple[float, float, float]:
    if len(raw) != 3:
        raise ValueError(f"Expected 3 spacing values (Z, Y, X), got {raw}")
    vals = tuple(float(x) for x in raw)
    if any(x <= 0 for x in vals):
        raise ValueError(f"Spacing values must be positive, got {vals}")
    return vals


def resolve_input_root(input_dir: Path) -> Tuple[Path, str]:
    """
    Locate the folder containing `data/*.h5` and return (dataset_root, relative_subfolder_name).
    Handles both `/kaggle/input/.../bhsd-fold0-optimal` (with nested `BHSD_fold0_optimal/`)
    and direct `/path/to/BHSD_fold0_optimal`.
    """
    if (input_dir / "data").is_dir():
        return input_dir, input_dir.name
    for child in sorted(input_dir.iterdir()):
        if child.is_dir() and (child / "data").is_dir():
            return child, child.name
    raise FileNotFoundError(
        f"Could not find a 'data/' directory containing .h5 files under {input_dir}"
    )


def patch_dataset(
    input_dir: Path,
    output_stage_dir: Path,
    target_spacing: Tuple[float, float, float] = DEFAULT_TARGET_SPACING,
    overwrite_existing: bool = False,
    verify_samples: int = 5,
) -> dict:
    import h5py
    import numpy as np

    src_root, subfolder_name = resolve_input_root(input_dir)
    dst_root = output_stage_dir / subfolder_name
    dst_data = dst_root / "data"
    dst_data.mkdir(parents=True, exist_ok=True)

    # 1. Copy all non-data files (split lists, manifests, READMEs, etc.) verbatim
    copied_meta_files = 0
    for item in sorted(src_root.iterdir()):
        if item.name == "data":
            continue
        dst_item = dst_root / item.name
        if item.is_dir():
            if dst_item.exists():
                shutil.rmtree(dst_item)
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)
        copied_meta_files += 1

    # 2. Copy and patch .h5 files without re-encoding image/label datasets
    h5_files = sorted((src_root / "data").glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found in {src_root / 'data'}")

    spacing_repr = repr(tuple(float(x) for x in target_spacing))
    patched_count = 0
    skipped_count = 0

    for idx, src_h5 in enumerate(h5_files, start=1):
        dst_h5 = dst_data / src_h5.name
        shutil.copy2(src_h5, dst_h5)
        os.chmod(dst_h5, 0o644)

        with h5py.File(dst_h5, "r+") as h5f:
            existing = h5f.attrs.get("target_spacing")
            if existing is None or overwrite_existing:
                h5f.attrs["target_spacing"] = spacing_repr
                patched_count += 1
            else:
                skipped_count += 1

        if idx % 250 == 0 or idx == len(h5_files):
            print(
                f"[Patch] {idx}/{len(h5_files)} files processed "
                f"(patched={patched_count}, kept_existing={skipped_count})",
                flush=True,
            )

    # 3. Verify integrity on a random sample of patched files
    sample_count = min(verify_samples, len(h5_files))
    rng = random.Random(1337)
    sampled = rng.sample(h5_files, sample_count)
    for src_h5 in sampled:
        dst_h5 = dst_data / src_h5.name
        with h5py.File(src_h5, "r") as f_src, h5py.File(dst_h5, "r") as f_dst:
            raw_attr = f_dst.attrs.get("target_spacing")
            if isinstance(raw_attr, bytes):
                raw_attr = raw_attr.decode("utf-8")
            parsed = tuple(float(x) for x in ast.literal_eval(str(raw_attr)))
            if parsed != target_spacing:
                raise AssertionError(
                    f"Spacing mismatch in {dst_h5.name}: got {parsed}, expected {target_spacing}"
                )
            for key in f_src.keys():
                if not np.array_equal(f_src[key][:], f_dst[key][:]):
                    raise AssertionError(f"Array '{key}' changed in {dst_h5.name}!")

    print(
        f"[OK] Verified {sample_count} sampled .h5 files: arrays bit-identical and "
        f"target_spacing={target_spacing}.",
        flush=True,
    )
    return {
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "subfolder_name": subfolder_name,
        "total_h5": len(h5_files),
        "patched": patched_count,
        "skipped": skipped_count,
        "copied_meta_files": copied_meta_files,
        "target_spacing": list(target_spacing),
    }


def write_kaggle_dataset_metadata(
    output_stage_dir: Path,
    dataset_slug: str,
    title: str = "BHSD Fold 0 Optimal",
) -> Path:
    meta_path = output_stage_dir / "dataset-metadata.json"
    payload = {
        "title": title,
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return meta_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Patch target_spacing metadata into BHSD preprocessed .h5 files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Path to input BHSD dataset directory (containing data/*.h5 or BHSD_fold0_optimal/data/*.h5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Staging directory where patched dataset and dataset-metadata.json will be written.",
    )
    parser.add_argument(
        "--target-spacing",
        type=float,
        nargs=3,
        default=list(DEFAULT_TARGET_SPACING),
        metavar=("Z", "Y", "X"),
        help="Target physical spacing in mm (Z Y X). Default: 2.715 0.488 0.488",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite target_spacing even if an .h5 file already defines it.",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=5,
        help="Number of random .h5 files to verify bit-for-bit after patching.",
    )
    parser.add_argument(
        "--kaggle-slug",
        type=str,
        default="thnhnguynvncng/bhsd-fold0-optimal",
        help="Kaggle dataset ID (owner/slug) written to dataset-metadata.json.",
    )
    parser.add_argument(
        "--kaggle-title",
        type=str,
        default="BHSD Fold 0 Optimal",
        help="Kaggle dataset title written to dataset-metadata.json.",
    )
    args = parser.parse_args(argv)

    spacing = parse_spacing(args.target_spacing)
    summary = patch_dataset(
        input_dir=args.input_dir,
        output_stage_dir=args.output_dir,
        target_spacing=spacing,
        overwrite_existing=args.overwrite,
        verify_samples=args.verify_samples,
    )
    meta_path = write_kaggle_dataset_metadata(
        output_stage_dir=args.output_dir,
        dataset_slug=args.kaggle_slug,
        title=args.kaggle_title,
    )
    print(f"[OK] Wrote {meta_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
