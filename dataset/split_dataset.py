"""
Reproducible Stratified Splitting (70/15/15), 224x224 RGB Export, Leakage Audit, CSV Manifests & Charts
AI-Enabled Crop Disease Detection and Advisory System

Simple English Overview:
- Takes the verified unique clean images from dataset_cleaning.py.
- Shuffles each disease class deterministically (seed=42) and splits into:
  70% Training, 15% Validation, and 15% Testing (stratified so every class keeps the same ratio).
- Double-checks BEFORE and AFTER writing files that zero images leak between train, val, and test.
- Converts every image to RGB and resizes it to 224x224 inside dataset/processed/{train,val,test}/.
- Saves train.csv, val.csv, test.csv, all_splits.csv, and split_summary.csv under dataset/splits/.
- Generates visual distribution charts under dataset/charts/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset_cleaning import run_cleaning
from dataset.dataset_inspect import DEFAULT_RAW_DIR, DEFAULT_REPORTS_DIR
from dataset.preprocess_image import (
    TARGET_SIZE,
    compute_dhash64,
    compute_md5_bytes,
    preprocess_and_save_image,
    verify_mobilenetv2_tensors,
)

DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "dataset" / "charts"

SPLITS = ("train", "val", "test")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
DEFAULT_SEED = 42
NEAR_DUPLICATE_HAMMING_THRESHOLD = 4
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

SPLIT_CSV_FIELDS = [
    "image_id",
    "split",
    "class_index",
    "class_name",
    "crop",
    "disease",
    "is_healthy",
    "raw_path",
    "processed_path",
    "raw_md5",
    "pixel_md5",
    "dhash64",
    "processed_md5",
    "width",
    "height",
    "mode",
]


# ---------------------------------------------------------------------------
# Block 1: Group-Aware Deterministic Stratified 70 / 15 / 15 Split Assignment
# ---------------------------------------------------------------------------
def _pairwise_hamming_le(hashes_a: np.ndarray, hashes_b: np.ndarray, max_hamming: int) -> np.ndarray:
    """Fast vectorized uint64 bitwise Hamming distance check across hashes_a x hashes_b."""
    xor = np.bitwise_xor(hashes_a[:, None], hashes_b[None, :])
    xor_bytes = xor.view(np.uint8).reshape(xor.shape + (8,))
    dists = _POPCOUNT_LUT[xor_bytes].sum(axis=-1)
    return dists


def group_near_duplicate_clusters(
    items: List[Dict[str, Any]],
    max_hamming: int = NEAR_DUPLICATE_HAMMING_THRESHOLD,
) -> List[List[Dict[str, Any]]]:
    """
    Groups visually near-identical images within a class (e.g., sequential burst captures
    whose dHash-64 Hamming distance <= max_hamming) into atomic connected-component clusters
    so all images of the same leaf specimen remain together in one split.
    """
    n = len(items)
    if n <= 1 or max_hamming < 0:
        return [[row] for row in items]

    hashes = np.array([int(row["dhash64"], 16) for row in items], dtype=np.uint64)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    chunk_size = 256
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        dists = _pairwise_hamming_le(hashes[start:end], hashes, max_hamming)
        rows, cols = np.where(dists <= max_hamming)
        for r_idx, c_idx in zip(rows.tolist(), cols.tolist()):
            g_idx = start + r_idx
            if g_idx < c_idx:
                union(g_idx, c_idx)

    clusters: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(items):
        clusters[find(idx)].append(row)
    return [clusters[k] for k in sorted(clusters.keys())]


def assign_stratified_splits(
    clean_records: List[Dict[str, Any]],
    seed: int = DEFAULT_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    group_near_duplicates: bool = True,
    max_hamming: int = NEAR_DUPLICATE_HAMMING_THRESHOLD,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Groups clean records by class (and perceptual near-duplicate specimen clusters when enabled),
    deterministically shuffles groups with seed=42, and assigns ~70% train / 15% val / 15% test
    without splitting sequential specimen photos across different splits.
    """
    by_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in clean_records:
        by_class[rec["class_name"]].append(rec)

    rng = random.Random(seed)
    split_records: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}

    for cname in sorted(by_class.keys()):
        items = sorted(by_class[cname], key=lambda r: r["filename"])
        groups = (
            group_near_duplicate_clusters(items, max_hamming=max_hamming)
            if group_near_duplicates
            else [[row] for row in items]
        )
        rng.shuffle(groups)

        n_total = len(items)
        target_train = round(n_total * train_ratio)
        target_val = round(n_total * val_ratio)

        buckets: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for grp in groups:
            if len(buckets["train"]) + len(grp) <= target_train or (
                len(buckets["train"]) < target_train and len(buckets["val"]) == 0
            ):
                if len(buckets["train"]) < target_train:
                    buckets["train"].extend(grp)
                    continue
            if len(buckets["val"]) < target_val:
                buckets["val"].extend(grp)
            else:
                buckets["test"].extend(grp)

        for split_name, rows in buckets.items():
            for row in rows:
                split_records[split_name].append({**row, "split": split_name})

    return split_records


def assert_no_prewrite_leakage(split_records: Dict[str, List[Dict[str, Any]]]) -> Dict[str, int]:
    """Verifies zero overlap in paths or image hashes between train, val, and test before writing."""
    seen_fields: Dict[str, Dict[str, str]] = {
        "raw_path": {},
        "raw_md5": {},
        "pixel_md5": {},
        "dhash64": {},
    }

    for split_name in SPLITS:
        for row in split_records[split_name]:
            for field in seen_fields:
                val = row[field]
                prev_split = seen_fields[field].get(val)
                if prev_split is not None and prev_split != split_name:
                    raise RuntimeError(
                        f"Data leakage detected on {field}={val} between {prev_split} and {split_name}!"
                    )
                seen_fields[field][val] = split_name

    return {f"unique_{k}": len(v) for k, v in seen_fields.items()}


# ---------------------------------------------------------------------------
# Block 2: Build 224x224 RGB Processed Folders Safely via Staging Swap
# ---------------------------------------------------------------------------
def build_processed_dataset(
    split_records: Dict[str, List[Dict[str, Any]]],
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Converts every image in train/val/test to RGB and resizes it to 224x224 JPEG inside
    a temporary staging folder, then atomically swaps it into dataset/processed/.
    Never modifies dataset/raw/.
    """
    staging_dir = processed_dir.parent / f"_{processed_dir.name}_staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    for split_name in SPLITS:
        (staging_dir / split_name).mkdir(parents=True, exist_ok=True)

    final_records: Dict[str, List[Dict[str, Any]]] = {s: [] for s in SPLITS}

    for split_name in SPLITS:
        used_names_per_class: Dict[str, set] = defaultdict(set)
        for row in split_records[split_name]:
            cname = row["class_name"]
            src_path = Path(row["abs_path"])
            stem = src_path.stem
            dst_name = f"{stem}.jpg"
            if dst_name in used_names_per_class[cname]:
                dst_name = f"{stem}_{row['raw_md5'][:6]}.jpg"
            used_names_per_class[cname].add(dst_name)

            dst_path = staging_dir / split_name / cname / dst_name
            meta = preprocess_and_save_image(src_path, dst_path, target_size=target_size)

            rel_processed = str((processed_dir / split_name / cname / dst_name).relative_to(PROJECT_ROOT)).replace("\\", "/")
            final_records[split_name].append({
                **row,
                "processed_path": rel_processed,
                "processed_md5": meta["processed_md5"],
                "width": meta["width"],
                "height": meta["height"],
                "mode": meta["mode"],
            })

    # Swap staging directory into final dataset/processed/
    backup_dir = processed_dir.parent / f"_{processed_dir.name}_old"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if processed_dir.exists():
        processed_dir.rename(backup_dir)
    staging_dir.rename(processed_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir)

    return final_records


# ---------------------------------------------------------------------------
# Block 3: Post-Write Integrity & Leakage Verification on dataset/processed/
# ---------------------------------------------------------------------------
def audit_perceptual_near_duplicates(
    split_dhashes: Dict[str, List[Tuple[str, str, int]]],
    max_hamming: int = NEAR_DUPLICATE_HAMMING_THRESHOLD,
) -> Dict[str, Any]:
    """Counts exact (d=0) and near-duplicate (d<=max_hamming) dHash-64 matches across split pairs."""
    summary: Dict[str, Any] = {}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for sa, sb in pairs:
        rows_a = split_dhashes.get(sa, [])
        rows_b = split_dhashes.get(sb, [])
        arr_a = np.array([r[2] for r in rows_a], dtype=np.uint64)
        arr_b = np.array([r[2] for r in rows_b], dtype=np.uint64)

        exact_0 = 0
        le2 = 0
        le_max = 0
        examples: List[Dict[str, Any]] = []
        if len(arr_a) and len(arr_b):
            chunk = 256
            for start in range(0, len(arr_b), chunk):
                end = min(len(arr_b), start + chunk)
                dists = _pairwise_hamming_le(arr_b[start:end], arr_a, max_hamming)
                rb, ra = np.where(dists <= max_hamming)
                for b_loc, a_idx in zip(rb.tolist(), ra.tolist()):
                    b_idx = start + b_loc
                    dist = int(dists[b_loc, a_idx])
                    if dist == 0:
                        exact_0 += 1
                    if dist <= 2:
                        le2 += 1
                    le_max += 1
                    if len(examples) < 5:
                        examples.append({
                            "split_a": f"{sa}/{rows_a[a_idx][0]}/{rows_a[a_idx][1]}",
                            "split_b": f"{sb}/{rows_b[b_idx][0]}/{rows_b[b_idx][1]}",
                            "hamming_dist": dist,
                        })
        summary[f"{sa}_vs_{sb}"] = {
            "exact_hamming_0": exact_0,
            "near_hamming_le2": le2,
            f"near_hamming_le{max_hamming}": le_max,
            "examples": examples,
        }
    return summary


def verify_processed_splits(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    expected_size: Tuple[int, int] = TARGET_SIZE,
    check_perceptual: bool = True,
    max_hamming: int = NEAR_DUPLICATE_HAMMING_THRESHOLD,
) -> Dict[str, Any]:
    """
    Independently opens every file in dataset/processed/{train,val,test}/ to verify:
    - All 15 classes match across all 3 splits
    - 100% RGB mode and exact 224x224 dimensions
    - Zero corrupted files, zero intra-class duplicates, and zero cross-split leakage
    - Perceptual dHash-64 near-duplicate telemetry across splits
    - MobileNetV2 [-1.0, +1.0] tensor bounds on sample images
    """
    if not all((processed_dir / s).is_dir() for s in SPLITS):
        raise FileNotFoundError(f"Processed splits missing under {processed_dir}")

    split_classes = {
        s: sorted(p.name for p in (processed_dir / s).iterdir() if p.is_dir())
        for s in SPLITS
    }
    if not (split_classes["train"] == split_classes["val"] == split_classes["test"]):
        raise RuntimeError("Class directory mismatch across train/val/test!")

    class_names = split_classes["train"]
    mode_counts: Counter = Counter()
    size_counts: Counter = Counter()
    corrupt_files: List[Dict[str, str]] = []
    md5_locations: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    split_dhashes: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)
    counts_by_class: Dict[str, Dict[str, int]] = {
        cname: {"train": 0, "val": 0, "test": 0, "clean_unique": 0}
        for cname in class_names
    }
    sample_paths: List[Path] = []

    for split_name in SPLITS:
        for cname in class_names:
            cls_dir = processed_dir / split_name / cname
            files = sorted(f for f in cls_dir.iterdir() if f.is_file())
            counts_by_class[cname][split_name] = len(files)
            counts_by_class[cname]["clean_unique"] += len(files)
            if split_name == "test" and files and len(sample_paths) < len(class_names):
                sample_paths.append(files[0])

            for fpath in files:
                data = fpath.read_bytes()
                md5_locations[compute_md5_bytes(data)].append((split_name, cname, fpath.name))
                try:
                    with Image.open(fpath) as im:
                        im.load()
                        mode_counts[im.mode] += 1
                        size_counts[f"{im.width}x{im.height}"] += 1
                        if check_perceptual:
                            split_dhashes[split_name].append((cname, fpath.name, int(compute_dhash64(im), 16)))
                except Exception as exc:
                    corrupt_files.append({
                        "path": str(fpath.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "error": str(exc),
                    })

    dup_groups = [locs for locs in md5_locations.values() if len(locs) > 1]
    intra_class_dups = [locs for locs in dup_groups if len({x[1] for x in locs}) == 1]
    cross_split_leaks = [locs for locs in dup_groups if len({x[0] for x in locs}) > 1]
    perceptual_audit = (
        audit_perceptual_near_duplicates(split_dhashes, max_hamming=max_hamming)
        if check_perceptual
        else {}
    )

    preproc_check = verify_mobilenetv2_tensors(sample_paths, target_size=expected_size)
    expected_size_key = f"{expected_size[0]}x{expected_size[1]}"
    passed = (
        len(class_names) == 15
        and len(corrupt_files) == 0
        and len(intra_class_dups) == 0
        and len(cross_split_leaks) == 0
        and list(mode_counts.keys()) == ["RGB"]
        and list(size_counts.keys()) == [expected_size_key]
        and preproc_check["verified_shapes"]
        and preproc_check["within_minus1_to_1"]
    )

    return {
        "passed": passed,
        "class_names": class_names,
        "counts_by_class": counts_by_class,
        "processed_files_verified": sum(mode_counts.values()),
        "color_modes": dict(mode_counts),
        "image_sizes": dict(size_counts),
        "corrupt_files": len(corrupt_files),
        "corrupt_details": corrupt_files,
        "intra_class_duplicates": len(intra_class_dups),
        "cross_split_leaks": len(cross_split_leaks),
        "perceptual_near_duplicate_audit": perceptual_audit,
        "preprocessing_check": preproc_check,
    }


# ---------------------------------------------------------------------------
# Block 4: Save Split CSV Manifests & Generate Distribution Charts
# ---------------------------------------------------------------------------
def save_split_csvs(
    final_records: Dict[str, List[Dict[str, Any]]],
    cleaning_per_class: Dict[str, Dict[str, Any]],
    splits_dir: Path = DEFAULT_SPLITS_DIR,
) -> Dict[str, Path]:
    """Writes train.csv, val.csv, test.csv, all_splits.csv, and split_summary.csv."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    all_rows: List[Dict[str, Any]] = []
    for split_name in SPLITS:
        rows = sorted(final_records[split_name], key=lambda r: (r["class_name"], r["processed_path"]))
        all_rows.extend(rows)
        out_csv = splits_dir / f"{split_name}.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SPLIT_CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        written[f"{split_name}_csv"] = out_csv

    all_csv = splits_dir / "all_splits.csv"
    with open(all_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    written["all_splits_csv"] = all_csv

    # Per-class summary CSV
    summary_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for row in all_rows:
        summary_counts[row["class_name"]][row["split"]] += 1

    summary_csv = splits_dir / "split_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "class_index",
            "class_name",
            "crop",
            "disease",
            "raw_total_files",
            "invalid_excluded",
            "duplicates_removed",
            "clean_unique",
            "train",
            "val",
            "test",
            "train_pct",
            "val_pct",
            "test_pct",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cname in sorted(cleaning_per_class.keys()):
            cinfo = cleaning_per_class[cname]
            sc = summary_counts[cname]
            clean_n = sc["train"] + sc["val"] + sc["test"]
            writer.writerow({
                "class_index": cinfo["class_index"],
                "class_name": cname,
                "crop": cinfo["crop"],
                "disease": cinfo["disease"],
                "raw_total_files": cinfo["raw_total_files"],
                "invalid_excluded": cinfo["invalid_excluded"],
                "duplicates_removed": cinfo["duplicates_removed"],
                "clean_unique": clean_n,
                "train": sc["train"],
                "val": sc["val"],
                "test": sc["test"],
                "train_pct": round(sc["train"] / clean_n * 100, 2) if clean_n else 0.0,
                "val_pct": round(sc["val"] / clean_n * 100, 2) if clean_n else 0.0,
                "test_pct": round(sc["test"] / clean_n * 100, 2) if clean_n else 0.0,
            })
    written["split_summary_csv"] = summary_csv
    return written


def generate_distribution_charts(
    per_class_report: Dict[str, Dict[str, Any]],
    charts_dir: Path = DEFAULT_CHARTS_DIR,
) -> Dict[str, Path]:
    """Creates three publication-quality PNG charts visualizing class, split, and crop distributions."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    classes = sorted(per_class_report.keys())
    raw_vals = [per_class_report[c]["raw_total_files"] for c in classes]
    clean_vals = [per_class_report[c]["clean_unique"] for c in classes]
    train_vals = [per_class_report[c]["train"] for c in classes]
    val_vals = [per_class_report[c]["val"] for c in classes]
    test_vals = [per_class_report[c]["test"] for c in classes]

    # Chart 1: Raw vs Clean Unique Class Counts
    fig, ax = plt.subplots(figsize=(13, 7))
    y = list(range(len(classes)))
    h = 0.38
    ax.barh([i - h / 2 for i in y], raw_vals, height=h, color="#64748B", label="Raw Files")
    ax.barh([i + h / 2 for i in y], clean_vals, height=h, color="#10B981", label="Clean Unique (224x224 RGB)")
    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Images")
    ax.set_title("Crop Disease Dataset: Raw vs. Cleaned Image Counts Across All 15 Classes", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    for idx, val in enumerate(clean_vals):
        ax.text(val + 25, idx + h / 2, f"{val:,}", va="center", fontsize=8, color="#065F46")
    plt.tight_layout()
    chart1 = charts_dir / "class_distribution_raw_vs_clean.png"
    fig.savefig(chart1, dpi=150)
    plt.close(fig)

    # Chart 2: Stacked 70 / 15 / 15 Stratified Split Distribution
    fig, ax = plt.subplots(figsize=(13, 7))
    left_val = train_vals
    left_test = [t + v for t, v in zip(train_vals, val_vals)]
    ax.barh(y, train_vals, color="#10B981", label=f"Train 70% ({sum(train_vals):,})")
    ax.barh(y, val_vals, left=left_val, color="#3B82F6", label=f"Validation 15% ({sum(val_vals):,})")
    ax.barh(y, test_vals, left=left_test, color="#8B5CF6", label=f"Test 15% ({sum(test_vals):,})")
    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Images")
    ax.set_title("Stratified 70 / 15 / 15 Dataset Split Across 15 Classes (Leak-Free)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    chart2 = charts_dir / "split_distribution_70_15_15.png"
    fig.savefig(chart2, dpi=150)
    plt.close(fig)

    # Chart 3: Crop-Level Summary (Bell Pepper, Potato, Tomato)
    crop_totals: Dict[str, int] = defaultdict(int)
    crop_classes: Dict[str, int] = defaultdict(int)
    for c in classes:
        crop = per_class_report[c]["crop"]
        crop_totals[crop] += per_class_report[c]["clean_unique"]
        crop_classes[crop] += 1

    crop_names = sorted(crop_totals.keys())
    crop_counts = [crop_totals[k] for k in crop_names]
    colors = ["#F59E0B", "#8B5CF6", "#EF4444"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bars = axes[0].bar(crop_names, crop_counts, color=colors[: len(crop_names)])
    axes[0].set_title("Clean Images per Crop", fontweight="bold")
    axes[0].set_ylabel("Number of Images")
    axes[0].grid(axis="y", alpha=0.3)
    for bar, cname in zip(bars, crop_names):
        h_val = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h_val + 250,
            f"{h_val:,}\n({crop_classes[cname]} classes)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(crop_counts) * 1.18)

    axes[1].pie(
        crop_counts,
        labels=[f"{k}\n({crop_totals[k]:,})" for k in crop_names],
        autopct="%1.1f%%",
        colors=colors[: len(crop_names)],
        startangle=140,
    )
    axes[1].set_title("Share of Clean Dataset by Crop", fontweight="bold")
    plt.tight_layout()
    chart3 = charts_dir / "crop_distribution_summary.png"
    fig.savefig(chart3, dpi=150)
    plt.close(fig)

    return {
        "class_distribution_chart": chart1,
        "split_distribution_chart": chart2,
        "crop_distribution_chart": chart3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or verify reproducible 70/15/15 224x224 RGB split and CSV manifests.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--verify-only", action="store_true", help="Audit existing dataset/processed splits without rewriting files.")
    parser.add_argument("--near-dup-hamming", type=int, default=NEAR_DUPLICATE_HAMMING_THRESHOLD, help="Max dHash-64 Hamming distance treated as sequential specimen cluster.")
    args = parser.parse_args()

    if args.verify_only:
        print(f"Running read-only integrity & perceptual leakage audit on {args.processed_dir} ...")
        post_verify = verify_processed_splits(
            args.processed_dir,
            expected_size=TARGET_SIZE,
            check_perceptual=True,
            max_hamming=args.near_dup_hamming,
        )
        print("=" * 72)
        print(f"Verification Passed      : {post_verify['passed']}")
        print(f"Verified Processed Files : {post_verify['processed_files_verified']}")
        print(f"Modes & Sizes            : {post_verify['color_modes']} | {post_verify['image_sizes']}")
        print(f"Exact Cross-Split Leaks  : {post_verify['cross_split_leaks']} | Corrupt: {post_verify['corrupt_files']}")
        print(f"Perceptual dHash Audit   : {json.dumps(post_verify['perceptual_near_duplicate_audit'])}")
        print("=" * 72)
        if not post_verify["passed"]:
            raise SystemExit(1)
        return

    cleaning = run_cleaning(args.raw_dir, args.reports_dir, write_outputs=True)
    split_records = assign_stratified_splits(
        cleaning["clean_records"],
        seed=args.seed,
        group_near_duplicates=True,
        max_hamming=args.near_dup_hamming,
    )
    prewrite_stats = assert_no_prewrite_leakage(split_records)
    print(f"Pre-write leakage check passed: {prewrite_stats}")

    print(f"Building 224x224 RGB processed dataset in {args.processed_dir} ...")
    final_records = build_processed_dataset(split_records, args.processed_dir, target_size=TARGET_SIZE)

    print("Verifying processed splits & leakage...")
    post_verify = verify_processed_splits(
        args.processed_dir,
        expected_size=TARGET_SIZE,
        check_perceptual=True,
        max_hamming=args.near_dup_hamming,
    )
    if not post_verify["passed"]:
        raise SystemExit(f"Verification failed: {json.dumps(post_verify, indent=2)}")

    csv_paths = save_split_csvs(final_records, cleaning["per_class"], args.splits_dir)
    merged_per_class = {
        cname: {**cleaning["per_class"][cname], **post_verify["counts_by_class"][cname]}
        for cname in sorted(cleaning["per_class"].keys())
    }
    chart_paths = generate_distribution_charts(merged_per_class, args.charts_dir)

    print("=" * 72)
    print(f"Verified Processed Files : {post_verify['processed_files_verified']}")
    print(f"Modes & Sizes            : {post_verify['color_modes']} | {post_verify['image_sizes']}")
    print(f"Cross-Split Leaks        : {post_verify['cross_split_leaks']} | Corrupt: {post_verify['corrupt_files']}")
    for k, v in {**csv_paths, **chart_paths}.items():
        print(f"  {k:26s}: {v}")
    print("=" * 72)


if __name__ == "__main__":
    main()
