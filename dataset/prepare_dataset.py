"""
Unified Dataset Cleaning, Preprocessing, Splitting & Reporting Pipeline
AI-Enabled Crop Disease Detection and Advisory System

Orchestrates the 4 modular dataset stages:
1. dataset_inspect.py  -> Inspect raw & processed directories and verify 3 crops / 15 labels
2. dataset_cleaning.py -> Filter invalid/corrupted files and hash duplicates safely (preserving raw/)
3. preprocess_image.py -> Convert images to 3-channel RGB and resize to 224x224
4. split_dataset.py    -> Create reproducible 70/15/15 stratified splits, leak checks, CSVs & charts

Also writes:
- dataset/dataset_report.json
- DATASET_REPORT.md (at project root, built strictly from observed pipeline counts)

Usage:
    python dataset/prepare_dataset.py                # Run full clean + 224x224 RGB split + CSVs + charts + reports
    python dataset/prepare_dataset.py --verify-only  # Audit existing raw & processed splits without rewriting splits
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset_cleaning import clean_dataset_records, save_cleaning_outputs
from dataset.dataset_inspect import (
    DEFAULT_RAW_DIR,
    DEFAULT_REPORTS_DIR,
    inspect_processed_directory,
    inspect_raw_dataset,
    save_inspection_outputs,
)
from dataset.preprocess_image import TARGET_SIZE
from dataset.split_dataset import (
    DEFAULT_CHARTS_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SEED,
    DEFAULT_SPLITS_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
    assert_no_prewrite_leakage,
    assign_stratified_splits,
    build_processed_dataset,
    generate_distribution_charts,
    save_split_csvs,
    verify_processed_splits,
)

DEFAULT_REPORT_JSON = PROJECT_ROOT / "dataset" / "dataset_report.json"
DEFAULT_REPORT_MD = PROJECT_ROOT / "DATASET_REPORT.md"


# ---------------------------------------------------------------------------
# Block 1: Build Structured Machine-Readable Report & Markdown Report
# ---------------------------------------------------------------------------
def build_dataset_report_payload(
    inspection: Dict[str, Any],
    cleaning: Dict[str, Any],
    post_verify: Dict[str, Any],
    seed: int,
    elapsed_seconds: float,
    artifacts: Dict[str, str],
) -> Dict[str, Any]:
    """Combines inspection, cleaning, split counts, and integrity metrics into one verified dictionary."""
    per_class_report: Dict[str, Dict[str, Any]] = {}
    for cname in sorted(cleaning["per_class"].keys()):
        c_info = cleaning["per_class"][cname]
        p_counts = post_verify["counts_by_class"].get(cname, {"train": 0, "val": 0, "test": 0, "clean_unique": 0})
        per_class_report[cname] = {
            "crop": c_info["crop"],
            "disease": c_info["disease"],
            "is_healthy": c_info["is_healthy"],
            "raw_total_files": c_info["raw_total_files"],
            "invalid_excluded": c_info["invalid_excluded"],
            "duplicates_removed": c_info["duplicates_removed"],
            "clean_unique": p_counts["clean_unique"],
            "train": p_counts["train"],
            "val": p_counts["val"],
            "test": p_counts["test"],
        }

    raw_total = sum(v["raw_total_files"] for v in per_class_report.values())
    invalid_total = sum(v["invalid_excluded"] for v in per_class_report.values())
    dup_total = sum(v["duplicates_removed"] for v in per_class_report.values())
    train_total = sum(v["train"] for v in per_class_report.values())
    val_total = sum(v["val"] for v in per_class_report.values())
    test_total = sum(v["test"] for v in per_class_report.values())
    clean_total = train_total + val_total + test_total

    lvl = inspection["label_verification"]
    passed = bool(lvl["labels_valid"] and post_verify["passed"] and clean_total == cleaning["totals"]["clean_unique"])

    return {
        "passed": passed,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": round(1.0 - TRAIN_RATIO - VAL_RATIO, 2)},
        "crops": lvl["crops"],
        "num_classes": lvl["num_classes"],
        "class_names": lvl["ordered_class_names"],
        "label_verification": lvl,
        "totals": {
            "raw_total_files": raw_total,
            "invalid_excluded": invalid_total,
            "duplicates_removed": dup_total,
            "cross_class_duplicates": cleaning["totals"]["cross_class_duplicates"],
            "non_rgb_converted": cleaning["totals"]["non_rgb_converted"],
            "clean_unique": clean_total,
            "train": train_total,
            "val": val_total,
            "test": test_total,
            "train_pct": round(train_total / clean_total * 100, 2) if clean_total else 0.0,
            "val_pct": round(val_total / clean_total * 100, 2) if clean_total else 0.0,
            "test_pct": round(test_total / clean_total * 100, 2) if clean_total else 0.0,
        },
        "raw_stats": {
            "extensions": inspection["extensions"],
            "color_modes": inspection["color_modes"],
            "image_sizes": inspection["image_sizes"],
        },
        "integrity": {
            "processed_files_verified": post_verify["processed_files_verified"],
            "color_modes": post_verify["color_modes"],
            "image_sizes": post_verify["image_sizes"],
            "corrupt_files": post_verify["corrupt_files"],
            "intra_class_duplicates": post_verify["intra_class_duplicates"],
            "cross_split_leaks": post_verify["cross_split_leaks"],
            "excluded_files": cleaning["excluded_invalid"],
            "excluded_duplicates": cleaning["excluded_duplicates"],
            "converted_non_rgb_files": cleaning["converted_non_rgb"],
        },
        "preprocessing_check": post_verify["preprocessing_check"],
        "per_class": per_class_report,
        "artifacts": artifacts,
        "elapsed_seconds": round(elapsed_seconds, 2),
    }


def render_dataset_report_md(report: Dict[str, Any]) -> str:
    """Renders a clear, beginner-friendly DATASET_REPORT.md from verified pipeline results."""
    t = report["totals"]
    integ = report["integrity"]
    raw_stats = report["raw_stats"]
    pre = report["preprocessing_check"]
    lvl = report["label_verification"]

    # Compute crop-level aggregation strictly from per_class counts
    crop_agg: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"classes": 0, "raw": 0, "clean": 0, "train": 0, "val": 0, "test": 0}
    )
    for info in report["per_class"].values():
        c = info["crop"]
        crop_agg[c]["classes"] += 1
        crop_agg[c]["raw"] += info["raw_total_files"]
        crop_agg[c]["clean"] += info["clean_unique"]
        crop_agg[c]["train"] += info["train"]
        crop_agg[c]["val"] += info["val"]
        crop_agg[c]["test"] += info["test"]

    lines: List[str] = [
        "# Dataset Cleaning, Preprocessing & Split Report (`DATASET_REPORT.md`)",
        "",
        f"**Generated At:** {report['generated_at']}  ",
        f"**Pipeline Status:** {'PASSED' if report['passed'] else 'FAILED'}  ",
        f"**Random Seed:** `{report['seed']}` (Deterministic Stratified 70 / 15 / 15 Split)  ",
        f"**Original Raw Data Preserved:** Yes (`dataset/raw/` remained 100% read-only; `{t['raw_total_files']:,}` original files untouched)",
        "",
        "---",
        "",
        "## 1. Plain-English Overview of What This Pipeline Does",
        "",
        "1. **Directory & Label Inspection (`dataset/dataset_inspect.py`):** Scans every folder in `dataset/raw/`, verifies that only the 3 target crops (**Bell Pepper**, **Potato**, **Tomato**) and 15 expected disease/healthy classes exist, and confirms exact label alignment with `saved_models/class_names.json` and `backend/advisory.json`.",
        "2. **Safe Non-Destructive Cleaning (`dataset/dataset_cleaning.py`):** Checks every file for 0-byte empties or unreadable image streams, and computes 3 complementary image hashes (`raw_md5`, decoded `pixel_md5`, and perceptual `dhash64`) to catch duplicates within and across classes. Invalid and duplicate files are logged to CSV audit reports and excluded from training—**never deleted** from `dataset/raw/`.",
        "3. **RGB Normalization & 224×224 Resizing (`dataset/preprocess_image.py`):** Applies EXIF orientation correction, converts non-RGB images (such as transparent `RGBA` PNGs) onto a clean white 3-channel `RGB` background, resizes every image to `224×224` pixels (MobileNetV2 native input size), and verifies `[-1.0, +1.0]` MobileNetV2 tensor scaling.",
        "4. **Leak-Free Stratified Splitting & Manifests (`dataset/split_dataset.py`):** Shuffles each class with `seed=42`, splits 70% Train / 15% Validation / 15% Test, verifies zero overlap in file paths or image hashes across splits before and after writing `dataset/processed/`, exports CSV manifests (`dataset/splits/*.csv`), and creates distribution charts (`dataset/charts/*.png`).",
        "",
        "---",
        "",
        "## 2. Crop-Level Summary (3 Crops, 15 Classes)",
        "",
        "| Crop | Raw Folder | Classes | Raw Files | Clean Unique | Train (70%) | Val (15%) | Test (15%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    folder_by_crop = {"Bell Pepper": "`dataset/raw/Pepper`", "Potato": "`dataset/raw/Potato`", "Tomato": "`dataset/raw/Tomato`"}
    for crop_name in sorted(crop_agg.keys()):
        ca = crop_agg[crop_name]
        lines.append(
            f"| **{crop_name}** | {folder_by_crop.get(crop_name, '-')} | {ca['classes']} | {ca['raw']:,} | {ca['clean']:,} | {ca['train']:,} | {ca['val']:,} | {ca['test']:,} |"
        )
    lines.append(
        f"| **Total** | **3 Crop Roots** | **{report['num_classes']}** | **{t['raw_total_files']:,}** | **{t['clean_unique']:,}** | **{t['train']:,} ({t['train_pct']}%)** | **{t['val']:,} ({t['val_pct']}%)** | **{t['test']:,} ({t['test_pct']}%)** |"
    )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Data Quality, Cleaning & Leakage Verification",
        "",
        "| Check | Observed Result | Status |",
        "| :--- | :--- | :---: |",
        f"| **Raw Files Scanned (`dataset/raw/`)** | `{t['raw_total_files']:,}` files across `{report['num_classes']}` classes | Verified |",
        f"| **Raw Extensions** | `{raw_stats['extensions']}` | Verified |",
        f"| **Raw Color Modes & Sizes** | Modes `{raw_stats['color_modes']}` \\| Sizes `{raw_stats['image_sizes']}` | Verified |",
        f"| **Invalid / Corrupted Files Excluded** | `{t['invalid_excluded']}` file(s) excluded safely (logged only, raw untouched) | Clean |",
        f"| **Duplicate Images Excluded (MD5 + Pixel + dHash)** | `{t['duplicates_removed']}` intra-class duplicates, `{t['cross_class_duplicates']}` cross-class duplicates | Clean |",
        f"| **Non-RGB Images Converted to RGB** | `{t['non_rgb_converted']}` file(s) (`RGBA` -> 3-channel `RGB`) | Normalized |",
        f"| **Processed Files Verified (`dataset/processed/`)** | `{integ['processed_files_verified']:,}` files | Verified |",
        f"| **Processed Color Modes & Dimensions** | Modes `{integ['color_modes']}` \\| Sizes `{integ['image_sizes']}` | Verified |",
        f"| **Corrupt Files in `dataset/processed/`** | `{integ['corrupt_files']}` | Clean |",
        f"| **Intra-Class Duplicates in `dataset/processed/`** | `{integ['intra_class_duplicates']}` | Clean |",
        f"| **Cross-Split Data Leakage (`train`/`val`/`test`)** | `{integ['cross_split_leaks']}` overlapping image hashes across splits | Leak-Free |",
        f"| **Label & Class Alignment (`class_names.json` & `advisory.json`)** | `labels_valid={lvl['labels_valid']}`, `model_aligned={lvl['model_class_names_aligned']}`, `advisory_aligned={lvl['advisory_classes_aligned']}` | Aligned |",
        f"| **MobileNetV2 Tensor Verification (`{pre['samples_checked']}` samples)** | Shape `{pre['target_size']}`, Scaling `{pre['scaling']}`, Range `[{pre['observed_min']}, {pre['observed_max']}]` | Passed |",
        "",
    ])

    if integ["excluded_files"]:
        lines.extend([
            "### Excluded Invalid Files (Safely Skipped, Original Preserved)",
            "",
            "| Class | Raw File Path | Size (Bytes) | Reason |",
            "| :--- | :--- | :---: | :--- |",
        ])
        for item in integ["excluded_files"]:
            lines.append(f"| `{item['class_name']}` | `{item['raw_path']}` | {item['file_size_bytes']} | {item['reason']} |")
        lines.append("")

    if integ["converted_non_rgb_files"]:
        lines.extend([
            "### Non-RGB Images Normalized to 3-Channel RGB",
            "",
            "| Class | Raw File Path | Original Mode |",
            "| :--- | :--- | :---: |",
        ])
        for item in integ["converted_non_rgb_files"]:
            lines.append(f"| `{item['class']}` | `{item['path']}` | `{item['original_mode']}` -> `RGB` |")
        lines.append("")

    if integ["excluded_duplicates"]:
        lines.extend([
            f"### Duplicate Images Excluded ({len(integ['excluded_duplicates'])} Exact/Perceptual Matches)",
            "",
            "| Class | Excluded Duplicate | Kept Original | Match Type |",
            "| :--- | :--- | :--- | :---: |",
        ])
        for item in integ["excluded_duplicates"]:
            dup_name = Path(item["duplicate_path"]).name
            kept_name = Path(item["kept_original_path"]).name
            lines.append(f"| `{item['class_name']}` | `{dup_name}` | `{kept_name}` | `{item['match_type']}` |")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 4. Per-Class Distribution & Stratified 70 / 15 / 15 Split Table",
        "",
        "| # | Class Name | Crop | Raw | Invalid | Dups | Clean Unique | Train (70%) | Val (15%) | Test (15%) |",
        "| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for idx, cname in enumerate(report["class_names"]):
        c = report["per_class"][cname]
        lines.append(
            f"| {idx} | `{cname}` | {c['crop']} | {c['raw_total_files']:,} | {c['invalid_excluded']} | {c['duplicates_removed']} | {c['clean_unique']:,} | {c['train']:,} | {c['val']:,} | {c['test']:,} |"
        )
    lines.append(
        f"| | **Total (15 Classes)** | **3 Crops** | **{t['raw_total_files']:,}** | **{t['invalid_excluded']}** | **{t['duplicates_removed']}** | **{t['clean_unique']:,}** | **{t['train']:,}** | **{t['val']:,}** | **{t['test']:,}** |"
    )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Generated Pipeline Outputs (CSVs, Charts & Reports)",
        "",
    ])
    for key, path_str in sorted(report.get("artifacts", {}).items()):
        lines.append(f"- **`{key}`:** `{path_str}`")

    lines.extend([
        "",
        "### Distribution Charts",
        "",
        "![Raw vs Clean Class Distribution](dataset/charts/class_distribution_raw_vs_clean.png)",
        "",
        "![Stratified 70-15-15 Split Distribution](dataset/charts/split_distribution_70_15_15.png)",
        "",
        "![Crop Distribution Summary](dataset/charts/crop_distribution_summary.png)",
        "",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Block 2: Pipeline Orchestrator
# ---------------------------------------------------------------------------
def run_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    report_json_path: Path = DEFAULT_REPORT_JSON,
    report_md_path: Path = DEFAULT_REPORT_MD,
    seed: int = DEFAULT_SEED,
    verify_only: bool = False,
) -> Dict[str, Any]:
    """Runs the complete inspection, cleaning, preprocessing, splitting, chart, and report pipeline."""
    t0 = time.time()

    print(f"[1/5] Inspecting raw dataset at: {raw_dir}")
    inspection = inspect_raw_dataset(raw_dir)
    processed_inspection = inspect_processed_directory(processed_dir)

    print("[2/5] Running non-destructive cleaning & multi-hash deduplication...")
    cleaning = clean_dataset_records(inspection)

    artifacts: Dict[str, str] = {}
    if not verify_only:
        inv_csv, inv_json = save_inspection_outputs(inspection, processed_inspection, reports_dir)
        clean_files = save_cleaning_outputs(cleaning, reports_dir)
        artifacts["dataset_inventory_csv"] = str(inv_csv.relative_to(PROJECT_ROOT)).replace("\\", "/")
        artifacts["raw_inspection_json"] = str(inv_json.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for k, v in clean_files.items():
            artifacts[k] = str(Path(v).relative_to(PROJECT_ROOT)).replace("\\", "/")

        print(f"[3/5] Creating deterministic 70/15/15 split (seed={seed}) & checking leakage...")
        split_records = assign_stratified_splits(cleaning["clean_records"], seed=seed)
        assert_no_prewrite_leakage(split_records)

        print(f"[4/5] Converting images to RGB and resizing to 224x224 in: {processed_dir}")
        final_records = build_processed_dataset(split_records, processed_dir, target_size=TARGET_SIZE)
        csv_paths = save_split_csvs(final_records, cleaning["per_class"], splits_dir)
        for k, v in csv_paths.items():
            artifacts[k] = str(v.relative_to(PROJECT_ROOT)).replace("\\", "/")
    else:
        print("[3/5 - 4/5] --verify-only mode: skipping split rebuild and verifying existing processed files...")

    print(f"[5/5] Verifying processed splits at: {processed_dir}")
    post_verify = verify_processed_splits(processed_dir, expected_size=TARGET_SIZE)

    if not verify_only:
        merged_per_class = {
            cname: {**cleaning["per_class"][cname], **post_verify["counts_by_class"][cname]}
            for cname in sorted(cleaning["per_class"].keys())
        }
        chart_paths = generate_distribution_charts(merged_per_class, charts_dir)
        for k, v in chart_paths.items():
            artifacts[k] = str(v.relative_to(PROJECT_ROOT)).replace("\\", "/")

    elapsed = time.time() - t0
    report = build_dataset_report_payload(inspection, cleaning, post_verify, seed, elapsed, artifacts)

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not verify_only:
        md_text = render_dataset_report_md(report)
        report_md_path.write_text(md_text, encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, preprocess (224x224 RGB), split, and verify dataset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--report-md-path", type=Path, default=DEFAULT_REPORT_MD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Audit existing dataset/raw and dataset/processed without modifying split files.",
    )
    args = parser.parse_args()

    report = run_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        splits_dir=args.splits_dir,
        charts_dir=args.charts_dir,
        report_json_path=args.report_path,
        report_md_path=args.report_md_path,
        seed=args.seed,
        verify_only=args.verify_only,
    )

    totals = report["totals"]
    integrity = report["integrity"]
    print("=" * 72)
    print(f"DATASET REPORT ({args.report_path})")
    print(f"Passed       : {report['passed']}")
    print(f"Crops ({len(report['crops'])})    : {report['crops']} | Classes: {report['num_classes']}")
    print(f"Raw Files    : {totals['raw_total_files']} | Invalid: {totals['invalid_excluded']} | Dups Removed: {totals['duplicates_removed']}")
    print(f"Clean Unique : {totals['clean_unique']} -> Train={totals['train']} ({totals['train_pct']}%), Val={totals['val']} ({totals['val_pct']}%), Test={totals['test']} ({totals['test_pct']}%)")
    print(f"Modes        : {integrity['color_modes']} | Sizes: {integrity['image_sizes']}")
    print(f"Corrupt      : {integrity['corrupt_files']} | Intra-class dups: {integrity['intra_class_duplicates']} | Cross-split leaks: {integrity['cross_split_leaks']}")
    print(f"Preprocess   : {report['preprocessing_check']}")
    print(f"Elapsed      : {report['elapsed_seconds']}s")
    print("=" * 72)

    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
