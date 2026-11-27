"""
Non-Destructive Dataset Cleaning & Hash-Based Deduplication
AI-Enabled Crop Disease Detection and Advisory System

Simple English Overview:
- Never modifies or deletes any original image inside dataset/raw/.
- Separates invalid/corrupted/0-byte files into an exclusion audit list.
- Uses three image fingerprints (raw file MD5, decoded pixel MD5, and perceptual dHash-64)
  to detect duplicate images both within the same class and across different classes.
- Keeps the first deterministic copy of each unique image and records every removed duplicate
  alongside the original file it matched.
- Writes clean_manifest.csv, excluded_invalid_files.csv, and excluded_duplicate_files.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset_inspect import (
    DEFAULT_RAW_DIR,
    DEFAULT_REPORTS_DIR,
    inspect_raw_dataset,
)

CLEAN_MANIFEST_FIELDS = [
    "image_id",
    "class_index",
    "class_name",
    "crop",
    "disease",
    "is_healthy",
    "raw_path",
    "filename",
    "extension",
    "original_mode",
    "converted_to_rgb",
    "original_width",
    "original_height",
    "raw_md5",
    "pixel_md5",
    "dhash64",
]


# ---------------------------------------------------------------------------
# Block 1: Non-Destructive Filtering & Multi-Hash Deduplication
# ---------------------------------------------------------------------------
def clean_dataset_records(inspection: Dict[str, Any]) -> Dict[str, Any]:
    """
    Filters inspected raw records into:
    - clean_records: readable, unique images (never deleting originals in dataset/raw/)
    - excluded_invalid: 0-byte, unsupported, or corrupted files
    - excluded_duplicates: duplicate files detected via raw MD5, pixel MD5, or dHash-64
    """
    excluded_invalid: List[Dict[str, Any]] = []
    excluded_duplicates: List[Dict[str, Any]] = []
    clean_records: List[Dict[str, Any]] = []
    converted_non_rgb: List[Dict[str, Any]] = []

    seen_raw_md5: Dict[str, Dict[str, Any]] = {}
    seen_pixel_md5: Dict[str, Dict[str, Any]] = {}
    seen_dhash: Dict[str, Dict[str, Any]] = {}

    per_class: Dict[str, Dict[str, Any]] = {}
    for cname, summary in inspection["per_class"].items():
        per_class[cname] = {
            "class_index": summary["class_index"],
            "crop": summary["crop"],
            "disease": summary["disease"],
            "is_healthy": summary["is_healthy"],
            "raw_total_files": summary["raw_total_files"],
            "invalid_excluded": 0,
            "duplicates_removed": 0,
            "cross_class_duplicates": 0,
            "non_rgb_converted": 0,
            "clean_unique": 0,
        }

    # Sort deterministically by class_name then path so kept originals are reproducible
    sorted_records = sorted(
        inspection["file_records"],
        key=lambda r: (r["class_name"], r["path"]),
    )

    clean_counter = 0
    for rec in sorted_records:
        cname = rec["class_name"]

        if not rec["is_valid"]:
            per_class[cname]["invalid_excluded"] += 1
            excluded_invalid.append({
                "class_name": cname,
                "crop": rec["crop"],
                "raw_path": rec["path"],
                "file_size_bytes": rec["file_size_bytes"],
                "reason": rec["reason"],
            })
            continue

        # Check all three image hashes against already-accepted clean images
        match_reasons: List[str] = []
        matched_ref: Optional[Dict[str, Any]] = None

        if rec["raw_md5"] in seen_raw_md5:
            match_reasons.append("raw_md5")
            matched_ref = matched_ref or seen_raw_md5[rec["raw_md5"]]
        if rec["pixel_md5"] in seen_pixel_md5:
            match_reasons.append("pixel_md5")
            matched_ref = matched_ref or seen_pixel_md5[rec["pixel_md5"]]
        if rec["dhash64"] in seen_dhash:
            match_reasons.append("dhash64")
            matched_ref = matched_ref or seen_dhash[rec["dhash64"]]

        if matched_ref is not None:
            same_class = matched_ref["class_name"] == cname
            per_class[cname]["duplicates_removed"] += 1
            if not same_class:
                per_class[cname]["cross_class_duplicates"] += 1
            excluded_duplicates.append({
                "class_name": cname,
                "crop": rec["crop"],
                "duplicate_path": rec["path"],
                "kept_original_class": matched_ref["class_name"],
                "kept_original_path": matched_ref["path"],
                "same_class": same_class,
                "match_type": "+".join(match_reasons),
                "raw_md5": rec["raw_md5"],
                "pixel_md5": rec["pixel_md5"],
                "dhash64": rec["dhash64"],
            })
            continue

        # Accept as unique clean image
        seen_raw_md5[rec["raw_md5"]] = rec
        seen_pixel_md5[rec["pixel_md5"]] = rec
        seen_dhash[rec["dhash64"]] = rec

        clean_counter += 1
        per_class[cname]["clean_unique"] += 1
        if rec.get("converted_to_rgb"):
            per_class[cname]["non_rgb_converted"] += 1
            converted_non_rgb.append({
                "class": cname,
                "path": rec["path"],
                "original_mode": rec["original_mode"],
            })

        clean_records.append({
            "image_id": f"IMG_{clean_counter:05d}",
            "class_index": rec["class_index"],
            "class_name": cname,
            "crop": rec["crop"],
            "disease": rec["disease"],
            "is_healthy": rec["is_healthy"],
            "raw_path": rec["path"],
            "abs_path": rec["abs_path"],
            "filename": rec["filename"],
            "extension": rec["extension"],
            "original_mode": rec["original_mode"],
            "converted_to_rgb": rec["converted_to_rgb"],
            "original_width": rec["original_width"],
            "original_height": rec["original_height"],
            "raw_md5": rec["raw_md5"],
            "pixel_md5": rec["pixel_md5"],
            "dhash64": rec["dhash64"],
        })

    return {
        "label_verification": inspection["label_verification"],
        "per_class": per_class,
        "clean_records": clean_records,
        "excluded_invalid": excluded_invalid,
        "excluded_duplicates": excluded_duplicates,
        "converted_non_rgb": converted_non_rgb,
        "totals": {
            "raw_total_files": inspection["totals"]["raw_total_files"],
            "invalid_excluded": len(excluded_invalid),
            "duplicates_removed": len(excluded_duplicates),
            "cross_class_duplicates": sum(1 for d in excluded_duplicates if not d["same_class"]),
            "non_rgb_converted": len(converted_non_rgb),
            "clean_unique": len(clean_records),
        },
    }


# ---------------------------------------------------------------------------
# Block 2: Save Cleaning Audit Logs & Clean Manifest CSV
# ---------------------------------------------------------------------------
def save_cleaning_outputs(
    cleaning_result: Dict[str, Any],
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Dict[str, Path]:
    """Saves clean_manifest.csv, excluded_invalid_files.csv, and excluded_duplicate_files.csv."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    clean_csv = reports_dir / "clean_manifest.csv"
    with open(clean_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CLEAN_MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cleaning_result["clean_records"])

    invalid_csv = reports_dir / "excluded_invalid_files.csv"
    with open(invalid_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_name", "crop", "raw_path", "file_size_bytes", "reason"],
        )
        writer.writeheader()
        writer.writerows(cleaning_result["excluded_invalid"])

    dup_csv = reports_dir / "excluded_duplicate_files.csv"
    with open(dup_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_name",
                "crop",
                "duplicate_path",
                "kept_original_class",
                "kept_original_path",
                "same_class",
                "match_type",
                "raw_md5",
                "pixel_md5",
                "dhash64",
            ],
        )
        writer.writeheader()
        writer.writerows(cleaning_result["excluded_duplicates"])

    summary_json = reports_dir / "cleaning_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "totals": cleaning_result["totals"],
                "excluded_invalid": cleaning_result["excluded_invalid"],
                "excluded_duplicates": cleaning_result["excluded_duplicates"],
                "converted_non_rgb": cleaning_result["converted_non_rgb"],
                "per_class": cleaning_result["per_class"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "clean_manifest_csv": clean_csv,
        "excluded_invalid_csv": invalid_csv,
        "excluded_duplicates_csv": dup_csv,
        "cleaning_summary_json": summary_json,
    }


def run_cleaning(
    raw_dir: Path = DEFAULT_RAW_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """Convenience entrypoint running raw inspection + safe non-destructive cleaning."""
    inspection = inspect_raw_dataset(raw_dir)
    result = clean_dataset_records(inspection)
    if write_outputs:
        result["output_files"] = {k: str(v) for k, v in save_cleaning_outputs(result, reports_dir).items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw crop disease dataset safely without deleting originals.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--no-write", action="store_true", help="Run cleaning audit without writing CSV/JSON outputs.")
    args = parser.parse_args()

    print(f"Running non-destructive cleaning audit on: {args.raw_dir}")
    res = run_cleaning(args.raw_dir, args.reports_dir, write_outputs=not args.no_write)
    t = res["totals"]
    print("=" * 72)
    print(f"Raw Total Files        : {t['raw_total_files']}")
    print(f"Invalid Files Excluded : {t['invalid_excluded']}")
    print(f"Duplicates Excluded    : {t['duplicates_removed']} (cross-class={t['cross_class_duplicates']})")
    print(f"Non-RGB Normalized     : {t['non_rgb_converted']}")
    print(f"Clean Unique Retained  : {t['clean_unique']}")
    if "output_files" in res:
        for label, path in res["output_files"].items():
            print(f"  {label:24s}: {path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
