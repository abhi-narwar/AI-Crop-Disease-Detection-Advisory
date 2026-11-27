"""
Dataset Directory Inspection, Label Verification & Inventory Audit
AI-Enabled Crop Disease Detection and Advisory System

Simple English Overview:
- Walks through dataset/raw/ (and dataset/processed/ if present) strictly read-only.
- Confirms the 3 crops (Bell Pepper, Potato, Tomato) and all 15 disease/healthy folders match saved_models/class_names.json.
- Checks every single file for 0-byte empties, corrupted images, file extensions, color modes, dimensions, and hashes.
- Saves an accurate inventory CSV and JSON report without inventing counts or modifying raw data.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.preprocess_image import inspect_image_file

DEFAULT_RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
DEFAULT_CLASS_NAMES_JSON = PROJECT_ROOT / "saved_models" / "class_names.json"
DEFAULT_ADVISORY_JSON = PROJECT_ROOT / "backend" / "advisory.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "dataset" / "reports"

RAW_CROP_FOLDER_MAP: Dict[str, str] = {
    "Pepper": "Bell Pepper",
    "Potato": "Potato",
    "Tomato": "Tomato",
}

EXPECTED_CLASS_CATALOG: Dict[str, Dict[str, Any]] = {
    "Pepper__bell___Bacterial_spot": {"crop": "Bell Pepper", "raw_crop_dir": "Pepper", "disease": "Bacterial Spot", "is_healthy": False},
    "Pepper__bell___healthy": {"crop": "Bell Pepper", "raw_crop_dir": "Pepper", "disease": "Healthy", "is_healthy": True},
    "Potato___Early_blight": {"crop": "Potato", "raw_crop_dir": "Potato", "disease": "Early Blight", "is_healthy": False},
    "Potato___Late_blight": {"crop": "Potato", "raw_crop_dir": "Potato", "disease": "Late Blight", "is_healthy": False},
    "Potato___healthy": {"crop": "Potato", "raw_crop_dir": "Potato", "disease": "Healthy", "is_healthy": True},
    "Tomato_Bacterial_spot": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Bacterial Spot", "is_healthy": False},
    "Tomato_Early_blight": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Early Blight", "is_healthy": False},
    "Tomato_Late_blight": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Late Blight", "is_healthy": False},
    "Tomato_Leaf_Mold": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Leaf Mold", "is_healthy": False},
    "Tomato_Septoria_leaf_spot": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Septoria Leaf Spot", "is_healthy": False},
    "Tomato_Spider_mites_Two_spotted_spider_mite": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Two-Spotted Spider Mites", "is_healthy": False},
    "Tomato__Target_Spot": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Target Spot", "is_healthy": False},
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Tomato Yellow Leaf Curl Virus (TYLCV)", "is_healthy": False},
    "Tomato__Tomato_mosaic_virus": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Tomato Mosaic Virus (ToMV)", "is_healthy": False},
    "Tomato_healthy": {"crop": "Tomato", "raw_crop_dir": "Tomato", "disease": "Healthy", "is_healthy": True},
}


# ---------------------------------------------------------------------------
# Block 1: Verify Crop Folders, Class Names & External JSON Alignment
# ---------------------------------------------------------------------------
def verify_labels_and_classes(
    raw_dir: Path,
    class_names_json: Path = DEFAULT_CLASS_NAMES_JSON,
    advisory_json: Path = DEFAULT_ADVISORY_JSON,
) -> Dict[str, Any]:
    """
    Validates that dataset/raw/ contains the 3 expected crop folders and 15 disease/healthy classes,
    with no stray unlabelled files and exact alignment with saved_models/class_names.json & backend/advisory.json.
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    found_crop_dirs = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
    stray_root_files = [str(p.relative_to(PROJECT_ROOT)).replace("\\", "/") for p in raw_dir.iterdir() if p.is_file()]
    stray_crop_files: List[str] = []
    discovered_classes: Dict[str, Dict[str, str]] = {}
    prefix_mismatches: List[str] = []

    for crop_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for item in sorted(crop_dir.iterdir()):
            if item.is_file():
                stray_crop_files.append(str(item.relative_to(PROJECT_ROOT)).replace("\\", "/"))
            elif item.is_dir():
                cname = item.name
                expected_meta = EXPECTED_CLASS_CATALOG.get(cname)
                discovered_classes[cname] = {
                    "raw_crop_dir": crop_dir.name,
                    "crop": RAW_CROP_FOLDER_MAP.get(crop_dir.name, "Unknown"),
                    "path": str(item.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                }
                if expected_meta and expected_meta["raw_crop_dir"] != crop_dir.name:
                    prefix_mismatches.append(f"{cname} found under {crop_dir.name}, expected {expected_meta['raw_crop_dir']}")

    expected_set = set(EXPECTED_CLASS_CATALOG.keys())
    found_set = set(discovered_classes.keys())
    missing_classes = sorted(expected_set - found_set)
    unexpected_classes = sorted(found_set - expected_set)

    # Check alignment with saved_models/class_names.json and backend/advisory.json
    model_classes_match = True
    advisory_classes_match = True
    if class_names_json.exists():
        cls_payload = json.loads(class_names_json.read_text(encoding="utf-8"))
        model_classes_match = cls_payload.get("class_names", []) == sorted(EXPECTED_CLASS_CATALOG.keys())
    if advisory_json.exists():
        adv_payload = json.loads(advisory_json.read_text(encoding="utf-8"))
        advisory_classes_match = set(adv_payload.keys()) == expected_set

    crops_verified = sorted(RAW_CROP_FOLDER_MAP[c] for c in found_crop_dirs if c in RAW_CROP_FOLDER_MAP)
    labels_valid = (
        set(found_crop_dirs) == set(RAW_CROP_FOLDER_MAP.keys())
        and not missing_classes
        and not unexpected_classes
        and not stray_root_files
        and not stray_crop_files
        and not prefix_mismatches
        and model_classes_match
        and advisory_classes_match
    )

    return {
        "labels_valid": labels_valid,
        "raw_crop_dirs": found_crop_dirs,
        "crops": crops_verified,
        "num_classes": len(discovered_classes),
        "ordered_class_names": sorted(discovered_classes.keys()),
        "missing_classes": missing_classes,
        "unexpected_classes": unexpected_classes,
        "stray_root_files": stray_root_files,
        "stray_crop_files": stray_crop_files,
        "prefix_mismatches": prefix_mismatches,
        "model_class_names_aligned": model_classes_match,
        "advisory_classes_aligned": advisory_classes_match,
    }


# ---------------------------------------------------------------------------
# Block 2: Full File-by-File Inspection of dataset/raw/
# ---------------------------------------------------------------------------
def inspect_raw_dataset(raw_dir: Path = DEFAULT_RAW_DIR) -> Dict[str, Any]:
    """
    Scans every file in dataset/raw/{Pepper,Potato,Tomato}/<class>/ strictly read-only.
    Collects exact counts, extensions, image sizes, color modes, invalid/corrupt files, and hash collisions.
    """
    label_check = verify_labels_and_classes(raw_dir)
    ordered_classes = label_check["ordered_class_names"]

    file_records: List[Dict[str, Any]] = []
    per_class_summary: Dict[str, Dict[str, Any]] = {}
    ext_counts: Counter = Counter()
    mode_counts: Counter = Counter()
    size_counts: Counter = Counter()

    raw_md5_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    pixel_md5_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    dhash_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for class_idx, cname in enumerate(ordered_classes):
        meta = EXPECTED_CLASS_CATALOG.get(cname, {"crop": "Unknown", "raw_crop_dir": "Unknown", "disease": cname, "is_healthy": False})
        cls_dir = raw_dir / meta["raw_crop_dir"] / cname
        files = sorted(p for p in cls_dir.iterdir() if p.is_file())

        valid_cnt = 0
        invalid_cnt = 0
        non_rgb_cnt = 0

        for fpath in files:
            info = inspect_image_file(fpath)
            ext_counts[info["extension"]] += 1

            record = {
                "class_index": class_idx,
                "class_name": cname,
                "crop": meta["crop"],
                "disease": meta["disease"],
                "is_healthy": meta["is_healthy"],
                "filename": fpath.name,
                "abs_path": str(fpath),
                **info,
            }
            file_records.append(record)

            if info["is_valid"]:
                valid_cnt += 1
                mode_counts[info["original_mode"]] += 1
                size_counts[f"{info['original_width']}x{info['original_height']}"] += 1
                if info["converted_to_rgb"]:
                    non_rgb_cnt += 1
                raw_md5_groups[info["raw_md5"]].append(record)
                pixel_md5_groups[info["pixel_md5"]].append(record)
                dhash_groups[info["dhash64"]].append(record)
            else:
                invalid_cnt += 1

        per_class_summary[cname] = {
            "class_index": class_idx,
            "crop": meta["crop"],
            "disease": meta["disease"],
            "is_healthy": meta["is_healthy"],
            "raw_total_files": len(files),
            "readable_files": valid_cnt,
            "invalid_or_corrupt": invalid_cnt,
            "non_rgb_files": non_rgb_cnt,
        }

    def summarize_hash_groups(groups: Dict[str, List[Dict[str, Any]]]) -> Tuple[int, int]:
        dup_groups = [v for v in groups.values() if len(v) > 1]
        extra_files = sum(len(v) - 1 for v in dup_groups)
        cross_class = sum(1 for v in dup_groups if len({r["class_name"] for r in v}) > 1)
        return extra_files, cross_class

    raw_dup_count, raw_cross = summarize_hash_groups(raw_md5_groups)
    pix_dup_count, pix_cross = summarize_hash_groups(pixel_md5_groups)
    dhash_dup_count, dhash_cross = summarize_hash_groups(dhash_groups)

    return {
        "label_verification": label_check,
        "totals": {
            "raw_total_files": len(file_records),
            "readable_files": sum(1 for r in file_records if r["is_valid"]),
            "invalid_or_corrupt": sum(1 for r in file_records if not r["is_valid"]),
            "non_rgb_files": sum(1 for r in file_records if r.get("converted_to_rgb")),
            "raw_md5_duplicate_files": raw_dup_count,
            "raw_md5_cross_class_groups": raw_cross,
            "pixel_md5_duplicate_files": pix_dup_count,
            "pixel_md5_cross_class_groups": pix_cross,
            "dhash64_duplicate_files": dhash_dup_count,
            "dhash64_cross_class_groups": dhash_cross,
        },
        "extensions": dict(ext_counts),
        "color_modes": dict(mode_counts),
        "image_sizes": dict(size_counts),
        "per_class": per_class_summary,
        "file_records": file_records,
    }


# ---------------------------------------------------------------------------
# Block 3: Inspect Existing Processed Directory (If Present)
# ---------------------------------------------------------------------------
def inspect_processed_directory(processed_dir: Path = DEFAULT_PROCESSED_DIR) -> Dict[str, Any]:
    """Inspects existing dataset/processed/{train,val,test}/ directories without changing files."""
    if not processed_dir.is_dir():
        return {"exists": False, "splits": {}}

    splits_info: Dict[str, Any] = {}
    for split in ("train", "val", "test"):
        split_dir = processed_dir / split
        if not split_dir.is_dir():
            splits_info[split] = {"exists": False, "classes": {}, "total_images": 0}
            continue
        cls_counts = {}
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            cls_counts[cls_dir.name] = sum(1 for f in cls_dir.iterdir() if f.is_file())
        splits_info[split] = {
            "exists": True,
            "num_classes": len(cls_counts),
            "total_images": sum(cls_counts.values()),
            "per_class": cls_counts,
        }
    return {"exists": True, "splits": splits_info}


def save_inspection_outputs(
    inspection: Dict[str, Any],
    processed_inspection: Dict[str, Any],
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Tuple[Path, Path]:
    """Saves per-class inspection CSV and full inspection JSON summary under dataset/reports/."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "dataset_inventory.csv"
    json_path = reports_dir / "raw_inspection.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_index",
                "class_name",
                "crop",
                "disease",
                "is_healthy",
                "raw_total_files",
                "readable_files",
                "invalid_or_corrupt",
                "non_rgb_files",
            ],
        )
        writer.writeheader()
        for cname in sorted(inspection["per_class"].keys()):
            writer.writerow({"class_name": cname, **inspection["per_class"][cname]})

    # Omit huge per-file record list when persisting summary JSON
    summary_payload = {
        "label_verification": inspection["label_verification"],
        "totals": inspection["totals"],
        "extensions": inspection["extensions"],
        "color_modes": inspection["color_modes"],
        "image_sizes": inspection["image_sizes"],
        "per_class": inspection["per_class"],
        "existing_processed_directory": processed_inspection,
    }
    json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw and processed crop disease dataset directories.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--no-write", action="store_true", help="Print inspection summary without writing files.")
    args = parser.parse_args()

    print(f"Inspecting raw dataset: {args.raw_dir}")
    inspection = inspect_raw_dataset(args.raw_dir)
    processed_info = inspect_processed_directory(args.processed_dir)

    lvl = inspection["label_verification"]
    tot = inspection["totals"]
    print("=" * 72)
    print(f"Crops Verified ({len(lvl['crops'])}) : {lvl['crops']}")
    print(f"Classes Verified ({lvl['num_classes']}): valid={lvl['labels_valid']} | model_aligned={lvl['model_class_names_aligned']} | advisory_aligned={lvl['advisory_classes_aligned']}")
    print(f"Raw Total Files     : {tot['raw_total_files']} | Readable: {tot['readable_files']} | Invalid/Corrupt: {tot['invalid_or_corrupt']}")
    print(f"Extensions          : {inspection['extensions']}")
    print(f"Color Modes         : {inspection['color_modes']} | Sizes: {inspection['image_sizes']}")
    print(f"Duplicates Found    : raw_md5={tot['raw_md5_duplicate_files']} | pixel_md5={tot['pixel_md5_duplicate_files']} | dhash64={tot['dhash64_duplicate_files']} (cross-class={tot['dhash64_cross_class_groups']})")
    if processed_info["exists"]:
        split_summary = {s: v.get("total_images", 0) for s, v in processed_info["splits"].items()}
        print(f"Existing Processed  : {split_summary}")
    print("=" * 72)

    if not args.no_write:
        csv_p, json_p = save_inspection_outputs(inspection, processed_info, args.reports_dir)
        print(f"Saved inventory CSV : {csv_p}")
        print(f"Saved summary JSON  : {json_p}")

    if not lvl["labels_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
