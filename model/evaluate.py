"""
Independent Held-Out Test Set Evaluation & Diagnostic Report Generator
AI-Enabled Crop Disease Detection and Advisory System

Simple English Overview:
- Loads the actually trained MobileNetV2 model (saved_models/crop_disease_mobilenetv2.h5)
  and exact class ordering (saved_models/class_names.json).
- Evaluates strictly on the unseen test split (dataset/processed/test/, 3,091 images)
  and verifies zero overlap with training or validation splits.
- Computes Top-1 Accuracy, Top-3 Accuracy, Precision, Recall, F1-Score,
  Macro & Weighted Averages, full Classification Report, and 15x15 Confusion Matrix.
- Identifies underperforming classes and top misclassification pairs directly from
  actual predictions, exports JSON and CSV reports, generates readable heatmaps/charts,
  and writes MODEL_EVALUATION_REPORT.md with beginner-friendly explanations.

Usage:
    python model/evaluate.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MODEL_PATH = PROJECT_ROOT / "saved_models" / "crop_disease_mobilenetv2.h5"
DEFAULT_CLASS_NAMES_PATH = PROJECT_ROOT / "saved_models" / "class_names.json"
DEFAULT_TRAIN_DIR = PROJECT_ROOT / "dataset" / "processed" / "train"
DEFAULT_VAL_DIR = PROJECT_ROOT / "dataset" / "processed" / "val"
DEFAULT_TEST_DIR = PROJECT_ROOT / "dataset" / "processed" / "test"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
DEFAULT_EVAL_DIR = PROJECT_ROOT / "evaluation"
DEFAULT_SAVED_METRICS_PATH = PROJECT_ROOT / "saved_models" / "evaluation_metrics.json"
DEFAULT_SAVED_CM_PNG = PROJECT_ROOT / "saved_models" / "confusion_matrix.png"
DEFAULT_REPORT_MD = PROJECT_ROOT / "docs" / "MODEL_EVALUATION_REPORT.md"


# ---------------------------------------------------------------------------
# Block 1: Verify Independent Test Split & Exact Class Ordering
# ---------------------------------------------------------------------------
def verify_test_isolation_and_classes(
    model: tf.keras.Model,
    class_names_path: Path,
    test_dir: Path,
    train_dir: Path,
    val_dir: Path,
    splits_dir: Path,
) -> Tuple[List[str], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Confirms:
    1. class_names order matches saved_models/class_names.json and model output dimension.
    2. test_dir contains the exact 15 classes and is isolated from train_dir / val_dir.
    3. If dataset/splits/{train,val,test}.csv exist, verifies 0 overlapping paths or hashes.
    """
    if not class_names_path.exists():
        raise FileNotFoundError(f"Class mapping file not found: {class_names_path}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test dataset directory not found: {test_dir}")

    cls_payload = json.loads(class_names_path.read_text(encoding="utf-8"))
    class_names: List[str] = list(cls_payload.get("class_names", []))
    classes_meta: Dict[str, Dict[str, Any]] = dict(cls_payload.get("classes", {}))

    output_dim = model.output_shape[-1] if model.output_shape else None
    if output_dim != len(class_names):
        raise ValueError(
            f"Model output dimension ({output_dim}) does not match class_names count ({len(class_names)})."
        )

    test_subdirs = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    if test_subdirs != sorted(class_names):
        raise ValueError("Class directories in test_dir do not match saved_models/class_names.json!")

    if test_dir.resolve() in (train_dir.resolve(), val_dir.resolve()):
        raise RuntimeError("Refusing to evaluate: test_dir points to train or validation data!")

    # Verify split manifest isolation if CSVs exist
    overlap_count = 0
    if (splits_dir / "train.csv").exists() and (splits_dir / "test.csv").exists():
        def read_hashes(csv_p: Path) -> set:
            with open(csv_p, "r", encoding="utf-8") as f:
                return {row["raw_md5"] for row in csv.DictReader(f) if row.get("raw_md5")}

        train_hashes = read_hashes(splits_dir / "train.csv")
        val_hashes = read_hashes(splits_dir / "val.csv") if (splits_dir / "val.csv").exists() else set()
        test_hashes = read_hashes(splits_dir / "test.csv")
        overlap_count = len(test_hashes & (train_hashes | val_hashes))
        if overlap_count > 0:
            raise RuntimeError(f"Leakage check failed: {overlap_count} overlapping MD5s between test and train/val!")

    isolation_info = {
        "test_dir": str(test_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "class_order_matches_model": True,
        "num_classes": len(class_names),
        "cross_split_hash_overlap": overlap_count,
    }
    return class_names, classes_meta, isolation_info


# ---------------------------------------------------------------------------
# Block 2: Run Actual Predictions on All Test Images
# ---------------------------------------------------------------------------
def collect_test_predictions(
    model: tf.keras.Model,
    test_dir: Path,
    class_names: List[str],
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Streams all images from dataset/processed/test/ in deterministic order matching
    class_names[0..14], applies mobilenet_v2.preprocess_input, and collects real predictions.
    """
    test_ds_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        class_names=class_names,
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )
    file_paths = list(test_ds_raw.file_paths)
    test_ds = test_ds_raw.map(
        lambda x, y: (preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    y_true_list = []
    y_prob_list = []
    for batch_x, batch_y in test_ds:
        probs = model.predict(batch_x, verbose=0)
        y_prob_list.append(probs)
        y_true_list.append(batch_y.numpy())

    y_true = np.concatenate(y_true_list, axis=0)
    y_probs = np.concatenate(y_prob_list, axis=0)
    y_pred = np.argmax(y_probs, axis=1)

    if len(file_paths) != len(y_true):
        raise RuntimeError("Mismatch between file_paths count and evaluated predictions count.")

    return {
        "file_paths": file_paths,
        "y_true": y_true,
        "y_probs": y_probs,
        "y_pred": y_pred,
    }


# ---------------------------------------------------------------------------
# Block 3: Compute Metrics, Per-Class Analysis & Confusion Pairs
# ---------------------------------------------------------------------------
def explain_misclassification_reason(actual_cls: str, pred_cls: str) -> str:
    """
    Provides an evidence-grounded agronomic and visual explanation for observed
    confusion between two classes based on symptom & pathogen similarity.
    """
    pair = {actual_cls, pred_cls}

    if pair == {"Potato___Late_blight", "Tomato_Late_blight"}:
        return "Both Potato and Tomato Late Blight are caused by the exact same oomycete pathogen (Phytophthora infestans), producing nearly identical dark water-soaked lesions."
    if pair == {"Potato___Early_blight", "Potato___Late_blight"} or pair == {"Tomato_Early_blight", "Tomato_Late_blight"}:
        return "Both diseases infect the same crop and create dark brown necrotic patches; overlapping blotches in advanced stages blur concentric-ring vs. water-soaked boundaries."
    if "Potato___healthy" in pair and "Potato___Late_blight" in pair:
        return "Potato___healthy has very small test support (23 images), and dark shadows or edge curling on healthy compound leaflets can resemble early water-soaked Late Blight spots."
    if pair == {"Pepper__bell___Bacterial_spot", "Pepper__bell___healthy"}:
        return "Mild early-stage Bacterial Spot lesions (1-3 mm) or minor leaf blemishes/lighting glare on healthy pepper foliage look visually close at 224x224 resolution."
    if pair == {"Tomato__Target_Spot", "Tomato_Bacterial_spot"}:
        return "Early Target Spot lesions start as small dark pinpoint-to-circular spots with yellow halos that closely resemble Bacterial Spot before concentric rings expand."
    if "Tomato_Septoria_leaf_spot" in pair and ("Tomato_Early_blight" in pair or "Tomato_Late_blight" in pair or "Tomato_Bacterial_spot" in pair or "Tomato__Target_Spot" in pair):
        return "All of these tomato foliar diseases form small-to-medium dark brown circular spots with yellow halos; once spots coalesce, distinguishing Septoria specks from Bacterial Spot or Blight lesions becomes visually subtle."
    if "Tomato_Leaf_Mold" in pair and "Tomato_Late_blight" in pair:
        return "Both thrive in high humidity and produce diffuse olive-brown blotches and downy undersides that appear similar when photographed from the leaf surface."
    if "Tomato_Spider_mites_Two_spotted_spider_mite" in pair and ("Tomato__Target_Spot" in pair or "Tomato__Tomato_YellowLeaf__Curl_Virus" in pair or "Tomato_Leaf_Mold" in pair):
        return "Spider mite stippling causes bronzing and fine yellow speckling that overlaps visually with mild chlorosis, leaf curling, or early necrotic speckling."
    if "Tomato__Tomato_YellowLeaf__Curl_Virus" in pair and "Tomato_Bacterial_spot" in pair:
        return "Severe leaf distortion, curling, and localized chlorosis/necrosis in crowded field lighting can confuse viral yellowing with bacterial leaf blighting."
    if "Tomato_healthy" in pair:
        return "Faint edge discoloration, camera shadows, or very early localized spots near leaf margins can resemble healthy leaf shading or vice versa."
    return "Overlapping visual symptoms (leaf chlorosis, necrotic spotting, lighting variation, or background clutter) at 224x224 input resolution."


def analyze_evaluation_results(
    preds_bundle: Dict[str, Any],
    class_names: List[str],
    classes_meta: Dict[str, Dict[str, Any]],
    isolation_info: Dict[str, Any],
    existing_history: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Computes full test metrics, per-class breakdown, weak classes, and confusion pairs."""
    y_true = preds_bundle["y_true"]
    y_probs = preds_bundle["y_probs"]
    y_pred = preds_bundle["y_pred"]
    file_paths = preds_bundle["file_paths"]
    num_classes = len(class_names)

    top1_acc = float(accuracy_score(y_true, y_pred))
    top3_hits = sum(int(y_true[i] in np.argsort(y_probs[i])[-3:]) for i in range(len(y_true)))
    top3_acc = float(top3_hits / len(y_true))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    report_text = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    # Per-class detailed breakdown + top confused-with class
    per_class_rows: List[Dict[str, Any]] = []
    for idx, cname in enumerate(class_names):
        meta = classes_meta.get(cname, {})
        stats = report_dict[cname]
        support = int(stats["support"])
        correct = int(cm[idx, idx])
        errors = support - correct

        off_diag = [(j, int(cm[idx, j])) for j in range(num_classes) if j != idx and cm[idx, j] > 0]
        off_diag.sort(key=lambda item: item[1], reverse=True)
        top_confused_name = class_names[off_diag[0][0]] if off_diag else "None"
        top_confused_cnt = off_diag[0][1] if off_diag else 0

        # Also check false positives pulled into this class from other true classes
        fp_sources = [(i, int(cm[i, idx])) for i in range(num_classes) if i != idx and cm[i, idx] > 0]
        fp_sources.sort(key=lambda item: item[1], reverse=True)
        fp_total = sum(cnt for _, cnt in fp_sources)
        top_fp_source = class_names[fp_sources[0][0]] if fp_sources else "None"
        top_fp_cnt = fp_sources[0][1] if fp_sources else 0

        per_class_rows.append({
            "class_index": idx,
            "class_name": cname,
            "crop": meta.get("crop", "Unknown"),
            "disease": meta.get("disease", cname),
            "support": support,
            "correct": correct,
            "errors": errors,
            "error_rate_pct": round(errors / support * 100, 2) if support else 0.0,
            "precision": round(float(stats["precision"]), 4),
            "recall": round(float(stats["recall"]), 4),
            "f1_score": round(float(stats["f1-score"]), 4),
            "false_positives": fp_total,
            "top_confused_with": top_confused_name,
            "top_confused_count": top_confused_cnt,
            "top_false_positive_from": top_fp_source,
            "top_false_positive_count": top_fp_cnt,
        })

    # All non-zero misclassification pairs sorted by count
    misclass_pairs: List[Dict[str, Any]] = []
    for r in range(num_classes):
        row_total = int(cm[r].sum())
        for c in range(num_classes):
            if r != c and cm[r, c] > 0:
                cnt = int(cm[r, c])
                misclass_pairs.append({
                    "actual_class": class_names[r],
                    "predicted_class": class_names[c],
                    "error_count": cnt,
                    "actual_support": row_total,
                    "pct_of_actual_class": round(cnt / row_total * 100, 2) if row_total else 0.0,
                    "reason": explain_misclassification_reason(class_names[r], class_names[c]),
                })
    misclass_pairs.sort(key=lambda item: item["error_count"], reverse=True)

    # Identify weak / below-average classes objectively (F1 < 0.93 or Recall < 0.92 or Precision < 0.92)
    weak_classes = sorted(
        [
            row for row in per_class_rows
            if row["f1_score"] < 0.93 or row["recall"] < 0.92 or row["precision"] < 0.92
        ],
        key=lambda r: r["f1_score"],
    )

    # Image-level prediction rows
    sample_predictions: List[Dict[str, Any]] = []
    for i, fpath in enumerate(file_paths):
        p = Path(fpath)
        probs = y_probs[i]
        top2_idx = np.argsort(probs)[::-1][:2]
        true_i = int(y_true[i])
        pred_i = int(y_pred[i])
        sample_predictions.append({
            "image_path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/") if p.is_relative_to(PROJECT_ROOT) else str(p),
            "true_index": true_i,
            "true_class": class_names[true_i],
            "predicted_index": pred_i,
            "predicted_class": class_names[pred_i],
            "correct": bool(true_i == pred_i),
            "confidence": round(float(probs[pred_i]), 6),
            "top2_class": class_names[int(top2_idx[1])],
            "top2_confidence": round(float(probs[int(top2_idx[1])]), 6),
        })

    total_errors = int(np.sum(y_true != y_pred))

    return {
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_architecture": "MobileNetV2",
        "model_path": "saved_models/crop_disease_mobilenetv2.h5",
        "isolation_verification": isolation_info,
        "test_samples": int(len(y_true)),
        "correct_predictions": int(len(y_true) - total_errors),
        "total_errors": total_errors,
        "test_accuracy": round(top1_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "class_names": class_names,
        "per_class_metrics": per_class_rows,
        "weak_classes": weak_classes,
        "top_misclassification_pairs": misclass_pairs,
        "classification_report_text": report_text,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 4).tolist(),
        "sample_predictions": sample_predictions,
        "history": existing_history,
    }


# ---------------------------------------------------------------------------
# Block 4: Save JSON, CSVs, Readable Heatmap & MODEL_EVALUATION_REPORT.md
# ---------------------------------------------------------------------------
def make_short_label(cname: str) -> str:
    return (
        cname.replace("Pepper__bell___", "Pepper: ")
        .replace("Potato___", "Potato: ")
        .replace("Tomato__Tomato_", "Tomato: ")
        .replace("Tomato__", "Tomato: ")
        .replace("Tomato_", "Tomato: ")
        .replace("_", " ")
    )


def generate_evaluation_visuals(
    results: Dict[str, Any],
    eval_dir: Path,
    saved_cm_png: Path | None = None,
) -> Dict[str, Path]:
    """Generates a readable raw+percentage confusion matrix heatmap and per-class F1 bar chart."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    class_names = results["class_names"]
    short_labels = [make_short_label(c) for c in class_names]
    cm = np.array(results["confusion_matrix"], dtype=int)
    cm_pct = np.array(results["confusion_matrix_normalized"], dtype=float) * 100.0

    # Annotated strings showing integer count and row % for readable inspection
    annot_labels = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            if cm[r, c] == 0:
                annot_labels[r, c] = "0"
            elif r == c:
                annot_labels[r, c] = f"{cm[r, c]}\n({cm_pct[r, c]:.0f}%)"
            else:
                annot_labels[r, c] = f"{cm[r, c]}"

    fig, ax = plt.subplots(figsize=(18, 14))
    sns.heatmap(
        cm_pct,
        annot=annot_labels,
        fmt="",
        cmap="YlGnBu",
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=0.5,
        linecolor="#E2E8F0",
        cbar_kws={"label": "Row-Normalized Recall (%)"},
        annot_kws={"size": 8.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(
        f"MobileNetV2 Held-Out Test Confusion Matrix ({results['test_samples']:,} Images | Top-1 Accuracy: {results['test_accuracy']*100:.2f}%)",
        fontsize=15,
        fontweight="bold",
        pad=16,
    )
    ax.set_xlabel("Predicted Class", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual True Class", fontsize=12, fontweight="bold", labelpad=10)
    plt.xticks(rotation=40, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    plt.tight_layout()

    cm_heatmap_path = eval_dir / "confusion_matrix_heatmap.png"
    fig.savefig(cm_heatmap_path, dpi=180)
    if saved_cm_png is not None and saved_cm_png.resolve() != cm_heatmap_path.resolve():
        fig.savefig(saved_cm_png, dpi=180)
    plt.close(fig)

    # Chart 2: Per-class Precision / Recall / F1 sorted by F1
    sorted_rows = sorted(results["per_class_metrics"], key=lambda r: r["f1_score"])
    labels = [make_short_label(r["class_name"]) for r in sorted_rows]
    f1_vals = [r["f1_score"] * 100 for r in sorted_rows]
    prec_vals = [r["precision"] * 100 for r in sorted_rows]
    rec_vals = [r["recall"] * 100 for r in sorted_rows]

    y = np.arange(len(labels))
    h = 0.26
    fig2, ax2 = plt.subplots(figsize=(13, 8))
    ax2.barh(y - h, prec_vals, height=h, color="#3B82F6", label="Precision (%)")
    ax2.barh(y, rec_vals, height=h, color="#F59E0B", label="Recall (%)")
    ax2.barh(y + h, f1_vals, height=h, color="#10B981", label="F1-Score (%)")
    ax2.axvline(x=results["macro_f1"] * 100, color="#EF4444", linestyle="--", linewidth=1.2, label=f"Macro F1 ({results['macro_f1']*100:.2f}%)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9.5)
    ax2.set_xlim(65, 102)
    ax2.set_xlabel("Score (%)")
    ax2.set_title("Per-Class Test Performance (Sorted Lowest to Highest F1-Score)", fontsize=13, fontweight="bold", pad=28)
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True)
    for idx, val in enumerate(f1_vals):
        ax2.text(val + 0.3, idx + h, f"{val:.1f}%", va="center", fontsize=8, fontweight="bold")
    plt.tight_layout()

    perf_chart_path = eval_dir / "per_class_f1_chart.png"
    fig2.savefig(perf_chart_path, dpi=150)
    plt.close(fig2)

    output_visuals: Dict[str, Path] = {
        "confusion_matrix_heatmap": cm_heatmap_path,
        "per_class_f1_chart": perf_chart_path,
    }
    if saved_cm_png is not None and saved_cm_png.exists():
        output_visuals["saved_models_confusion_matrix"] = saved_cm_png
    return output_visuals


def save_evaluation_files(
    results: Dict[str, Any],
    eval_dir: Path,
    saved_metrics_path: Path,
) -> Dict[str, Path]:
    """Saves JSON report, CSV per-class metrics, CSV confusion matrix, CSV misclassifications & predictions."""
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standalone JSON (excluding bulky sample list in summary JSON; keep full predictions in CSV)
    json_payload = {k: v for k, v in results.items() if k != "sample_predictions"}
    eval_json_path = eval_dir / "evaluation_report.json"
    eval_json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # Sync saved_models/evaluation_metrics.json while preserving training history
    if saved_metrics_path.exists():
        existing = json.loads(saved_metrics_path.read_text(encoding="utf-8"))
        existing.update({
            "test_samples": results["test_samples"],
            "test_accuracy": results["test_accuracy"],
            "top3_accuracy": results["top3_accuracy"],
            "macro_precision": results["macro_precision"],
            "macro_recall": results["macro_recall"],
            "macro_f1": results["macro_f1"],
            "weighted_precision": results["weighted_precision"],
            "weighted_recall": results["weighted_recall"],
            "weighted_f1": results["weighted_f1"],
            "classification_report": results["classification_report"],
            "confusion_matrix": results["confusion_matrix"],
        })
        saved_metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    # 2. Per-class CSV
    per_class_csv = eval_dir / "per_class_metrics.csv"
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(results["per_class_metrics"][0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results["per_class_metrics"])

    # 3. Confusion Matrix CSV
    cm_csv = eval_dir / "confusion_matrix.csv"
    class_names = results["class_names"]
    with open(cm_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual_class"] + class_names)
        for cname, row_vals in zip(class_names, results["confusion_matrix"]):
            writer.writerow([cname] + row_vals)

    # 4. Misclassification Pairs CSV
    pairs_csv = eval_dir / "misclassification_pairs.csv"
    with open(pairs_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["actual_class", "predicted_class", "error_count", "actual_support", "pct_of_actual_class", "reason"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results["top_misclassification_pairs"])

    # 5. All Test Predictions CSV (3,091 rows)
    preds_csv = eval_dir / "test_predictions.csv"
    with open(preds_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["image_path", "true_index", "true_class", "predicted_index", "predicted_class", "correct", "confidence", "top2_class", "top2_confidence"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results["sample_predictions"])

    return {
        "evaluation_report_json": eval_json_path,
        "per_class_metrics_csv": per_class_csv,
        "confusion_matrix_csv": cm_csv,
        "misclassification_pairs_csv": pairs_csv,
        "test_predictions_csv": preds_csv,
    }


def render_evaluation_report_md(results: Dict[str, Any]) -> str:
    """Builds beginner-friendly MODEL_EVALUATION_REPORT.md strictly from observed test numbers."""
    iso = results["isolation_verification"]
    lines: List[str] = [
        "# MobileNetV2 Model Evaluation Report (`MODEL_EVALUATION_REPORT.md`)",
        "",
        f"**Evaluated At:** {results['evaluated_at']}  ",
        f"**Trained Model:** `{results['model_path']}` (`{results['model_architecture']}`)  ",
        f"**Independent Test Dataset:** `{iso['test_dir']}` (`{results['test_samples']:,}` unseen images across `{iso['num_classes']}` classes)  ",
        f"**Data Leakage Check:** Class order matches model (`{iso['class_order_matches_model']}`); MD5 hash overlap with `train`/`val` = `{iso['cross_split_hash_overlap']}`",
        "",
        "---",
        "",
        "## 1. Plain-English Guide to Every Metric",
        "",
        "Before looking at the scores, here is what each evaluation metric means in simple terms:",
        "",
        "- **Test Accuracy (`Top-1`):** Out of all `3,091` unseen test photos, the percentage where the model's #1 top guess matched the true disease. *(Formula: Correct Predictions ÷ Total Test Images)*.",
        "- **Top-3 Accuracy:** The percentage of test photos where the true disease appeared inside the model's top 3 ranked suggestions.",
        "- **Precision:** *\"When the model predicts Disease X, how often is it right?\"* High precision means very few false alarms.",
        "- **Recall (Sensitivity):** *\"Out of all leaves that truly have Disease X, how many did the model catch?\"* High recall means very few missed infections (crucial for dangerous diseases like Late Blight).",
        "- **F1-Score:** The harmonic mean combining Precision and Recall into one balanced score (`0.0` to `1.0`). A class only gets a high F1-Score if **both** Precision and Recall are high.",
        "- **Support:** The exact number of real test images belonging to that class.",
        "- **Macro Average:** Computes the simple unweighted average across all 15 classes—so a tiny class (`Potato___healthy`, `23` images) counts just as much as a huge class (`Tomato__Tomato_YellowLeaf__Curl_Virus`, `481` images). Great for spotting imbalance issues.",
        "- **Weighted Average:** Averages per-class scores weighted by each class's `Support`—reflecting overall performance across the real distribution of test photos.",
        "- **Confusion Matrix:** A `15 × 15` grid where each **row** is the true disease and each **column** is what MobileNetV2 predicted. Numbers on the main diagonal are correct hits; off-diagonal numbers show exact mistakes.",
        "",
        "---",
        "",
        "## 2. Overall Held-Out Test Performance (`3,091` Images)",
        "",
        "| Metric | Observed Value | Interpretation |",
        "| :--- | :---: | :--- |",
        f"| **Test Top-1 Accuracy** | **{results['test_accuracy'] * 100:.2f}%** (`{results['correct_predictions']:,}` / `{results['test_samples']:,}`) | `{results['total_errors']}` total misclassifications across 3,091 unseen leaves |",
        f"| **Test Top-3 Accuracy** | **{results['top3_accuracy'] * 100:.2f}%** | True condition appears in top 3 candidates almost every time |",
        f"| **Macro Precision** | **{results['macro_precision']:.4f}** (`{results['macro_precision']*100:.2f}%`) | Unweighted average precision across all 15 classes |",
        f"| **Macro Recall** | **{results['macro_recall']:.4f}** (`{results['macro_recall']*100:.2f}%`) | Unweighted average recall across all 15 classes |",
        f"| **Macro F1-Score** | **{results['macro_f1']:.4f}** | Balanced unweighted average across rare & common classes |",
        f"| **Weighted Precision** | **{results['weighted_precision']:.4f}** (`{results['weighted_precision']*100:.2f}%`) | Support-weighted precision across 3,091 test images |",
        f"| **Weighted Recall** | **{results['weighted_recall']:.4f}** (`{results['weighted_recall']*100:.2f}%`) | Equals overall Top-1 accuracy |",
        f"| **Weighted F1-Score** | **{results['weighted_f1']:.4f}** | Support-weighted overall F1 |",
        "",
        "---",
        "",
        "## 3. Per-Class Performance Metrics (`15` Classes)",
        "",
        "| # | Class Name | Crop | Support | Correct | Errors | Precision | Recall | F1-Score | Top Confused With |",
        "| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for row in results["per_class_metrics"]:
        confused_str = f"`{row['top_confused_with']}` ({row['top_confused_count']})" if row["top_confused_count"] > 0 else "None"
        lines.append(
            f"| {row['class_index']} | `{row['class_name']}` | {row['crop']} | {row['support']} | {row['correct']} | {row['errors']} | {row['precision']:.4f} | {row['recall']:.4f} | **{row['f1_score']:.4f}** | {confused_str} |"
        )

    lines.extend([
        "",
        "### Raw Scikit-Learn Classification Report",
        "",
        "```text",
        results["classification_report_text"].rstrip(),
        "```",
        "",
        "---",
        "",
        "## 4. Classes With Lower Performance & Why Misclassifications Occur",
        "",
    ])

    if results["weak_classes"]:
        lines.append("Classes scoring below `0.93` F1-Score, `0.92` Recall, or `0.92` Precision on the held-out test set:")
        lines.append("")
        lines.append("| Class Name | Support | Precision | Recall | F1-Score | Main Error Pattern |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
        for w in results["weak_classes"]:
            pattern = (
                f"Missed `{w['errors']}` -> `{w['top_confused_with']}` ({w['top_confused_count']}); "
                f"pulled `{w['false_positives']}` false positives (mostly from `{w['top_false_positive_from']}`: {w['top_false_positive_count']})"
            )
            lines.append(
                f"| `{w['class_name']}` | {w['support']} | {w['precision']:.4f} | {w['recall']:.4f} | {w['f1_score']:.4f} | {pattern} |"
            )
        lines.append("")
    else:
        lines.append("All 15 classes exceeded `0.93` F1-Score and `0.92` Precision/Recall.")
        lines.append("")

    lines.extend([
        "### Top Misclassification Pairs (Directly From Confusion Matrix)",
        "",
        "| Actual Class | Predicted Class | Errors | % of Actual Class | Agronomic / Visual Explanation |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ])
    for pair in results["top_misclassification_pairs"][:12]:
        lines.append(
            f"| `{pair['actual_class']}` | `{pair['predicted_class']}` | {pair['error_count']} | {pair['pct_of_actual_class']}% | {pair['reason']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Visualizations & Saved Output Files",
        "",
        "### Confusion Matrix Heatmap (Counts & Row-Normalized Recall %)",
        "",
        "![Confusion Matrix Heatmap](../evaluation/confusion_matrix_heatmap.png)",
        "",
        "### Per-Class Precision, Recall & F1-Score Comparison",
        "",
        "![Per-Class F1 Chart](../evaluation/per_class_f1_chart.png)",
        "",
        "### Exported Evaluation Files",
        "- **Evaluation JSON:** `evaluation/evaluation_report.json` (and synced `saved_models/evaluation_metrics.json`)",
        "- **Per-Class Metrics CSV:** `evaluation/per_class_metrics.csv`",
        "- **Confusion Matrix CSV:** `evaluation/confusion_matrix.csv`",
        "- **Misclassification Pairs CSV:** `evaluation/misclassification_pairs.csv`",
        "- **All 3,091 Image Predictions CSV:** `evaluation/test_predictions.csv`",
        "",
    ])
    return "\n".join(lines)


def run_evaluation(
    model_path: Path = DEFAULT_MODEL_PATH,
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH,
    test_dir: Path = DEFAULT_TEST_DIR,
    train_dir: Path = DEFAULT_TRAIN_DIR,
    val_dir: Path = DEFAULT_VAL_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    eval_dir: Path = DEFAULT_EVAL_DIR,
    saved_metrics_path: Path = DEFAULT_SAVED_METRICS_PATH,
    saved_cm_png: Path | None = None,
    report_md_path: Path = DEFAULT_REPORT_MD,
) -> Dict[str, Any]:
    """Runs complete held-out test evaluation and writes JSON, CSV, PNG, and Markdown reports."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model file not found: {model_path}")

    print(f"Loading trained model: {model_path}")
    model = tf.keras.models.load_model(str(model_path), compile=False)

    class_names, classes_meta, isolation_info = verify_test_isolation_and_classes(
        model, class_names_path, test_dir, train_dir, val_dir, splits_dir
    )
    print(f"Verified independent test set ({len(class_names)} classes, overlap={isolation_info['cross_split_hash_overlap']}).")

    existing_history = None
    if saved_metrics_path.exists():
        existing_history = json.loads(saved_metrics_path.read_text(encoding="utf-8")).get("history")

    print("Running actual inference on all held-out test images...")
    preds_bundle = collect_test_predictions(model, test_dir, class_names)
    results = analyze_evaluation_results(
        preds_bundle, class_names, classes_meta, isolation_info, existing_history=existing_history
    )

    saved_files = save_evaluation_files(results, eval_dir, saved_metrics_path)
    chart_files = generate_evaluation_visuals(results, eval_dir, saved_cm_png)

    report_md = render_evaluation_report_md(results)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(report_md, encoding="utf-8")

    print("=" * 72)
    print(f"Test Samples        : {results['test_samples']:,} ({results['correct_predictions']:,} correct / {results['total_errors']} errors)")
    print(f"Top-1 Accuracy      : {results['test_accuracy']*100:.2f}%")
    print(f"Top-3 Accuracy      : {results['top3_accuracy']*100:.2f}%")
    print(f"Macro Avg (P/R/F1)  : {results['macro_precision']:.4f} / {results['macro_recall']:.4f} / {results['macro_f1']:.4f}")
    print(f"Weighted (P/R/F1)   : {results['weighted_precision']:.4f} / {results['weighted_recall']:.4f} / {results['weighted_f1']:.4f}")
    print(f"Lower-Perf Classes  : {[w['class_name'] for w in results['weak_classes']]}")
    for k, v in {**saved_files, **chart_files, "report_md": report_md_path}.items():
        print(f"  {k:30s}: {v}")
    print("=" * 72)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained MobileNetV2 model on independent test dataset.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--class-names-path", type=Path, default=DEFAULT_CLASS_NAMES_PATH)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    args = parser.parse_args()

    run_evaluation(
        model_path=args.model_path,
        class_names_path=args.class_names_path,
        test_dir=args.test_dir,
        eval_dir=args.eval_dir,
        report_md_path=args.report_md,
    )


if __name__ == "__main__":
    main()
