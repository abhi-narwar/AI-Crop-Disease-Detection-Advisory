"""
Validation-Set Temperature Scaling Calibration & Multi-Signal OOD Feature Fit
AI-Enabled Crop Disease Detection and Advisory System

Fits strictly on dataset/processed/val/ (3,095 real leaves) without altering model weights:
1. Temperature Scaling T on pre-Softmax logits (calibrates probabilities, keeps Top-1 identical).
2. 1,280-D MobileNetV2 GlobalAveragePooling2D centroids, regularized inverse covariance matrix
   (Mahalanobis distance), and top-64 PCA basis (orthogonal subspace residual) saved to
   saved_models/ood_features.npz + summary thresholds in saved_models/ood_calibration.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.utils import l2_normalize, score_ood_geometry
from backend.config import (
    MIN_CENTER_EXG_P90,
    MIN_CENTER_FOLIAGE_PCT,
    MIN_FOLIAGE_PCT,
    MIN_SPATIAL_RGB_STD,
    OOD_REJECT_COS_THRESHOLD,
    OOD_REJECT_MAHAL_THRESHOLD,
    OOD_REJECT_RESIDUAL_THRESHOLD,
    OOD_WARN_COS_THRESHOLD,
    OOD_WARN_MAHAL_THRESHOLD,
    OOD_WARN_RESIDUAL_THRESHOLD,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "saved_models" / "crop_disease_mobilenetv2.h5"
DEFAULT_CLASS_NAMES_PATH = PROJECT_ROOT / "saved_models" / "class_names.json"
DEFAULT_VAL_DIR = PROJECT_ROOT / "dataset" / "processed" / "val"
DEFAULT_TEST_DIR = PROJECT_ROOT / "dataset" / "processed" / "test"
DEFAULT_CALIBRATION_PATH = PROJECT_ROOT / "saved_models" / "ood_calibration.json"
DEFAULT_FEATURES_PATH = PROJECT_ROOT / "saved_models" / "ood_features.npz"


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Computes numerically stable Softmax(logits / temperature)."""
    scaled = logits / max(float(temperature), 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_nll_and_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Tuple[float, float]:
    """Computes Negative Log-Likelihood (NLL) and Expected Calibration Error (ECE)."""
    y_idx = np.asarray(y_true, dtype=int)
    p_correct = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_correct)))

    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_idx).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_idx), 1)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (conf >= lo) & (conf <= hi) if idx == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += float(np.abs(np.mean(acc[mask]) - np.mean(conf[mask])) * (np.sum(mask) / n))
    return nll, float(ece)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Finds scalar temperature T in [0.5, 4.0] minimizing validation NLL."""
    coarse_grid = np.linspace(0.5, 4.0, 351)
    best_t = float(min(coarse_grid, key=lambda t: compute_nll_and_ece(softmax_with_temperature(logits, float(t)), y_true)[0]))
    fine_grid = np.linspace(max(0.5, best_t - 0.05), min(4.0, best_t + 0.05), 101)
    best_t = float(min(fine_grid, key=lambda t: compute_nll_and_ece(softmax_with_temperature(logits, float(t)), y_true)[0]))
    return round(best_t, 4)


def extract_split_embeddings_and_logits(
    model: tf.keras.Model,
    split_dir: Path,
    class_names: List[str],
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Extracts 1280-D MobileNetV2 GAP vectors and reconstructed pre-Softmax logits cleanly."""
    pred_layer = model.get_layer("predictions")
    W, b = pred_layer.get_weights()
    feature_model = tf.keras.Model(
        inputs=model.input,
        outputs=[
            model.get_layer("global_avg_pool").output,
            model.get_layer("head_dense").output,
            model.output,
        ],
    )

    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(224, 224),
        batch_size=batch_size,
        shuffle=False,
    )

    gaps, logits_list, probs_list, ys = [], [], [], []
    for batch_x, batch_y in ds:
        x_pre = preprocess_input(tf.cast(batch_x, tf.float32))
        gap_b, dense_b, prob_b = feature_model.predict(x_pre, verbose=0)
        gaps.append(gap_b)
        logits_list.append(dense_b @ W + b)
        probs_list.append(prob_b)
        ys.append(batch_y.numpy())

    gaps_arr = np.concatenate(gaps, axis=0)
    logits_arr = np.concatenate(logits_list, axis=0)
    probs_arr = np.concatenate(probs_list, axis=0)
    y_arr = np.concatenate(ys, axis=0)

    recon_diff = float(np.max(np.abs(softmax_with_temperature(logits_arr, 1.0) - probs_arr)))
    return {
        "gap": gaps_arr,
        "logits": logits_arr,
        "probs": probs_arr,
        "y": y_arr,
        "logit_reconstruction_max_diff": recon_diff,
    }


def calibrate_and_save(
    model_path: Path = DEFAULT_MODEL_PATH,
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH,
    val_dir: Path = DEFAULT_VAL_DIR,
    output_path: Path = DEFAULT_CALIBRATION_PATH,
    features_path: Path = DEFAULT_FEATURES_PATH,
    verify_test_dir: Path | None = None,
) -> Dict[str, Any]:
    """Fits temperature scaling, centroids, Mahalanobis precision & PCA subspace strictly on validation data."""
    class_payload = json.loads(class_names_path.read_text(encoding="utf-8"))
    class_names: List[str] = list(class_payload.get("class_names", []))
    model = tf.keras.models.load_model(str(model_path), compile=False)

    print(f"Extracting validation embeddings & logits from {val_dir} ...")
    val_data = extract_split_embeddings_and_logits(model, val_dir, class_names)
    val_logits, val_y = val_data["logits"], val_data["y"]

    temperature = fit_temperature(val_logits, val_y)
    val_raw_probs = softmax_with_temperature(val_logits, 1.0)
    val_cal_probs = softmax_with_temperature(val_logits, temperature)
    val_nll_raw, val_ece_raw = compute_nll_and_ece(val_raw_probs, val_y)
    val_nll_cal, val_ece_cal = compute_nll_and_ece(val_cal_probs, val_y)

    val_gap_norm = l2_normalize(val_data["gap"])
    centroids = np.stack([
        l2_normalize(np.mean(val_gap_norm[val_y == idx], axis=0))
        for idx in range(len(class_names))
    ])

    cov = np.cov(val_gap_norm, rowvar=False) + np.eye(val_gap_norm.shape[1]) * 1e-3
    precision_matrix = np.linalg.inv(cov)

    global_mean = np.mean(val_gap_norm, axis=0)
    _, _, vt = np.linalg.svd(val_gap_norm - global_mean[None, :], full_matrices=False)
    pca_basis = vt[:64].T

    val_cos, val_mahal, val_res = score_ood_geometry(
        val_data["gap"], centroids, precision_matrix, global_mean, pca_basis
    )

    features_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        features_path,
        centroids=centroids.astype(np.float32),
        precision_matrix=precision_matrix.astype(np.float32),
        global_mean=global_mean.astype(np.float32),
        pca_basis=pca_basis.astype(np.float32),
    )

    payload: Dict[str, Any] = {
        "fitted_on": "dataset/processed/val",
        "val_samples": int(len(val_y)),
        "fitted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "features_npz": str(features_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "temperature": float(temperature),
        "ood_reject_cos_threshold": OOD_REJECT_COS_THRESHOLD,
        "ood_warn_cos_threshold": OOD_WARN_COS_THRESHOLD,
        "ood_reject_mahal_threshold": OOD_REJECT_MAHAL_THRESHOLD,
        "ood_warn_mahal_threshold": OOD_WARN_MAHAL_THRESHOLD,
        "ood_reject_residual_threshold": OOD_REJECT_RESIDUAL_THRESHOLD,
        "ood_warn_residual_threshold": OOD_WARN_RESIDUAL_THRESHOLD,
        "min_spatial_rgb_std": MIN_SPATIAL_RGB_STD,
        "min_foliage_pct": MIN_FOLIAGE_PCT,
        "min_center_foliage_pct": MIN_CENTER_FOLIAGE_PCT,
        "min_center_exg_p90": MIN_CENTER_EXG_P90,
        "logit_reconstruction_max_diff": round(val_data["logit_reconstruction_max_diff"], 8),
        "val_metrics": {
            "top1_accuracy_raw": round(float(np.mean(np.argmax(val_raw_probs, 1) == val_y)), 6),
            "top1_accuracy_calibrated": round(float(np.mean(np.argmax(val_cal_probs, 1) == val_y)), 6),
            "top1_predictions_identical": bool(np.all(np.argmax(val_raw_probs, 1) == np.argmax(val_cal_probs, 1))),
            "nll_raw": round(val_nll_raw, 6),
            "nll_calibrated": round(val_nll_cal, 6),
            "ece_raw": round(val_ece_raw, 6),
            "ece_calibrated": round(val_ece_cal, 6),
            "gap_cos_min": round(float(np.min(val_cos)), 6),
            "mahal_max": round(float(np.max(val_mahal)), 4),
            "pca_residual_max": round(float(np.max(val_res)), 6),
        },
        "class_names": class_names,
        "gap_feature_dim": int(centroids.shape[1]),
        "gap_centroids": [[round(float(v), 6) for v in row] for row in centroids],
    }

    if verify_test_dir is not None and verify_test_dir.is_dir():
        print(f"Verifying calibration & zero false rejections on {verify_test_dir} ...")
        test_data = extract_split_embeddings_and_logits(model, verify_test_dir, class_names)
        test_logits, test_y = test_data["logits"], test_data["y"]
        test_raw = softmax_with_temperature(test_logits, 1.0)
        test_cal = softmax_with_temperature(test_logits, temperature)
        t_nll_raw, t_ece_raw = compute_nll_and_ece(test_raw, test_y)
        t_nll_cal, t_ece_cal = compute_nll_and_ece(test_cal, test_y)
        test_cos, test_mahal, test_res = score_ood_geometry(
            test_data["gap"], centroids, precision_matrix, global_mean, pca_basis
        )
        rejected_geom = (
            (test_cos < OOD_REJECT_COS_THRESHOLD)
            | (test_mahal > OOD_REJECT_MAHAL_THRESHOLD)
            | (test_res > OOD_REJECT_RESIDUAL_THRESHOLD)
        )
        warned_geom = (~rejected_geom) & (
            (test_cos < OOD_WARN_COS_THRESHOLD)
            | (test_mahal > OOD_WARN_MAHAL_THRESHOLD)
            | (test_res > OOD_WARN_RESIDUAL_THRESHOLD)
        )
        payload["test_verification"] = {
            "test_samples": int(len(test_y)),
            "top1_accuracy": round(float(np.mean(np.argmax(test_cal, 1) == test_y)), 6),
            "top1_predictions_identical": bool(np.all(np.argmax(test_raw, 1) == np.argmax(test_cal, 1))),
            "nll_raw": round(t_nll_raw, 6),
            "nll_calibrated": round(t_nll_cal, 6),
            "ece_raw": round(t_ece_raw, 6),
            "ece_calibrated": round(t_ece_cal, 6),
            "gap_cos_min": round(float(np.min(test_cos)), 6),
            "mahal_max": round(float(np.max(test_mahal)), 4),
            "pca_residual_max": round(float(np.max(test_res)), 6),
            "false_rejections_below_threshold": int(np.sum(rejected_geom)),
            "borderline_warnings_in_zone": int(np.sum(warned_geom)),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit validation temperature scaling and multi-signal OOD stats.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--class-names", type=Path, default=DEFAULT_CLASS_NAMES_PATH)
    parser.add_argument("--val-dir", type=Path, default=DEFAULT_VAL_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--features-out", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--verify-test", action="store_true", help="Also compute read-only test ECE & false rejection stats.")
    args = parser.parse_args()

    res = calibrate_and_save(
        model_path=args.model,
        class_names_path=args.class_names,
        val_dir=args.val_dir,
        output_path=args.output,
        features_path=args.features_out,
        verify_test_dir=args.test_dir if args.verify_test else None,
    )
    print("=" * 72)
    print(f"Calibration JSON     : {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")
    print(f"OOD Features NPZ     : {args.features_out} ({args.features_out.stat().st_size / 1024**2:.2f} MB)")
    print(f"Temperature T        : {res['temperature']}")
    print(f"Validation Metrics   : {json.dumps(res['val_metrics'])}")
    if "test_verification" in res:
        print(f"Test Verification    : {json.dumps(res['test_verification'])}")
    print("=" * 72)


if __name__ == "__main__":
    main()
