"""
MobileNetV2 Transfer Learning Training & Evaluation Pipeline
AI-Enabled Crop Disease Detection and Advisory System

Beginner-Friendly Concepts Explained:
1. Hardware-Aware Batch Sizing:
   Detects available GPU and system RAM automatically so training never crashes with
   Out-Of-Memory (OOM) errors on laptops, while scaling up on Colab T4/V100 GPUs.

2. Categorical Crossentropy + One-Hot Labels:
   Each label is encoded as a 15-element vector (e.g., [0, 0, 1, 0, ...]).
   Categorical crossentropy measures how far MobileNetV2's 15 softmax probabilities are
   from the true 1-hot class, penalizing confident wrong predictions strongly.

3. Two-Phase Transfer Learning & Conditional Fine-Tuning:
   - Phase 1 (Frozen Base): Only the custom head learns while ImageNet filters stay frozen.
   - Phase 2 (Fine-Tuning): Only runs if Phase 1 learned cleanly and still has room to improve.
     Unfreezes top convolutional blocks with a tiny learning rate (5e-5) and frozen BatchNorm.

4. Anti-Overfitting Protections:
   - Training-only image augmentation (flips, brightness, contrast)
   - Dropout (0.3 and 0.2) + GlobalAveragePooling2D + BatchNormalization
   - Balanced class weights computed strictly from train/
   - EarlyStopping + ReduceLROnPlateau + ModelCheckpoint on validation metrics

Usage:
    python model/train.py            # Full real training + evaluation + artifact export
    python model/train.py --dry-run  # Verify hardware, datasets, model & callbacks (no writes)
"""

from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import callbacks
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.model import (
    DEFAULT_CONFIG_PATH,
    build_mobilenetv2_model,
    compile_classifier,
    load_class_mapping,
    load_model_config,
    unfreeze_for_fine_tuning,
)


def set_reproducibility_seed(seed: int) -> None:
    """Fixes Python, NumPy, and TensorFlow random seeds for repeatable training."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ---------------------------------------------------------------------------
# Block 1: Hardware Inspection & RAM/GPU-Aware Batch Size Selection
# ---------------------------------------------------------------------------
def inspect_hardware_resources() -> Dict[str, Any]:
    """Detects CPU core count, total/available system RAM (GB), and TensorFlow GPUs."""
    total_gb = None
    avail_gb = None

    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total_gb = round(stat.ullTotalPhys / (1024**3), 2)
            avail_gb = round(stat.ullAvailPhys / (1024**3), 2)
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            vals = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    vals[parts[0].rstrip(":")] = int(parts[1])
            if "MemTotal" in vals:
                total_gb = round(vals["MemTotal"] / (1024**2), 2)
            if "MemAvailable" in vals:
                avail_gb = round(vals["MemAvailable"] / (1024**2), 2)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    return {
        "cpu_cores": os.cpu_count() or 1,
        "total_ram_gb": total_gb,
        "available_ram_gb": avail_gb,
        "gpu_count": len(gpus),
        "gpus": [getattr(g, "name", str(g)) for g in gpus],
    }


def select_batch_size(
    config: Dict[str, Any],
    hardware: Dict[str, Any],
    override: Optional[int] = None,
) -> Tuple[int, str]:
    """
    Chooses an appropriate batch size based on available GPU and free RAM:
    - GPU present & >= 4 GB available RAM -> 64 (fast GPU parallelism)
    - GPU present & < 4 GB available RAM  -> 32
    - CPU-only & < 2.5 GB available RAM   -> 16 (prevents Windows OOM paging)
    - CPU-only & >= 2.5 GB available RAM  -> 32
    """
    if override is not None:
        return int(override), "explicit CLI --batch-size override"

    cfg_bs = config["dataset"].get("batch_size", "auto")
    if isinstance(cfg_bs, int) and cfg_bs > 0:
        return int(cfg_bs), "configured fixed integer in model_config.json"

    avail = hardware.get("available_ram_gb")
    has_gpu = hardware.get("gpu_count", 0) > 0

    if has_gpu:
        if avail is None or avail >= 4.0:
            return 64, f"GPU detected ({hardware['gpu_count']}) with sufficient RAM ({avail} GB free)"
        return 32, f"GPU detected ({hardware['gpu_count']}) with constrained RAM ({avail} GB free)"

    if avail is not None and avail < 2.5:
        return 16, f"CPU-only with tight free RAM ({avail} GB free of {hardware.get('total_ram_gb')} GB) -> memory-safe batch_size=16"
    return 32, f"CPU-only with {avail} GB free RAM -> balanced batch_size=32"


# ---------------------------------------------------------------------------
# Block 2: Disk-Streaming tf.data Datasets (Real Data + Categorical Labels)
# ---------------------------------------------------------------------------
def build_datasets(
    config: Dict[str, Any],
    class_names: List[str],
    batch_size: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, int]]:
    """
    Loads train, val, and test images from dataset/processed/ using label_mode='categorical'
    (one-hot 15-class vectors for categorical_crossentropy) and MobileNetV2 [-1, 1] scaling.
    Data augmentation is applied strictly to train_ds only.
    """
    ds_cfg = config["dataset"]
    img_size = tuple(config["input_shape"][:2])
    seed = int(ds_cfg["seed"])
    label_mode = str(ds_cfg.get("label_mode", "categorical"))

    train_dir = PROJECT_ROOT / ds_cfg["train_dir"]
    val_dir = PROJECT_ROOT / ds_cfg["val_dir"]
    test_dir = PROJECT_ROOT / ds_cfg["test_dir"]

    for d in (train_dir, val_dir, test_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Expected split directory not found: {d}")

    train_counts = {
        cname: sum(1 for f in (train_dir / cname).iterdir() if f.is_file())
        for cname in class_names
    }

    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        class_names=class_names,
        image_size=img_size,
        batch_size=batch_size,
        label_mode=label_mode,
        shuffle=True,
        seed=seed,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        class_names=class_names,
        image_size=img_size,
        batch_size=batch_size,
        label_mode=label_mode,
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        class_names=class_names,
        image_size=img_size,
        batch_size=batch_size,
        label_mode=label_mode,
        shuffle=False,
    )

    def augment_and_preprocess(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        images = tf.image.random_flip_left_right(images, seed=seed)
        images = tf.image.random_flip_up_down(images, seed=seed)
        images = tf.image.random_brightness(images, max_delta=15.0, seed=seed)
        images = tf.image.random_contrast(images, lower=0.9, upper=1.1, seed=seed)
        images = tf.clip_by_value(images, 0.0, 255.0)
        return preprocess_input(images), labels

    def eval_preprocess(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        return preprocess_input(images), labels

    train_ds = train_raw.map(augment_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds = val_raw.map(eval_preprocess, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    test_ds = test_raw.map(eval_preprocess, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds, train_counts


def compute_balanced_class_weights(
    train_counts: Dict[str, int],
    class_names: List[str],
) -> Dict[int, float]:
    """Computes inverse-frequency class weights strictly from the training split."""
    y_train = np.concatenate(
        [np.full(train_counts[cname], idx, dtype=np.int32) for idx, cname in enumerate(class_names)]
    )
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=y_train,
    )
    return {idx: float(w) for idx, w in enumerate(weights)}


# ---------------------------------------------------------------------------
# Block 3: Callbacks & Conditional Fine-Tuning Decision
# ---------------------------------------------------------------------------
def build_training_callbacks(
    checkpoint_path: Path,
    cb_cfg: Dict[str, Any],
    min_lr: float,
) -> List[callbacks.Callback]:
    """Creates ModelCheckpoint, EarlyStopping, and ReduceLROnPlateau callbacks."""
    ckpt_cfg = cb_cfg["model_checkpoint"]
    es_cfg = cb_cfg["early_stopping"]
    rlr_cfg = cb_cfg["reduce_lr_on_plateau"]

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=str(ckpt_cfg.get("monitor", "val_accuracy")),
            mode=str(ckpt_cfg.get("mode", "max")),
            save_best_only=bool(ckpt_cfg.get("save_best_only", True)),
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor=str(es_cfg.get("monitor", "val_loss")),
            mode=str(es_cfg.get("mode", "min")),
            patience=int(es_cfg.get("patience", 2)),
            restore_best_weights=bool(es_cfg.get("restore_best_weights", True)),
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor=str(rlr_cfg.get("monitor", "val_loss")),
            mode=str(rlr_cfg.get("mode", "min")),
            factor=float(rlr_cfg.get("factor", 0.5)),
            patience=int(rlr_cfg.get("patience", 1)),
            min_lr=float(min_lr),
            verbose=1,
        ),
    ]


def should_run_fine_tuning(
    p2_cfg: Dict[str, Any],
    h1_history: Dict[str, List[float]],
    skip_phase2: bool,
) -> Tuple[bool, str]:
    """
    Decides whether Phase 2 fine-tuning is appropriate based on Phase 1 convergence:
    - Skips if disabled or Phase 1 validation accuracy already exceeds saturation threshold (99.5%)
    - Skips if Phase 1 failed to learn above 70% (head not yet stable)
    - Runs fine-tuning when Phase 1 converged cleanly and still has meaningful headroom.
    """
    if skip_phase2 or not p2_cfg.get("enabled", True):
        return False, "Phase 2 disabled via config or --skip-phase2 flag."

    best_val_acc = max(h1_history["val_accuracy"])
    if not p2_cfg.get("conditional", True):
        return True, f"Unconditional fine-tuning enabled (Phase 1 best val_accuracy={best_val_acc:.4f})."

    min_acc = float(p2_cfg.get("min_phase1_val_acc_to_finetune", 0.70))
    max_acc = float(p2_cfg.get("max_phase1_val_acc_saturated", 0.995))

    if best_val_acc < min_acc:
        return False, f"Skipping fine-tuning: Phase 1 val_accuracy ({best_val_acc:.4f}) below stability threshold ({min_acc:.2f})."
    if best_val_acc >= max_acc:
        return False, f"Skipping fine-tuning: Phase 1 val_accuracy ({best_val_acc:.4f}) already saturated (>= {max_acc:.3f})."

    return True, f"Appropriate to fine-tune: Phase 1 val_accuracy ({best_val_acc:.4f}) converged cleanly with headroom below {max_acc:.3f}."


# ---------------------------------------------------------------------------
# Block 4: Held-Out Evaluation, Epoch CSV, Graphs & Artifact Export
# ---------------------------------------------------------------------------
def build_epoch_records(
    h1: Dict[str, List[float]],
    h2: Optional[Dict[str, List[float]]],
) -> List[Dict[str, Any]]:
    """Collects per-epoch accuracy, val_accuracy, loss, val_loss, and learning rate."""
    records: List[Dict[str, Any]] = []
    epoch_num = 0

    def append_phase(phase_label: str, hist: Dict[str, List[float]]) -> None:
        nonlocal epoch_num
        n_ep = len(hist["loss"])
        lrs = hist.get("learning_rate", hist.get("lr", [None] * n_ep))
        for i in range(n_ep):
            epoch_num += 1
            records.append({
                "epoch": epoch_num,
                "phase": phase_label,
                "accuracy": round(float(hist["accuracy"][i]), 6),
                "val_accuracy": round(float(hist["val_accuracy"][i]), 6),
                "loss": round(float(hist["loss"][i]), 6),
                "val_loss": round(float(hist["val_loss"][i]), 6),
                "learning_rate": float(lrs[i]) if i < len(lrs) and lrs[i] is not None else None,
            })

    append_phase("Phase 1 (Frozen Base)", h1)
    if h2 is not None:
        append_phase("Phase 2 (Fine-Tuned)", h2)
    return records


def save_training_history_csv(records: List[Dict[str, Any]], csv_path: Path) -> None:
    """Writes exact per-epoch metrics to saved_models/training_history.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "phase", "accuracy", "val_accuracy", "loss", "val_loss", "learning_rate"],
        )
        writer.writeheader()
        writer.writerows(records)


def evaluate_on_test_split(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: List[str],
    history_dict: Dict[str, Any],
    selected_phase: str,
    batch_size: int,
    hardware: Dict[str, Any],
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Evaluates the best selected model once on the unseen test split and builds metrics."""
    y_true_batches = []
    y_prob_batches = []
    for batch_x, batch_y in test_ds:
        probs = model.predict(batch_x, verbose=0)
        y_prob_batches.append(probs)
        y_true_batches.append(np.argmax(batch_y.numpy(), axis=1))

    y_true = np.concatenate(y_true_batches, axis=0)
    y_probs = np.concatenate(y_prob_batches, axis=0)
    y_pred = np.argmax(y_probs, axis=1)

    test_acc = float(accuracy_score(y_true, y_pred))
    top3_hits = sum(int(y_true[i] in np.argsort(y_probs[i])[-3:]) for i in range(len(y_true)))
    top3_acc = float(top3_hits / len(y_true))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    metrics_payload = {
        "model_architecture": "MobileNetV2",
        "selected_phase": selected_phase,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_shape": [224, 224, 3],
        "preprocessing": "tf.keras.applications.mobilenet_v2.preprocess_input",
        "loss": "categorical_crossentropy",
        "batch_size": batch_size,
        "hardware": hardware,
        "num_classes": len(class_names),
        "test_samples": int(len(y_true)),
        "test_accuracy": round(test_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "history": history_dict,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }
    return metrics_payload, cm


def save_training_plots(
    history_dict: Dict[str, Any],
    cm: np.ndarray,
    class_names: List[str],
    test_accuracy: float,
    history_plot_path: Path,
    accuracy_plot_path: Path,
    loss_plot_path: Path,
    cm_plot_path: Path,
) -> None:
    """Saves combined and individual accuracy/loss graphs plus confusion matrix heatmap."""
    acc = history_dict["accuracy"]
    val_acc = history_dict["val_accuracy"]
    loss = history_dict["loss"]
    val_loss = history_dict["val_loss"]
    p1_epochs = history_dict["phase1_epochs"]
    has_p2 = history_dict.get("phase2_epochs", 0) > 0
    epochs_range = list(range(1, len(acc) + 1))

    # 1. Combined side-by-side training_history.png (for UI/docs)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs_range, [a * 100 for a in acc], "o-", color="#10B981", label="Train Accuracy")
    axes[0].plot(epochs_range, [a * 100 for a in val_acc], "s--", color="#3B82F6", label="Val Accuracy")
    if has_p2:
        axes[0].axvline(x=p1_epochs + 0.5, color="#6B7280", linestyle=":", label="Fine-Tuning Start")
    axes[0].set_title("MobileNetV2 Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(epochs_range, loss, "o-", color="#EF4444", label="Train Loss")
    axes[1].plot(epochs_range, val_loss, "s--", color="#F59E0B", label="Val Loss")
    if has_p2:
        axes[1].axvline(x=p1_epochs + 0.5, color="#6B7280", linestyle=":", label="Fine-Tuning Start")
    axes[1].set_title("Categorical Crossentropy Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(history_plot_path, dpi=150)
    plt.close(fig)

    # 2. Individual training_accuracy.png
    fig_acc, ax_acc = plt.subplots(figsize=(8, 5))
    ax_acc.plot(epochs_range, [a * 100 for a in acc], "o-", color="#10B981", label="Train Accuracy")
    ax_acc.plot(epochs_range, [a * 100 for a in val_acc], "s--", color="#3B82F6", label="Validation Accuracy")
    if has_p2:
        ax_acc.axvline(x=p1_epochs + 0.5, color="#6B7280", linestyle=":", label="Fine-Tuning Start")
    ax_acc.set_title("MobileNetV2 Training vs Validation Accuracy", fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, alpha=0.35)
    ax_acc.legend()
    plt.tight_layout()
    fig_acc.savefig(accuracy_plot_path, dpi=150)
    plt.close(fig_acc)

    # 3. Individual training_loss.png
    fig_loss, ax_loss = plt.subplots(figsize=(8, 5))
    ax_loss.plot(epochs_range, loss, "o-", color="#EF4444", label="Train Loss")
    ax_loss.plot(epochs_range, val_loss, "s--", color="#F59E0B", label="Validation Loss")
    if has_p2:
        ax_loss.axvline(x=p1_epochs + 0.5, color="#6B7280", linestyle=":", label="Fine-Tuning Start")
    ax_loss.set_title("MobileNetV2 Training vs Validation Loss", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Categorical Crossentropy")
    ax_loss.grid(True, alpha=0.35)
    ax_loss.legend()
    plt.tight_layout()
    fig_loss.savefig(loss_plot_path, dpi=150)
    plt.close(fig_loss)

    # 4. Confusion matrix heatmap
    fig_cm, ax_cm = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.4,
        ax=ax_cm,
    )
    ax_cm.set_title(
        f"MobileNetV2 Confusion Matrix — Held-Out Test Set (Accuracy: {test_accuracy * 100:.2f}%)",
        fontsize=14,
        fontweight="bold",
    )
    ax_cm.set_xlabel("Predicted Class", fontsize=12, fontweight="bold")
    ax_cm.set_ylabel("Actual True Class", fontsize=12, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    cm_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig_cm.savefig(cm_plot_path, dpi=150)
    plt.close(fig_cm)


def verify_reload_parity(
    original_model: tf.keras.Model,
    saved_model_path: Path,
    test_ds: tf.data.Dataset,
) -> None:
    """Reloads exported .h5 model from disk and checks predictions match identically."""
    reloaded = tf.keras.models.load_model(str(saved_model_path), compile=False)
    sample_x, _ = next(iter(test_ds))
    preds_before = original_model.predict(sample_x, verbose=0)
    preds_after = reloaded.predict(sample_x, verbose=0)
    max_diff = float(np.max(np.abs(preds_before - preds_after)))
    parity_ok = bool(np.allclose(preds_before, preds_after, atol=1e-6))
    top1_ok = bool(np.array_equal(np.argmax(preds_before, axis=1), np.argmax(preds_after, axis=1)))
    print(f"Reload parity check: max_abs_diff={max_diff:.2e} | allclose={parity_ok} | top1_match={top1_ok}")
    if not (parity_ok and top1_ok):
        raise RuntimeError("Reloaded .h5 model predictions failed parity check!")


# ---------------------------------------------------------------------------
# Block 5: Main Training Orchestrator
# ---------------------------------------------------------------------------
def train_model(
    config_path: Path = DEFAULT_CONFIG_PATH,
    batch_size_override: Optional[int] = None,
    epochs_phase1_override: Optional[int] = None,
    epochs_phase2_override: Optional[int] = None,
    skip_phase2: bool = False,
    dry_run: bool = False,
) -> Optional[Dict[str, Any]]:
    """Executes real two-phase MobileNetV2 training, evaluation, and artifact export."""
    cfg = load_model_config(config_path)
    set_reproducibility_seed(int(cfg["dataset"]["seed"]))

    hardware = inspect_hardware_resources()
    batch_size, bs_reason = select_batch_size(cfg, hardware, override=batch_size_override)

    class_names_path = PROJECT_ROOT / cfg["dataset"]["class_names_path"]
    train_dir = PROJECT_ROOT / cfg["dataset"]["train_dir"]
    class_names, _ = load_class_mapping(class_names_path, train_dir=train_dir)

    print("=" * 72)
    print(f"Hardware Detected   : {hardware}")
    print(f"Selected Batch Size : {batch_size} ({bs_reason})")
    print(f"Loading splits from : {PROJECT_ROOT / 'dataset' / 'processed'}")

    train_ds, val_ds, test_ds, train_counts = build_datasets(cfg, class_names, batch_size=batch_size)
    class_weight = (
        compute_balanced_class_weights(train_counts, class_names)
        if cfg["dataset"].get("use_class_weights", True)
        else None
    )

    sample_x, sample_y = next(iter(train_ds))
    print(f"Sample train batch  : X={sample_x.shape}, Y={sample_y.shape}, range=[{float(tf.reduce_min(sample_x)):.3f}, {float(tf.reduce_max(sample_x)):.3f}]")

    model, _ = build_mobilenetv2_model(cfg, num_classes=len(class_names))
    train_cfg = cfg["training"]
    p1_cfg = train_cfg["phase1_feature_extraction"]
    p2_cfg = train_cfg["phase2_fine_tuning"]
    cb_cfg = cfg["callbacks"]

    loss_name = str(train_cfg.get("loss", "categorical_crossentropy"))
    metrics = list(train_cfg.get("metrics", ["accuracy"]))
    compile_classifier(model, learning_rate=float(p1_cfg["learning_rate"]), loss=loss_name, metrics=metrics)

    out_cfg = cfg["outputs"]
    saved_dir = PROJECT_ROOT / out_cfg["saved_models_dir"]
    p1_ckpt = saved_dir / out_cfg["phase1_checkpoint_filename"]
    p2_ckpt = saved_dir / out_cfg["phase2_checkpoint_filename"]
    final_model_path = saved_dir / out_cfg["best_model_filename"]

    if dry_run:
        cb1 = build_training_callbacks(p1_ckpt, cb_cfg, float(cb_cfg["reduce_lr_on_plateau"]["min_lr_phase1"]))
        out_probs = model.predict(sample_x[:4], verbose=0)
        print(f"Dry-run forward pass OK: output shape={out_probs.shape}, row sum={float(np.sum(out_probs[0])):.6f}")
        print(f"Dry-run callbacks OK: {[type(c).__name__ for c in cb1]}")
        print(f"Dry-run complete. No files overwritten in {saved_dir}.")
        return None

    saved_dir.mkdir(parents=True, exist_ok=True)
    p1_epochs = int(epochs_phase1_override if epochs_phase1_override is not None else p1_cfg["epochs"])
    print(f"\n[Phase 1] Training classification head (MobileNetV2 frozen) for up to {p1_epochs} epochs...")
    p1_callbacks = build_training_callbacks(
        p1_ckpt, cb_cfg, min_lr=float(cb_cfg["reduce_lr_on_plateau"]["min_lr_phase1"])
    )
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=p1_epochs,
        class_weight=class_weight,
        callbacks=p1_callbacks,
        verbose=1,
    )

    acc = list(h1.history["accuracy"])
    val_acc = list(h1.history["val_accuracy"])
    loss = list(h1.history["loss"])
    val_loss = list(h1.history["val_loss"])
    p1_ran = len(h1.history["loss"])
    p2_ran = 0
    h2_hist = None

    best_p1_val = max(h1.history["val_accuracy"])
    selected_ckpt = p1_ckpt
    selected_phase = "Phase 1 (Frozen Base)"

    run_p2, p2_reason = should_run_fine_tuning(p2_cfg, h1.history, skip_phase2=skip_phase2)
    print(f"\n[Fine-Tuning Check] {p2_reason}")

    if run_p2:
        p2_epochs = int(epochs_phase2_override if epochs_phase2_override is not None else p2_cfg["epochs"])
        print(f"[Phase 2] Loading best Phase 1 weights & fine-tuning top layers for up to {p2_epochs} epochs...")
        model = tf.keras.models.load_model(str(p1_ckpt))
        unfrozen = unfreeze_for_fine_tuning(
            model,
            fine_tune_at=int(p2_cfg.get("fine_tune_at_layer", 100)),
            freeze_batch_norm=bool(p2_cfg.get("freeze_batch_norm", True)),
        )
        print(f"Unfrozen MobileNetV2 layers (excluding BatchNorm): {unfrozen}")
        compile_classifier(model, learning_rate=float(p2_cfg["learning_rate"]), loss=loss_name, metrics=metrics)

        p2_callbacks = build_training_callbacks(
            p2_ckpt, cb_cfg, min_lr=float(cb_cfg["reduce_lr_on_plateau"]["min_lr_phase2"])
        )
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=p1_ran,
            epochs=p1_ran + p2_epochs,
            class_weight=class_weight,
            callbacks=p2_callbacks,
            verbose=1,
        )
        h2_hist = h2.history
        acc.extend(h2.history["accuracy"])
        val_acc.extend(h2.history["val_accuracy"])
        loss.extend(h2.history["loss"])
        val_loss.extend(h2.history["val_loss"])
        p2_ran = len(h2.history["loss"])

        best_p2_val = max(h2.history["val_accuracy"])
        if p2_ckpt.exists() and best_p2_val >= best_p1_val:
            selected_ckpt = p2_ckpt
            selected_phase = "Phase 2 (Fine-Tuned)"

    print(f"\nSelected winning checkpoint: {selected_ckpt.name} ({selected_phase})")
    best_model = tf.keras.models.load_model(str(selected_ckpt))

    epoch_records = build_epoch_records(h1.history, h2_hist)
    save_training_history_csv(epoch_records, saved_dir / out_cfg["training_history_csv"])

    history_dict = {
        "phase1_epochs": p1_ran,
        "phase2_epochs": p2_ran,
        "accuracy": [float(v) for v in acc],
        "val_accuracy": [float(v) for v in val_acc],
        "loss": [float(v) for v in loss],
        "val_loss": [float(v) for v in val_loss],
        "epochs_table": epoch_records,
    }

    print("Evaluating winning model on held-out test set...")
    metrics_payload, cm = evaluate_on_test_split(
        best_model, test_ds, class_names, history_dict, selected_phase, batch_size, hardware
    )
    metrics_payload["fine_tuning_decision"] = p2_reason

    best_model.save(str(final_model_path))
    print(f"Saved best model to: {final_model_path} ({final_model_path.stat().st_size / (1024**2):.2f} MB)")
    verify_reload_parity(best_model, final_model_path, test_ds)

    # Save resolved model configuration alongside saved weights (Requirement 12)
    resolved_cfg = copy.deepcopy(cfg)
    resolved_cfg["resolved_runtime"] = {
        "batch_size_used": batch_size,
        "batch_size_reason": bs_reason,
        "hardware": hardware,
        "fine_tuning_decision": p2_reason,
        "selected_phase": selected_phase,
        "trained_at": metrics_payload["trained_at"],
    }
    (saved_dir / out_cfg["saved_config_filename"]).write_text(json.dumps(resolved_cfg, indent=2), encoding="utf-8")

    # Save standalone evaluation_metrics.json and update class_names.json['evaluation']
    (saved_dir / out_cfg["evaluation_metrics_filename"]).write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    existing_cls_payload = json.loads(class_names_path.read_text(encoding="utf-8"))
    existing_cls_payload["evaluation"] = metrics_payload
    class_names_path.write_text(json.dumps(existing_cls_payload, indent=2), encoding="utf-8")

    save_training_plots(
        history_dict,
        cm,
        class_names,
        metrics_payload["test_accuracy"],
        saved_dir / out_cfg["training_history_plot"],
        saved_dir / out_cfg["accuracy_plot"],
        saved_dir / out_cfg["loss_plot"],
        saved_dir / out_cfg["confusion_matrix_plot"],
    )

    for tmp_ckpt in (p1_ckpt, p2_ckpt):
        if tmp_ckpt.exists():
            tmp_ckpt.unlink()

    print("=" * 72)
    print(f"Test Top-1 Accuracy : {metrics_payload['test_accuracy'] * 100:.2f}%")
    print(f"Test Top-3 Accuracy : {metrics_payload['top3_accuracy'] * 100:.2f}%")
    print(f"Macro F1-Score      : {metrics_payload['macro_f1']:.4f}")
    print("=" * 72)
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 Crop Disease Classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs-phase1", type=int, default=None)
    parser.add_argument("--epochs-phase2", type=int, default=None)
    parser.add_argument("--skip-phase2", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Verify hardware, datasets, model & callbacks without training.")
    args = parser.parse_args()

    train_model(
        config_path=args.config,
        batch_size_override=args.batch_size,
        epochs_phase1_override=args.epochs_phase1,
        epochs_phase2_override=args.epochs_phase2,
        skip_phase2=args.skip_phase2,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
