"""
MobileNetV2 Transfer Learning Architecture Builder
AI-Enabled Crop Disease Detection and Advisory System

Beginner-Friendly Concepts Explained:
1. What is a CNN (Convolutional Neural Network)?
   A CNN scans an image with small sliding filters (kernels). Early layers detect simple edges
   and colors; deeper layers recognize leaf textures, necrotic spots, mold, and mosaic patterns.

2. What is Transfer Learning?
   Instead of training a deep CNN from zero (which needs millions of images and days of GPU time),
   Transfer Learning reuses a model already trained on 1.4 million ImageNet photos. Its general
   visual filters (edges, curves, textures) transfer directly to crop leaf disease detection.

3. Why MobileNetV2?
   - Uses Depthwise Separable Convolutions (splits filtering into spatial + 1x1 steps) and
     Inverted Residual Linear Bottlenecks to shrink size (~2.6M parameters / ~10 MB) and speed up
     inference compared to heavy models like VGG16 (~138M params) or ResNet50 (~25M params).
   - Ideal for fast web API serving (FastAPI) and mobile/field agricultural advisory tools.

4. Layer-by-Layer Head Design:
   - include_top=False       : Removes ImageNet's 1,000-class head so we can add our 15 crop classes.
   - base_model.trainable=False : Freezes pretrained weights initially so random updates from the new
                                  head do not destroy ImageNet knowledge in early training epochs.
   - GlobalAveragePooling2D  : Averages each 7x7 spatial feature map into 1 number (1,280 values total),
                               preventing overfitting and avoiding huge dense layers.
   - Dropout                 : Randomly turns off a fraction of neurons during training so the network
                               learns robust symptoms instead of memorizing background noise.
   - Dense(15, softmax)      : Outputs 15 probability scores (one per crop-disease class) summing to 1.0.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "model_config.json"


# ---------------------------------------------------------------------------
# Block 1: Load Model Configuration & Existing 15-Class Mapping
# ---------------------------------------------------------------------------
def load_model_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Loads hyperparameters, architecture settings, and paths from model_config.json."""
    if not config_path.exists():
        raise FileNotFoundError(f"Model configuration file not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_class_mapping(
    class_names_path: Path,
    train_dir: Optional[Path] = None,
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """
    Loads the canonical 15-class ordering and metadata from saved_models/class_names.json.
    If train_dir is provided, verifies that its class folders match the mapping 1-to-1.
    """
    if not class_names_path.exists():
        raise FileNotFoundError(f"Class mapping file not found: {class_names_path}")

    payload = json.loads(class_names_path.read_text(encoding="utf-8"))
    class_names: List[str] = list(payload.get("class_names", []))
    classes_meta: Dict[str, Dict[str, Any]] = dict(payload.get("classes", {}))

    if len(class_names) != 15:
        raise ValueError(f"Expected 15 classes in {class_names_path}, found {len(class_names)}.")

    if train_dir is not None:
        if not train_dir.is_dir():
            raise FileNotFoundError(f"Training directory not found: {train_dir}")
        disk_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
        if disk_classes != class_names:
            raise ValueError(
                "Mismatch between dataset/processed/train folders and saved_models/class_names.json!"
            )

    return class_names, classes_meta


def resolve_weights_source(config: Dict[str, Any]) -> str:
    """
    Resolves pretrained MobileNetV2 ImageNet weights.
    Uses MOBILENET_WEIGHTS_PATH or local cached .h5 if present; otherwise uses Keras 'imagenet'.
    """
    env_weights = os.environ.get("MOBILENET_WEIGHTS_PATH", "").strip()
    if env_weights and Path(env_weights).is_file():
        return env_weights

    local_rel = config.get("local_weights_path")
    if local_rel:
        local_path = PROJECT_ROOT / local_rel
        if local_path.is_file():
            return str(local_path)

    return str(config.get("weights", "imagenet"))


# ---------------------------------------------------------------------------
# Block 2: Build MobileNetV2 Transfer Learning Classifier
# ---------------------------------------------------------------------------
def build_mobilenetv2_model(
    config: Dict[str, Any],
    num_classes: Optional[int] = None,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Constructs the MobileNetV2 transfer learning model:
      Input(224,224,3) -> Frozen MobileNetV2(include_top=False, ImageNet)
      -> GlobalAveragePooling2D -> BatchNormalization -> Dropout
      -> Dense(256, relu) -> Dropout -> Dense(15, softmax)
    """
    input_shape = tuple(config.get("input_shape", [224, 224, 3]))
    include_top = bool(config.get("include_top", False))
    n_classes = int(num_classes or config.get("num_classes", 15))
    head_cfg = config.get("head", {})

    weights_source = resolve_weights_source(config)

    # Load pretrained CNN feature extractor without its original 1,000-class ImageNet head
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=include_top,
        weights=weights_source,
    )

    # Initially freeze the pretrained base model so Phase 1 only trains our new head layers
    base_trainable = bool(
        config.get("training", {})
        .get("phase1_feature_extraction", {})
        .get("base_trainable", False)
    )
    base_model.trainable = base_trainable

    # Build functional classification graph on top of MobileNetV2 features
    inputs = layers.Input(shape=input_shape, name="image_input")

    # Keep BatchNormalization running statistics in inference mode while extracting features
    x = base_model(inputs, training=False)

    # GlobalAveragePooling2D compresses each 7x7 feature map into 1 value (1,280 features total)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    if head_cfg.get("use_batch_norm", True):
        x = layers.BatchNormalization(name="head_batch_norm")(x)

    # Dropout randomly zeros neuron outputs during training to reduce overfitting
    dropout_1 = float(head_cfg.get("dropout_1", 0.3))
    x = layers.Dropout(dropout_1, name="head_dropout_1")(x)

    dense_units = int(head_cfg.get("dense_units", 256))
    dense_act = str(head_cfg.get("dense_activation", "relu"))
    x = layers.Dense(dense_units, activation=dense_act, name="head_dense")(x)

    dropout_2 = float(head_cfg.get("dropout_2", 0.2))
    x = layers.Dropout(dropout_2, name="head_dropout_2")(x)

    # Softmax turns raw logits into calibrated probabilities across all 15 crop disease classes
    out_act = str(head_cfg.get("output_activation", "softmax"))
    outputs = layers.Dense(n_classes, activation=out_act, name="predictions")(x)

    model_name = str(config.get("model_name", "CropDisease_MobileNetV2"))
    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
    return model, base_model


# ---------------------------------------------------------------------------
# Block 3: Compile & Fine-Tuning Layer Control
# ---------------------------------------------------------------------------
def compile_classifier(
    model: tf.keras.Model,
    learning_rate: float,
    loss: str = "categorical_crossentropy",
    metrics: Optional[List[str]] = None,
) -> tf.keras.Model:
    """
    Compiles the Keras model with Adam optimizer, categorical_crossentropy loss,
    and accuracy metric for multi-class one-hot classification.
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics or ["accuracy"],
    )
    return model


def unfreeze_for_fine_tuning(
    model: tf.keras.Model,
    base_model: Optional[tf.keras.Model] = None,
    fine_tune_at: int = 100,
    freeze_batch_norm: bool = True,
) -> int:
    """
    Unfreezes top MobileNetV2 convolutional layers (from fine_tune_at upwards) for Phase 2
    fine-tuning while keeping BatchNormalization layers frozen for training stability.
    Returns count of trainable layers inside the MobileNetV2 backbone.
    """
    if base_model is None:
        base_model = next(layer for layer in model.layers if "mobilenetv2" in layer.name.lower())

    base_model.trainable = True
    for idx, layer in enumerate(base_model.layers):
        if idx < fine_tune_at or (freeze_batch_norm and isinstance(layer, layers.BatchNormalization)):
            layer.trainable = False
        else:
            layer.trainable = True

    return sum(1 for layer in base_model.layers if layer.trainable)


def main() -> None:
    """Inspects model configuration, verifies 15 classes, builds model, and prints summary."""
    cfg = load_model_config()
    class_names_path = PROJECT_ROOT / cfg["dataset"]["class_names_path"]
    train_dir = PROJECT_ROOT / cfg["dataset"]["train_dir"]
    class_names, _ = load_class_mapping(class_names_path, train_dir=train_dir)

    model, base_model = build_mobilenetv2_model(cfg, num_classes=len(class_names))
    train_cfg = cfg["training"]
    compile_classifier(
        model,
        learning_rate=float(train_cfg["phase1_feature_extraction"]["learning_rate"]),
        loss=str(train_cfg.get("loss", "categorical_crossentropy")),
        metrics=list(train_cfg.get("metrics", ["accuracy"])),
    )

    print(f"Verified Classes ({len(class_names)}): {class_names}")
    print(f"Base Model Frozen?  : {not base_model.trainable} (sublayers={len(base_model.layers)})")
    print(f"Loss / Optimizer    : {model.loss} / {type(model.optimizer).__name__}")
    model.summary()


if __name__ == "__main__":
    main()
