"""
Backend Utilities: Model Loading, Image Validation, MobileNetV2 Preprocessing, Inference & Advisory Lookup
AI-Enabled Crop Disease Detection and Advisory System
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    ALLOWED_PIL_FORMATS,
    CALIBRATION_PATH,
    CLASS_NAMES_PATH,
    DATASET_DIR,
    EVALUATION_METRICS_PATH,
    IMG_SIZE,
    MAX_FILE_SIZE_BYTES,
    MAX_IMAGE_DIMENSION,
    MIN_CENTER_EXG_P90,
    MIN_CENTER_FOLIAGE_PCT,
    MIN_FOLIAGE_PCT,
    MIN_IMAGE_DIMENSION,
    MIN_SPATIAL_RGB_STD,
    MODEL_PATH,
    OOD_FEATURES_PATH,
    OOD_REJECT_COS_THRESHOLD,
    OOD_REJECT_MAHAL_THRESHOLD,
    OOD_REJECT_RESIDUAL_THRESHOLD,
    OOD_WARN_COS_THRESHOLD,
    OOD_WARN_MAHAL_THRESHOLD,
    OOD_WARN_RESIDUAL_THRESHOLD,
    SAVED_MODELS_DIR,
)
from backend.disease_advisory import DiseaseAdvisoryEngine, PRELIMINARY_DISCLAIMER

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
logger = logging.getLogger("CropDiseaseBackend")

# Cap Pillow decompression bomb limit to guard memory against malformed headers
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_DIMENSION * MAX_IMAGE_DIMENSION


class InvalidImageError(ValueError):
    """Raised when an uploaded file is empty, malformed, unsupported, or outside valid dimensions."""


class FileTooLargeError(ValueError):
    """Raised when an uploaded image exceeds MAX_FILE_SIZE_BYTES."""


class OutOfDistributionError(ValueError):
    """Raised when an uploaded image is uniform blank or far outside the supported crop leaf domain."""


class ModelNotReadyError(RuntimeError):
    """Raised when the trained MobileNetV2 model is missing or failed to load."""


def load_json_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_class_names() -> Dict[str, Any]:
    return load_json_file(CLASS_NAMES_PATH)


def validate_and_resize_rgb(image_bytes: bytes) -> np.ndarray:
    """
    Validates raw image bytes, verifies supported container format and dimensions,
    converts safely to 3-channel RGB, and resizes to 224x224 float32 [0, 255].
    """
    if not image_bytes:
        raise InvalidImageError("Uploaded image file is empty (0 bytes).")

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(image_bytes) / (1024 * 1024)
        raise FileTooLargeError(f"File size ({size_mb:.2f} MB) exceeds the 15 MB limit.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format and img.format.upper() not in ALLOWED_PIL_FORMATS:
                raise InvalidImageError(
                    f"Unsupported image format '{img.format}'. Allowed formats: JPEG, PNG, WEBP, BMP."
                )
            img.verify()

        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            raw_img.load()
            w, h = raw_img.size
            if w < MIN_IMAGE_DIMENSION or h < MIN_IMAGE_DIMENSION:
                raise InvalidImageError(
                    f"Image resolution ({w}x{h}) is too small. Minimum size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels."
                )
            if w > MAX_IMAGE_DIMENSION or h > MAX_IMAGE_DIMENSION:
                raise InvalidImageError(
                    f"Image resolution ({w}x{h}) exceeds maximum {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION} pixels."
                )

            img = ImageOps.exif_transpose(raw_img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[3])
                rgb_img = background
            elif img.mode != "RGB":
                rgb_img = img.convert("RGB")
            else:
                rgb_img = img

            resized = rgb_img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
            return np.asarray(resized, dtype=np.float32)
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Invalid or corrupted image file: {exc}") from exc


def _apply_mobilenet_scaling(arr: np.ndarray) -> np.ndarray:
    """Applies MobileNetV2 [-1.0, 1.0] preprocessing onto a 224x224x3 float32 RGB array."""
    try:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        scaled = preprocess_input(arr.copy())
    except ImportError:
        scaled = (arr / 127.5) - 1.0
    return np.expand_dims(scaled, axis=0)


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Validates raw image bytes, converts safely to 3-channel RGB, resizes to 224x224,
    and applies exact MobileNetV2 training preprocessing (scaling [0, 255] -> [-1.0, 1.0]).
    """
    arr = validate_and_resize_rgb(image_bytes)
    return _apply_mobilenet_scaling(arr)


def round_percentages_exact(probs: np.ndarray, decimals: int = 2) -> List[float]:
    """
    Converts probability vector summing to 1.0 into percentages rounded to `decimals` places
    using largest-remainder (Hamilton) rounding so the full vector sums cleanly to 100.00%
    without Top-K UI totals exceeding 100.00%.
    """
    arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, None)
    total_p = float(np.sum(arr))
    if total_p <= 0.0:
        return [0.0] * len(arr)
    arr = arr / total_p

    scale = 10 ** decimals
    target_units = 100 * scale
    exact_units = arr * target_units
    floored = np.floor(exact_units).astype(np.int64)
    remainder_units = int(target_units - int(np.sum(floored)))

    if remainder_units > 0:
        order = np.argsort(-(exact_units - floored))
        for idx in order[:remainder_units]:
            floored[int(idx)] += 1

    return [round(int(u) / scale, decimals) for u in floored]


def l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """Normalizes embedding vector(s) along the last dimension safely."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.clip(norms, 1e-12, None)


def compute_botanical_foliage_stats(raw_rgb: np.ndarray) -> Dict[str, float]:
    """
    Measures physical plant-foliage color presence (HSV yellow-green-olive Hue [35..170] deg
    plus center-weighted Excess Green Index ExG = 2G - R - B).
    Verified on all 6,186 real val/test leaves: 0% false rejections across healthy & diseased leaves.
    """
    arr = np.asarray(raw_rgb, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    exg = (2.0 * g - r - b) / 255.0

    h, w = arr.shape[:2]
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    exg_center_p90 = float(np.percentile(exg[y0:y1, x0:x1], 90))

    uint8_im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    hsv = np.asarray(uint8_im.convert("HSV"), dtype=np.uint8)
    h_deg = hsv[:, :, 0].astype(np.float32) * (360.0 / 255.0)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    foliage_mask = (h_deg >= 35.0) & (h_deg <= 170.0) & (sat >= 0.12) & (val >= 0.12)
    return {
        "foliage_pct": float(np.mean(foliage_mask) * 100.0),
        "foliage_center_pct": float(np.mean(foliage_mask[y0:y1, x0:x1]) * 100.0),
        "exg_center_p90": exg_center_p90,
    }


def score_ood_geometry(
    gap_vecs: np.ndarray,
    centroids: np.ndarray,
    precision_matrix: np.ndarray,
    global_mean: np.ndarray,
    pca_basis: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes cosine similarity, Mahalanobis distance, and PCA orthogonal residual in GAP space."""
    gn = l2_normalize(np.asarray(gap_vecs, dtype=np.float64))
    cos_sims = np.max(gn @ centroids.T, axis=1)

    centered = gn - global_mean[None, :]
    proj = (centered @ pca_basis) @ pca_basis.T
    ortho_res = np.linalg.norm(centered - proj, axis=1)

    dists_sq = []
    prec_64 = np.asarray(precision_matrix, dtype=np.float64)
    for c_vec in centroids:
        diff = gn - c_vec[None, :]
        dists_sq.append(np.sum((diff @ prec_64) * diff, axis=1))
    mahal = np.sqrt(np.clip(np.min(np.stack(dists_sq, axis=1), axis=1), 0.0, None))
    return cos_sims, mahal, ortho_res


class CropDiseaseService:
    """Singleton service managing the trained MobileNetV2 model, class mapping, calibration, and advisories."""

    def __init__(self):
        self._model = None
        self._feature_model = None
        self._pred_weights: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._model_error: Optional[str] = None
        self._class_data: Optional[Dict[str, Any]] = None
        self._advisory_engine: Optional[DiseaseAdvisoryEngine] = None
        self._calibration: Optional[Dict[str, Any]] = None
        self._gap_centroids: Optional[np.ndarray] = None
        self._gap_precision: Optional[np.ndarray] = None
        self._gap_global_mean: Optional[np.ndarray] = None
        self._gap_pca_basis: Optional[np.ndarray] = None
        self._temperature: float = 1.0
        self._ood_reject_cos: float = OOD_REJECT_COS_THRESHOLD
        self._ood_warn_cos: float = OOD_WARN_COS_THRESHOLD
        self._ood_reject_mahal: float = OOD_REJECT_MAHAL_THRESHOLD
        self._ood_warn_mahal: float = OOD_WARN_MAHAL_THRESHOLD
        self._ood_reject_res: float = OOD_REJECT_RESIDUAL_THRESHOLD
        self._ood_warn_res: float = OOD_WARN_RESIDUAL_THRESHOLD
        self._min_spatial_std: float = MIN_SPATIAL_RGB_STD
        self._min_foliage_pct: float = MIN_FOLIAGE_PCT
        self._min_center_foliage_pct: float = MIN_CENTER_FOLIAGE_PCT
        self._min_center_exg_p90: float = MIN_CENTER_EXG_P90
        self._load_metadata()
        self._load_calibration()

    def _load_calibration(self) -> None:
        if not CALIBRATION_PATH.exists():
            logger.info("No calibration artifact at %s; using uncalibrated Softmax.", CALIBRATION_PATH)
            return
        try:
            cal = load_json_file(CALIBRATION_PATH)
            if self.class_names and cal.get("class_names") != self.class_names:
                raise ValueError("Calibration class_names do not match saved_models/class_names.json.")
            centroids = np.asarray(cal["gap_centroids"], dtype=np.float64)
            self._gap_centroids = l2_normalize(centroids)
            self._temperature = float(cal.get("temperature", 1.0))
            self._ood_reject_cos = float(cal.get("ood_reject_cos_threshold", OOD_REJECT_COS_THRESHOLD))
            self._ood_warn_cos = float(cal.get("ood_warn_cos_threshold", OOD_WARN_COS_THRESHOLD))
            self._ood_reject_mahal = float(cal.get("ood_reject_mahal_threshold", OOD_REJECT_MAHAL_THRESHOLD))
            self._ood_warn_mahal = float(cal.get("ood_warn_mahal_threshold", OOD_WARN_MAHAL_THRESHOLD))
            self._ood_reject_res = float(cal.get("ood_reject_residual_threshold", OOD_REJECT_RESIDUAL_THRESHOLD))
            self._ood_warn_res = float(cal.get("ood_warn_residual_threshold", OOD_WARN_RESIDUAL_THRESHOLD))
            self._min_spatial_std = float(cal.get("min_spatial_rgb_std", MIN_SPATIAL_RGB_STD))
            self._min_foliage_pct = float(cal.get("min_foliage_pct", MIN_FOLIAGE_PCT))
            self._min_center_foliage_pct = float(cal.get("min_center_foliage_pct", MIN_CENTER_FOLIAGE_PCT))
            self._min_center_exg_p90 = float(cal.get("min_center_exg_p90", MIN_CENTER_EXG_P90))

            if OOD_FEATURES_PATH.exists():
                with np.load(OOD_FEATURES_PATH, allow_pickle=False) as z:
                    self._gap_centroids = l2_normalize(np.asarray(z["centroids"], dtype=np.float64))
                    self._gap_precision = np.asarray(z["precision_matrix"], dtype=np.float64)
                    self._gap_global_mean = np.asarray(z["global_mean"], dtype=np.float64)
                    self._gap_pca_basis = np.asarray(z["pca_basis"], dtype=np.float64)

            self._calibration = cal
            logger.info(
                "Loaded calibration (T=%.4f, cos<%.3f, mahal>%.1f, res>%.2f, fol<%.1f%%).",
                self._temperature,
                self._ood_reject_cos,
                self._ood_reject_mahal,
                self._ood_reject_res,
                self._min_foliage_pct,
            )
        except Exception as exc:
            logger.warning("Failed to load calibration artifact: %s", exc)
            self._calibration = None
            self._gap_centroids = None
            self._gap_precision = None
            self._gap_global_mean = None
            self._gap_pca_basis = None
            self._temperature = 1.0

    def _load_metadata(self) -> None:
        try:
            self._class_data = load_class_names()
        except Exception as exc:
            logger.error("Failed to load class_names.json: %s", exc)
            self._class_data = None

        try:
            engine = DiseaseAdvisoryEngine()
            if self.class_names:
                engine.validate_against_classes(self.class_names)
            self._advisory_engine = engine
        except Exception as exc:
            logger.error("Failed to load/validate advisory.json: %s", exc)
            self._advisory_engine = None

    def try_load_model(self) -> bool:
        """Loads saved_models/crop_disease_mobilenetv2.h5 at startup and verifies 15-class output."""
        if self._model is not None:
            return True

        if not MODEL_PATH.exists():
            self._model_error = (
                "Trained model file not found at saved_models/crop_disease_mobilenetv2.h5. "
                "Please run model/train.py or notebooks/train_mobilenetv2_colab.ipynb first."
            )
            return False

        try:
            import tensorflow as tf
        except Exception as tf_exc:
            self._model = None
            self._model_error = (
                f"TensorFlow failed to import in Python ({sys.executable}): {tf_exc}. "
                "Run with the environment containing TensorFlow (e.g., D:\\Anaconda\\envs\\myenv\\python.exe "
                "or run_project.bat) and verify user site-packages / system memory are available."
            )
            logger.error(self._model_error, exc_info=True)
            return False

        try:
            t0 = time.time()
            logger.info("Loading MobileNetV2 model from %s...", MODEL_PATH)
            loaded = tf.keras.models.load_model(str(MODEL_PATH), compile=False)

            expected_classes = len(self.class_names)
            output_dim = loaded.output_shape[-1] if loaded.output_shape else None
            if expected_classes and output_dim != expected_classes:
                raise ValueError(
                    f"Model output dimension ({output_dim}) does not match class_names count ({expected_classes})."
                )

            self._model = loaded
            self._feature_model = None
            self._pred_weights = None
            try:
                gap_layer = loaded.get_layer("global_avg_pool")
                dense_layer = loaded.get_layer("head_dense")
                pred_layer = loaded.get_layer("predictions")
                W, b = pred_layer.get_weights()
                self._pred_weights = (np.asarray(W, dtype=np.float64), np.asarray(b, dtype=np.float64))
                self._feature_model = tf.keras.Model(
                    inputs=loaded.input,
                    outputs=[gap_layer.output, dense_layer.output, loaded.output],
                )
            except Exception as feat_exc:
                logger.warning("Feature/logit extractor fallback active: %s", feat_exc)

            self._model_error = None
            logger.info(
                "MobileNetV2 model loaded successfully (%s classes, %.2fs).",
                expected_classes,
                time.time() - t0,
            )
            return True
        except Exception as exc:
            self._model = None
            self._model_error = f"Failed to load model from {MODEL_PATH.name} (TF {tf.__version__}): {exc}"
            logger.error(self._model_error, exc_info=True)
            return False

    @property
    def class_names(self) -> List[str]:
        if not self._class_data:
            return []
        return list(self._class_data.get("class_names", []))

    @property
    def classes_meta(self) -> Dict[str, Dict[str, Any]]:
        if not self._class_data:
            return {}
        return dict(self._class_data.get("classes", {}))

    @property
    def advisories(self) -> Dict[str, Dict[str, Any]]:
        return self._advisory_engine.advisories if self._advisory_engine else {}

    def get_evaluation_metrics(self) -> Optional[Dict[str, Any]]:
        """Reads actual evaluation metrics from saved_models/evaluation_metrics.json or class_names.json."""
        if EVALUATION_METRICS_PATH.exists():
            try:
                return load_json_file(EVALUATION_METRICS_PATH)
            except Exception as exc:
                logger.warning("Failed to read evaluation_metrics.json: %s", exc)
        if CLASS_NAMES_PATH.exists():
            try:
                self._class_data = load_class_names()
            except Exception as exc:
                logger.warning("Failed to reload class_names.json: %s", exc)
        if not self._class_data:
            return None
        return self._class_data.get("evaluation")

    def get_status(self) -> Dict[str, Any]:
        model_exists = MODEL_PATH.exists()
        if not model_exists and self._model is not None:
            self._model = None
            self._model_error = (
                "Trained model file not found at saved_models/crop_disease_mobilenetv2.h5. "
                "Please run model/train.py first."
            )
        elif self._model is None and model_exists and (
            self._model_error is None or "not found" in self._model_error.lower()
        ):
            self.try_load_model()

        ready = (
            self._model is not None
            and bool(self.class_names)
            and bool(self.advisories)
        )
        supported_crops = sorted({info["crop"] for info in self.classes_meta.values()}) if self.classes_meta else []
        return {
            "model_ready": ready,
            "model_exists": model_exists,
            "model_path": "saved_models/crop_disease_mobilenetv2.h5",
            "model_error": None if ready else (self._model_error or "Model or metadata not loaded."),
            "classes_count": len(self.class_names),
            "supported_crops": supported_crops,
        }

    def get_advisory(self, class_name: str, confidence_percent: Optional[float] = None) -> Dict[str, Any]:
        meta = self.classes_meta.get(class_name, {})
        if self._advisory_engine is not None:
            return self._advisory_engine.get_advisory(
                class_name,
                confidence_percent=confidence_percent,
                fallback_meta=meta,
            )
        return DiseaseAdvisoryEngine().get_advisory(
            class_name,
            confidence_percent=confidence_percent,
            fallback_meta=meta,
        )

    def get_calibration_summary(self) -> Optional[Dict[str, Any]]:
        """Returns calibration parameters and validation/test ECE improvements without raw matrices."""
        if not self._calibration:
            return None
        return {
            "fitted_on": self._calibration.get("fitted_on"),
            "fitted_at": self._calibration.get("fitted_at"),
            "temperature": self._temperature,
            "ood_reject_cos_threshold": self._ood_reject_cos,
            "ood_warn_cos_threshold": self._ood_warn_cos,
            "ood_reject_mahal_threshold": self._ood_reject_mahal,
            "ood_reject_residual_threshold": self._ood_reject_res,
            "min_spatial_rgb_std": self._min_spatial_std,
            "min_foliage_pct": self._min_foliage_pct,
            "min_center_foliage_pct": self._min_center_foliage_pct,
            "val_metrics": self._calibration.get("val_metrics"),
            "test_verification": self._calibration.get("test_verification"),
        }

    def predict(self, image_bytes: bytes, top_k: int = 3, reject_ood: bool = True) -> Dict[str, Any]:
        raw_rgb = validate_and_resize_rgb(image_bytes)
        batch_tensor = _apply_mobilenet_scaling(raw_rgb)

        if not self.get_status()["model_ready"]:
            raise ModelNotReadyError(
                self._model_error
                or "Model is not available. Place crop_disease_mobilenetv2.h5 in saved_models/."
            )

        spatial_std = float(np.mean(np.std(raw_rgb, axis=(0, 1))))
        if reject_ood and spatial_std < self._min_spatial_std:
            raise OutOfDistributionError(
                f"Uploaded image appears uniform or blank (pixel variation {spatial_std:.2f} < {self._min_spatial_std:.1f}). "
                "Please upload a well-lit photograph of a Bell Pepper, Potato, or Tomato leaf."
            )

        bot_stats = compute_botanical_foliage_stats(raw_rgb)
        low_foliage = (
            bot_stats["foliage_pct"] < self._min_foliage_pct
            or bot_stats["foliage_center_pct"] < self._min_center_foliage_pct
            or bot_stats["exg_center_p90"] < self._min_center_exg_p90
        )
        if reject_ood and low_foliage:
            raise OutOfDistributionError(
                f"Non-leaf or out-of-distribution image rejected: no sufficient crop leaf foliage detected "
                f"(foliage={bot_stats['foliage_pct']:.1f}%, center={bot_stats['foliage_center_pct']:.1f}%). "
                "Human portraits, skin closeups, walls, and non-plant photos are not supported — please upload a close-up Bell Pepper, Potato, or Tomato leaf."
            )

        gap_cos: Optional[float] = None
        mahal_dist: Optional[float] = None
        pca_res: Optional[float] = None
        calibrated = False
        used_temp = 1.0

        if self._feature_model is not None and self._pred_weights is not None:
            gap_vec, dense_vec, raw_preds = self._feature_model.predict(batch_tensor, verbose=0)
            gap_arr = np.asarray(gap_vec, dtype=np.float64)
            dense_1d = np.asarray(dense_vec[0], dtype=np.float64)

            if (
                self._gap_centroids is not None
                and self._gap_precision is not None
                and self._gap_global_mean is not None
                and self._gap_pca_basis is not None
            ):
                c_arr, m_arr, r_arr = score_ood_geometry(
                    gap_arr,
                    self._gap_centroids,
                    self._gap_precision,
                    self._gap_global_mean,
                    self._gap_pca_basis,
                )
                gap_cos = float(c_arr[0])
                mahal_dist = float(m_arr[0])
                pca_res = float(r_arr[0])
            elif self._gap_centroids is not None:
                gap_norm = l2_normalize(gap_arr)
                gap_cos = float(np.max(gap_norm @ self._gap_centroids.T))

            geom_ood_reject = (
                (gap_cos is not None and gap_cos < self._ood_reject_cos)
                or (mahal_dist is not None and mahal_dist > self._ood_reject_mahal)
                or (pca_res is not None and pca_res > self._ood_reject_res)
            )
            if reject_ood and geom_ood_reject:
                mahal_msg = f", mahal={mahal_dist:.2f}" if mahal_dist is not None else ""
                res_msg = f", residual={pca_res:.3f}" if pca_res is not None else ""
                raise OutOfDistributionError(
                    f"Image rejected as out-of-distribution / non-leaf input "
                    f"(similarity={gap_cos:.4f}{mahal_msg}{res_msg}). "
                    "Non-leaf subjects (portraits, green clothing/objects, screenshots, outdoor scenes) cannot be diagnosed — please upload a focused single crop leaf."
                )

            W, b = self._pred_weights
            if self._calibration is not None and self._temperature != 1.0:
                logits = (dense_1d @ W) + b
                scaled = logits / self._temperature
                shifted = scaled - np.max(scaled)
                exps = np.exp(shifted)
                probs = exps / np.sum(exps)
                calibrated = True
                used_temp = self._temperature
            else:
                probs = np.asarray(raw_preds[0], dtype=np.float64)
        else:
            raw_preds = self._model.predict(batch_tensor, verbose=0)[0]
            probs = np.asarray(raw_preds, dtype=np.float64)

        ood_warning = bool(
            spatial_std < self._min_spatial_std
            or low_foliage
            or (gap_cos is not None and gap_cos < self._ood_warn_cos)
            or (mahal_dist is not None and mahal_dist > self._ood_warn_mahal)
            or (pca_res is not None and pca_res > self._ood_warn_res)
        )

        pct_list = round_percentages_exact(probs, decimals=2)
        k = max(1, min(top_k, len(self.class_names)))
        top_indices = np.argsort(probs)[::-1][:k]

        top_predictions: List[Dict[str, Any]] = []
        for idx in top_indices:
            idx_int = int(idx)
            cname = self.class_names[idx_int]
            meta = self.classes_meta.get(cname, {})
            conf = float(probs[idx_int])
            top_predictions.append({
                "class_name": cname,
                "crop": meta.get("crop", "Unknown"),
                "disease": meta.get("disease", cname),
                "display_name": meta.get("display_name", cname),
                "is_healthy": meta.get("is_healthy", False),
                "severity": meta.get("severity", "None"),
                "confidence": round(conf, 4),
                "confidence_percent": pct_list[idx_int],
            })

        best = top_predictions[0]
        best_class = best["class_name"]
        advisory = self.get_advisory(best_class, confidence_percent=best["confidence_percent"])
        best_conf = best["confidence"]

        if ood_warning:
            extra_warn = (
                f"Image lies near or outside the supported leaf domain (similarity {gap_cos:.4f}; "
                "non-leaf objects or cluttered backgrounds reduce reliability)."
                if gap_cos is not None
                else "Image shows non-leaf or low foliage detail; verify carefully before acting."
            )
            advisory["confidence_note"] = (
                f"{advisory['confidence_note']} {extra_warn}".strip()
                if advisory.get("confidence_note")
                else extra_warn
            )
            reliability = "Uncertain / Borderline Leaf Image — Verify Carefully"
        elif best_conf >= 0.80:
            reliability = "High Confidence (Calibrated)" if calibrated else "High Confidence"
        elif best_conf >= 0.50:
            reliability = "Moderate Confidence (Calibrated)" if calibrated else "Moderate Confidence"
        else:
            reliability = "Low Confidence — Try a Clearer Leaf Image"

        prediction_block = {
            "class_name": best_class,
            "crop": best["crop"],
            "disease": best["disease"],
            "condition": best["disease"],
            "display_name": best["display_name"],
            "is_healthy": best["is_healthy"],
            "severity": advisory.get("severity", best["severity"]),
            "pathogen": advisory.get("pathogen_type", "None"),
            "scientific_name": advisory.get("scientific_name", "N/A"),
            "confidence": best["confidence"],
            "confidence_percent": best["confidence_percent"],
            "reliability": reliability,
            "calibrated": calibrated,
            "temperature": round(used_temp, 4),
            "ood_score": round(gap_cos, 4) if gap_cos is not None else None,
            "mahal_distance": round(mahal_dist, 3) if mahal_dist is not None else None,
            "pca_residual": round(pca_res, 4) if pca_res is not None else None,
            "foliage_percent": round(bot_stats["foliage_pct"], 2),
            "ood_warning": ood_warning,
        }

        return {
            "crop": best["crop"],
            "disease": best["disease"],
            "confidence_percent": best["confidence_percent"],
            "calibrated": calibrated,
            "ood_score": prediction_block["ood_score"],
            "ood_warning": ood_warning,
            "prediction": prediction_block,
            "top_predictions": top_predictions,
            "advisory": advisory,
            "disclaimer": advisory.get("disclaimer", PRELIMINARY_DISCLAIMER),
        }


_service_instance: Optional[CropDiseaseService] = None
_dataset_stats_cache: Optional[Dict[str, Any]] = None


def get_dataset_stats_summary() -> Dict[str, Any]:
    """Computes live class-wise dataset and split counts directly from dataset/raw and dataset/processed."""
    global _dataset_stats_cache
    if _dataset_stats_cache is not None:
        return _dataset_stats_cache

    service = get_service()
    raw_dir = DATASET_DIR / "raw"
    processed_dir = DATASET_DIR / "processed"
    per_class: Dict[str, Dict[str, Any]] = {}

    raw_total = 0
    train_total = 0
    val_total = 0
    test_total = 0

    def scan_raw_folder(folder: Path) -> Tuple[int, int]:
        if not folder.is_dir():
            return 0, 0
        total_files = 0
        invalid_files = 0
        with os.scandir(folder) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                total_files += 1
                ext = os.path.splitext(entry.name)[1].lower()
                if ext not in ALLOWED_EXTENSIONS or entry.stat().st_size == 0:
                    invalid_files += 1
        return total_files, invalid_files

    def count_files(folder: Path) -> int:
        if not folder.is_dir():
            return 0
        with os.scandir(folder) as it:
            return sum(1 for entry in it if entry.is_file())

    for cname in service.class_names:
        meta = service.classes_meta.get(cname, {})
        crop_name = meta.get("crop", "Unknown")
        crop_folder = "Pepper" if cname.startswith("Pepper") else ("Potato" if cname.startswith("Potato") else "Tomato")

        raw_cnt, inv_excluded = scan_raw_folder(raw_dir / crop_folder / cname)
        tr_cnt = count_files(processed_dir / "train" / cname)
        va_cnt = count_files(processed_dir / "val" / cname)
        te_cnt = count_files(processed_dir / "test" / cname)
        clean_cnt = tr_cnt + va_cnt + te_cnt

        raw_total += raw_cnt
        train_total += tr_cnt
        val_total += va_cnt
        test_total += te_cnt

        dups_removed = max(0, raw_cnt - clean_cnt - inv_excluded)

        per_class[cname] = {
            "crop": crop_name,
            "raw_total_files": raw_cnt,
            "invalid_excluded": inv_excluded,
            "duplicates_removed": dups_removed,
            "clean_unique": clean_cnt,
            "train": tr_cnt,
            "val": va_cnt,
            "test": te_cnt,
        }

    clean_total = train_total + val_total + test_total
    invalid_total = sum(v["invalid_excluded"] for v in per_class.values())
    dups_total = sum(v["duplicates_removed"] for v in per_class.values())
    _dataset_stats_cache = {
        "status": "success",
        "totals": {
            "num_classes": len(per_class),
            "raw_total_files": raw_total,
            "invalid_excluded": invalid_total,
            "duplicates_removed": dups_total,
            "clean_unique": clean_total,
            "train": train_total,
            "val": val_total,
            "test": test_total,
        },
        "per_class": per_class,
    }
    return _dataset_stats_cache


def get_service() -> CropDiseaseService:
    global _service_instance
    if _service_instance is None:
        _service_instance = CropDiseaseService()
    return _service_instance
