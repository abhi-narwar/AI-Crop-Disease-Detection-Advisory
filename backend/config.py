"""
Central Backend Configuration & Paths
AI-Enabled Crop Disease Detection and Advisory System
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATASET_DIR = PROJECT_ROOT / "dataset"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"

MODEL_PATH = SAVED_MODELS_DIR / "crop_disease_mobilenetv2.h5"
CLASS_NAMES_PATH = SAVED_MODELS_DIR / "class_names.json"
EVALUATION_METRICS_PATH = SAVED_MODELS_DIR / "evaluation_metrics.json"
MODEL_CONFIG_PATH = SAVED_MODELS_DIR / "model_config.json"
CALIBRATION_PATH = SAVED_MODELS_DIR / "ood_calibration.json"
OOD_FEATURES_PATH = SAVED_MODELS_DIR / "ood_features.npz"
ADVISORY_PATH = BACKEND_DIR / "advisory.json"

IMG_SIZE: Tuple[int, int] = (224, 224)
MIN_IMAGE_DIMENSION: int = 32
MAX_IMAGE_DIMENSION: int = 8192
MAX_FILE_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB
UPLOAD_READ_CHUNK_BYTES: int = 1024 * 1024   # 1 MB streaming read chunks

# Validation-derived out-of-distribution (OOD) & botanical leaf-domain safety defaults
OOD_REJECT_COS_THRESHOLD: float = 0.878
OOD_WARN_COS_THRESHOLD: float = 0.910
OOD_REJECT_MAHAL_THRESHOLD: float = 12.0
OOD_WARN_MAHAL_THRESHOLD: float = 10.5
OOD_REJECT_RESIDUAL_THRESHOLD: float = 0.28
OOD_WARN_RESIDUAL_THRESHOLD: float = 0.22
MIN_SPATIAL_RGB_STD: float = 3.0
MIN_FOLIAGE_PCT: float = 4.5
MIN_CENTER_FOLIAGE_PCT: float = 7.5
MIN_CENTER_EXG_P90: float = 0.02

ALLOWED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_PIL_FORMATS: Set[str] = {"JPEG", "PNG", "WEBP", "BMP"}
ALLOWED_CONTENT_TYPES: Set[str] = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
}

API_TITLE = "AI Crop Disease Detection & Advisory API"
API_DESCRIPTION = (
    "Production-style FastAPI inference backend powered by MobileNetV2 transfer learning "
    "for automated Bell Pepper, Potato, and Tomato leaf disease classification and agronomic advisory."
)
API_VERSION = "2.1.0"


def get_cors_settings() -> dict:
    """
    Configures CORS safely: uses explicit comma-separated origins from CORS_ALLOW_ORIGINS
    when set; otherwise allows wildcard origins without credentials (spec-compliant).
    """
    raw_origins = os.environ.get("CORS_ALLOW_ORIGINS", "*").strip()
    origins: List[str] = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    allow_credentials = origins != ["*"]
    return {
        "allow_origins": origins,
        "allow_credentials": allow_credentials,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["*"],
    }
