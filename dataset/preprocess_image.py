"""
Image Validation, RGB Conversion, 224x224 Resizing, Hashing & Tensor Preprocessing
AI-Enabled Crop Disease Detection and Advisory System

Simple English Overview:
- Checks whether an image file is empty, corrupted, or unreadable without changing the original file.
- Computes three fingerprints (raw file MD5, decoded RGB pixel MD5, and perceptual dHash-64) to catch duplicates.
- Safely converts any image format (including transparent RGBA PNGs or grayscale) to 3-channel RGB.
- Resizes every clean image to 224x224 pixels (the exact input size required by MobileNetV2).
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TARGET_SIZE: Tuple[int, int] = (224, 224)
JPEG_QUALITY: int = 95
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Block 1: Cryptographic & Perceptual Hashing (Duplicate Detection)
# ---------------------------------------------------------------------------
def compute_md5_bytes(data: bytes) -> str:
    """Computes an exact MD5 fingerprint of raw file or pixel bytes."""
    return hashlib.md5(data).hexdigest()


def compute_pixel_md5(rgb_img: Image.Image) -> str:
    """Computes MD5 over decoded RGB pixels so identical images match even if headers differ."""
    rgb_bytes = np.asarray(rgb_img, dtype=np.uint8).tobytes()
    return hashlib.md5(rgb_bytes).hexdigest()


def compute_dhash64(rgb_img: Image.Image) -> str:
    """
    Computes a 64-bit perceptual difference hash (dHash).
    It shrinks the image to 9x8 grayscale and compares adjacent pixel brightness,
    catching visually identical duplicates even across minor recompression.
    """
    small = rgb_img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    diff_bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    hash_int = 0
    for bit in diff_bits:
        hash_int = (hash_int << 1) | int(bit)
    return f"{hash_int:016x}"


# ---------------------------------------------------------------------------
# Block 2: Safe RGB Normalization & 224x224 Resizing
# ---------------------------------------------------------------------------
def convert_to_rgb(img: Image.Image) -> Image.Image:
    """
    Applies EXIF rotation if present and safely converts any image mode
    (e.g., RGBA PNG with transparency, grayscale L, palette P) into 3-channel RGB.
    """
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
        white_bg.paste(rgba, mask=rgba.split()[3])
        return white_bg
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def resize_image(rgb_img: Image.Image, target_size: Tuple[int, int] = TARGET_SIZE) -> Image.Image:
    """Resizes an RGB image to 224x224 using bilinear interpolation (matching TensorFlow/Keras)."""
    if rgb_img.size == target_size:
        return rgb_img
    return rgb_img.resize(target_size, Image.Resampling.BILINEAR)


# ---------------------------------------------------------------------------
# Block 3: Non-Destructive Raw Image Validation
# ---------------------------------------------------------------------------
def inspect_image_file(file_path: Path) -> Dict[str, Any]:
    """
    Reads an image file strictly read-only to verify integrity and extract metadata + hashes.
    Returns a dictionary with is_valid=True/False and detailed reason if invalid.
    """
    rel_path = str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/") if file_path.is_relative_to(PROJECT_ROOT) else str(file_path)
    ext = file_path.suffix.lower() or "<none>"

    raw_bytes = file_path.read_bytes()
    if len(raw_bytes) == 0:
        return {
            "is_valid": False,
            "path": rel_path,
            "file_size_bytes": 0,
            "extension": ext,
            "reason": "0-byte empty file",
        }

    if ext not in ALLOWED_EXTENSIONS:
        return {
            "is_valid": False,
            "path": rel_path,
            "file_size_bytes": len(raw_bytes),
            "extension": ext,
            "reason": f"unsupported file extension '{ext}'",
        }

    try:
        # First pass checks container header without decoding full pixels
        with Image.open(io.BytesIO(raw_bytes)) as img_check:
            img_check.verify()

        # Second pass decodes every pixel to catch truncated/corrupted image streams
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            original_mode = img.mode
            orig_w, orig_h = img.size
            rgb_img = convert_to_rgb(img)
            pixel_md5 = compute_pixel_md5(rgb_img)
            dhash64 = compute_dhash64(rgb_img)

        return {
            "is_valid": True,
            "path": rel_path,
            "file_size_bytes": len(raw_bytes),
            "extension": ext,
            "original_mode": original_mode,
            "converted_to_rgb": original_mode != "RGB",
            "original_width": orig_w,
            "original_height": orig_h,
            "raw_md5": compute_md5_bytes(raw_bytes),
            "pixel_md5": pixel_md5,
            "dhash64": dhash64,
            "reason": "ok",
        }
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return {
            "is_valid": False,
            "path": rel_path,
            "file_size_bytes": len(raw_bytes),
            "extension": ext,
            "reason": f"corrupted or unreadable image: {exc}",
        }


# ---------------------------------------------------------------------------
# Block 4: Saving Preprocessed 224x224 RGB Images & MobileNetV2 Verification
# ---------------------------------------------------------------------------
def preprocess_and_save_image(
    src_path: Path,
    dst_path: Path,
    target_size: Tuple[int, int] = TARGET_SIZE,
    quality: int = JPEG_QUALITY,
) -> Dict[str, Any]:
    """
    Loads a raw image read-only, converts it to RGB, resizes it to 224x224,
    and writes a clean JPEG to dst_path. Never touches src_path.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        im.load()
        rgb_img = convert_to_rgb(im)
        resized = resize_image(rgb_img, target_size=target_size)
        resized.save(dst_path, format="JPEG", quality=quality)

    saved_bytes = dst_path.read_bytes()
    return {
        "processed_md5": compute_md5_bytes(saved_bytes),
        "width": target_size[0],
        "height": target_size[1],
        "mode": "RGB",
        "size_bytes": len(saved_bytes),
    }


def apply_mobilenetv2_scaling(rgb_array: np.ndarray) -> Tuple[np.ndarray, str]:
    """Scales float32 [0, 255] image arrays into MobileNetV2 [-1.0, +1.0] range."""
    try:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        return preprocess_input(rgb_array.astype(np.float32)), "tensorflow.keras.applications.mobilenet_v2.preprocess_input"
    except ImportError:
        return (rgb_array.astype(np.float32) / 127.5) - 1.0, "numpy_equivalent_(x/127.5)-1.0"


def verify_mobilenetv2_tensors(
    image_paths: Iterable[Path],
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> Dict[str, Any]:
    """Verifies that processed images load as (224, 224, 3) RGB tensors inside [-1.0, +1.0]."""
    paths = list(image_paths)
    mins: List[float] = []
    maxs: List[float] = []
    shapes: List[List[int]] = []
    impl_used = ""

    for path in paths:
        with Image.open(path) as im:
            rgb = resize_image(convert_to_rgb(im), target_size=target_size)
            arr = np.asarray(rgb, dtype=np.float32)
            scaled, impl_used = apply_mobilenetv2_scaling(arr)
            shapes.append(list(scaled.shape))
            mins.append(float(np.min(scaled)))
            maxs.append(float(np.max(scaled)))

    min_val = min(mins) if mins else 0.0
    max_val = max(maxs) if maxs else 0.0
    in_range = (-1.0001 <= min_val) and (max_val <= 1.0001)

    return {
        "target_size": [target_size[0], target_size[1], 3],
        "scaling": impl_used or "mobilenet_v2.preprocess_input",
        "samples_checked": len(paths),
        "verified_shapes": all(s == [target_size[0], target_size[1], 3] for s in shapes),
        "observed_min": round(min_val, 6),
        "observed_max": round(max_val, 6),
        "within_minus1_to_1": in_range,
    }


def main() -> None:
    """CLI verification check on existing processed test samples (read-only)."""
    test_dir = PROJECT_ROOT / "dataset" / "processed" / "test"
    if not test_dir.is_dir():
        print(f"Processed test directory not found at {test_dir}.")
        raise SystemExit(1)

    sample_paths = []
    for cls_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        files = sorted(f for f in cls_dir.iterdir() if f.is_file())
        if files:
            sample_paths.append(files[0])

    result = verify_mobilenetv2_tensors(sample_paths)
    print(json.dumps(result, indent=2))
    if not (result["verified_shapes"] and result["within_minus1_to_1"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
