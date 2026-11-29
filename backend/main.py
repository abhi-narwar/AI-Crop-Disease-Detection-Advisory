"""
FastAPI Backend Entrypoint
AI-Enabled Crop Disease Detection and Advisory System

Endpoints:
- GET  /         : Serves the responsive frontend UI
- GET  /health   : Service and model readiness check
- GET  /classes  : Lists supported crops and 15 disease/healthy classes
- POST /predict  : Predicts crop, disease, confidence %, top 3 predictions & advisory
- GET  /advisories, /model-info, /dataset-stats : Supporting catalog & analytics endpoints
- GET  /docs     : Interactive Swagger OpenAPI documentation

Run on Windows:
    D:\\Anaconda\\envs\\myenv\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
or:
    D:\\Anaconda\\envs\\myenv\\python.exe -m backend.main
"""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EXTENSIONS,
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    FRONTEND_DIR,
    MAX_FILE_SIZE_BYTES,
    UPLOAD_READ_CHUNK_BYTES,
    get_cors_settings,
)
from backend.disease_advisory import PRELIMINARY_DISCLAIMER
from backend.schemas import (
    AdvisoriesResponse,
    ClassesResponse,
    DatasetStatsResponse,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
)
from backend.utils import (
    FileTooLargeError,
    InvalidImageError,
    ModelNotReadyError,
    OutOfDistributionError,
    get_dataset_stats_summary,
    get_service,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CropDiseaseAPI")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads the trained MobileNetV2 model and metadata once at FastAPI startup."""
    service = get_service()
    if not service.try_load_model():
        logger.warning(
            "Startup completed in degraded mode (model not loaded): %s",
            service.get_status()["model_error"],
        )
    yield


app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, **get_cors_settings())

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled server error on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "detail": "An internal server error occurred while processing the request.",
        },
    )


async def read_upload_bounded(file: UploadFile, max_bytes: int = MAX_FILE_SIZE_BYTES) -> bytes:
    """Reads an uploaded file in chunks and aborts early with FileTooLargeError if it exceeds max_bytes."""
    chunks = []
    total = 0
    while True:
        chunk = await file.read(UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            size_mb = total / (1024 * 1024)
            raise FileTooLargeError(f"File size (>{size_mb:.2f} MB) exceeds the 15 MB limit.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/", include_in_schema=False)
async def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": "Frontend not found. Visit /docs for Swagger API."})


@app.get(
    "/health",
    tags=["System"],
    response_model=HealthResponse,
    summary="Service & MobileNetV2 Readiness Check",
)
async def health_check():
    """Returns backend health, MobileNetV2 model availability, and supported crop summary."""
    status_info = get_service().get_status()
    return {
        "status": "healthy" if status_info["model_ready"] else "degraded",
        "service": API_TITLE,
        "model_ready": status_info["model_ready"],
        "model_exists": status_info["model_exists"],
        "model_path": status_info["model_path"],
        "model_error": status_info["model_error"],
        "classes_count": status_info["classes_count"],
        "supported_crops": status_info["supported_crops"],
    }


@app.get(
    "/classes",
    tags=["Catalog"],
    response_model=ClassesResponse,
    responses={503: {"model": ErrorResponse}},
    summary="List Supported Crops & 15 Disease Classes",
)
async def list_classes():
    """Returns all supported crops and 15 disease/healthy classes from saved_models/class_names.json."""
    service = get_service()
    if not service.class_names:
        raise HTTPException(
            status_code=503,
            detail="Class mapping file saved_models/class_names.json is missing or unreadable.",
        )

    crops_grouped = {}
    flat_classes = []
    for idx, cname in enumerate(service.class_names):
        meta = service.classes_meta.get(cname, {})
        crop = meta.get("crop", "Unknown")
        item = {
            "index": idx,
            "class_name": cname,
            "crop": crop,
            "disease": meta.get("disease", cname),
            "display_name": meta.get("display_name", cname),
            "is_healthy": meta.get("is_healthy", False),
            "pathogen": meta.get("pathogen", "Unknown"),
            "severity": meta.get("severity", "None"),
        }
        crops_grouped.setdefault(crop, []).append(item)
        flat_classes.append(item)

    return {
        "status": "success",
        "total_classes": len(flat_classes),
        "crops": list(crops_grouped.keys()),
        "classes_by_crop": crops_grouped,
        "classes": flat_classes,
    }


@app.post(
    "/predict",
    tags=["Inference"],
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid, empty, unsupported, or corrupted image"},
        413: {"model": ErrorResponse, "description": "Uploaded file exceeds 15 MB limit"},
        422: {"model": ErrorResponse, "description": "Uploaded image rejected as non-leaf or out-of-distribution input"},
        503: {"model": ErrorResponse, "description": "Trained MobileNetV2 model not loaded"},
    },
    summary="Classify Leaf Image & Return Disease Advisory",
)
async def predict(
    file: UploadFile = File(..., description="Crop leaf image file (JPG, JPEG, PNG, WEBP, BMP)"),
    top_k: int = Query(default=3, ge=1, le=15, description="Number of top candidate predictions"),
    reject_ood: bool = Query(default=True, description="Reject non-leaf or uniform blank images with HTTP 422"),
):
    """
    Validates an uploaded leaf image, converts to RGB, resizes to 224x224,
    applies MobileNetV2 [-1, 1] preprocessing, checks out-of-distribution leaf similarity,
    runs temperature-calibrated MobileNetV2 inference, and returns the predicted crop,
    disease, calibrated confidence %, top 3 candidates, and treatment advisory.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided in upload.")

    ext = Path(file.filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed formats: JPG, JPEG, PNG, WEBP, BMP.",
        )

    raw_ctype = (file.content_type or "").lower()
    content_type = raw_ctype.split(";")[0].strip()
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Please upload a valid image file.",
        )

    service = get_service()
    try:
        image_bytes = await read_upload_bounded(file)
        result = service.predict(image_bytes, top_k=top_k, reject_ood=reject_ood)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except OutOfDistributionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    result["status"] = "success"
    result["filename"] = file.filename
    return result


@app.get(
    "/advisories",
    tags=["Catalog"],
    response_model=AdvisoriesResponse,
    responses={503: {"model": ErrorResponse}},
    summary="List All 15 Disease & Healthy Advisories",
)
async def get_all_advisories():
    """Returns all 15 disease/healthy agronomic advisory profiles from backend/advisory.json."""
    service = get_service()
    if not service.advisories:
        raise HTTPException(status_code=503, detail="Advisory knowledge base backend/advisory.json not loaded.")
    return {
        "status": "success",
        "total": len(service.advisories),
        "disclaimer": PRELIMINARY_DISCLAIMER,
        "advisories": service.advisories,
    }


@app.get(
    "/model-info",
    tags=["Metadata"],
    response_model=ModelInfoResponse,
    summary="Model Architecture & Held-Out Evaluation Metrics",
)
async def get_model_info():
    """Returns model readiness and actual evaluation metrics from saved_models/evaluation_metrics.json."""
    service = get_service()
    status_info = service.get_status()
    metrics = service.get_evaluation_metrics()

    return {
        "model_name": "MobileNetV2 Transfer Learning Classifier",
        "model_ready": status_info["model_ready"],
        "model_error": status_info["model_error"],
        "input_shape": [224, 224, 3],
        "preprocessing": "mobilenet_v2.preprocess_input",
        "num_classes": status_info["classes_count"],
        "evaluated": metrics is not None,
        "metrics": metrics,
        "calibration": service.get_calibration_summary(),
    }


@app.get(
    "/dataset-stats",
    tags=["Metadata"],
    response_model=DatasetStatsResponse,
    summary="Dataset Cleaning & 70:15:15 Stratified Split Statistics",
)
async def get_dataset_stats():
    """Returns live dataset and 70:15:15 split counts from dataset/raw and dataset/processed."""
    return get_dataset_stats_summary()


if __name__ == "__main__":
    import uvicorn

    print("=" * 65, flush=True)
    print(" Starting AI Crop Disease Detection & Advisory API", flush=True)
    print(" Loading TensorFlow & MobileNetV2 (~15-25s on CPU)...", flush=True)
    print(" Web UI      : http://127.0.0.1:8000", flush=True)
    print(" Swagger Docs: http://127.0.0.1:8000/docs", flush=True)
    print("=" * 65, flush=True)
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=False)
