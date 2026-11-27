"""
Pydantic v2 Response & Error Schemas for FastAPI Swagger / OpenAPI Documentation
AI-Enabled Crop Disease Detection and Advisory System
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    status: str = Field(default="error", examples=["error"])
    detail: str = Field(..., examples=["Invalid or corrupted image file."])


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    service: str
    model_ready: bool
    model_exists: bool
    model_path: str
    model_error: Optional[str] = None
    classes_count: int
    supported_crops: List[str]


class ClassMetadataItem(BaseModel):
    index: int
    class_name: str
    crop: str
    disease: str
    display_name: str
    is_healthy: bool
    pathogen: str
    severity: str


class ClassesResponse(BaseModel):
    status: str = "success"
    total_classes: int
    crops: List[str]
    classes_by_crop: Dict[str, List[ClassMetadataItem]]
    classes: List[ClassMetadataItem]


class TopPredictionItem(BaseModel):
    class_name: str
    crop: str
    disease: str
    display_name: str
    is_healthy: bool
    severity: str
    confidence: float
    confidence_percent: float


class PredictionSummary(BaseModel):
    class_name: str
    crop: str
    disease: str
    condition: str
    display_name: str
    is_healthy: bool
    severity: str
    pathogen: str
    scientific_name: str
    confidence: float
    confidence_percent: float
    reliability: str
    calibrated: bool = False
    temperature: float = 1.0
    ood_score: Optional[float] = None
    mahal_distance: Optional[float] = None
    pca_residual: Optional[float] = None
    foliage_percent: Optional[float] = None
    ood_warning: bool = False


class AdvisoryDetail(BaseModel):
    class_name: str
    crop: str
    disease_name: str
    condition: str
    display_name: str
    is_healthy: bool
    severity: str
    pathogen_type: str
    scientific_name: str
    short_description: str
    summary: str
    visible_symptoms: List[str]
    visual_symptoms: List[str]
    favorable_conditions: List[str]
    prevention_measures: List[str]
    preventive_measures: List[str]
    management_recommendations: List[str]
    immediate_actions: List[str]
    organic_control: List[str]
    chemical_control: List[str]
    when_to_consult_expert: List[str]
    disclaimer: str
    confidence_note: Optional[str] = None


class PredictResponse(BaseModel):
    status: str = "success"
    filename: str
    crop: str
    disease: str
    confidence_percent: float
    calibrated: bool = False
    ood_score: Optional[float] = None
    ood_warning: bool = False
    prediction: PredictionSummary
    top_predictions: List[TopPredictionItem]
    advisory: AdvisoryDetail
    disclaimer: str


class AdvisoriesResponse(BaseModel):
    status: str = "success"
    total: int
    disclaimer: str
    advisories: Dict[str, AdvisoryDetail]


class ModelInfoResponse(BaseModel):
    model_name: str
    model_ready: bool
    model_error: Optional[str] = None
    input_shape: List[int]
    preprocessing: str
    num_classes: int
    evaluated: bool
    metrics: Optional[Dict[str, Any]] = None
    calibration: Optional[Dict[str, Any]] = None


class DatasetStatsResponse(BaseModel):
    status: str = "success"
    totals: Dict[str, Any]
    per_class: Dict[str, Dict[str, Any]]
