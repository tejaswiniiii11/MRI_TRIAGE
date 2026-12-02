from typing import Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    device: str
    total_models: int
    total_patients: int
    cohort_counts: dict[str, int]
    default_model_id: str


class ClassificationMetrics(BaseModel):
    roc_auc: float
    accuracy: float
    balanced_accuracy: float
    sensitivity: float
    specificity: float
    precision: float
    f1_score: float


class ConfusionMatrixData(BaseModel):
    tp: int
    tn: int
    fp: int
    fn: int
    total: int
    matrix: list[list[int]]


class RocOperatingPoint(BaseModel):
    threshold: float
    fpr: float
    tpr: float


class RocCurveData(BaseModel):
    fpr: list[float]
    tpr: list[float]
    thresholds: list[float]
    auc: float
    operating_point: RocOperatingPoint


class ModelDetailsInfo(BaseModel):
    backbone: str
    backbone_display: str
    embedding_dim: int
    pooling: str
    pooling_display: str
    formulation: Literal["Age-Aware", "Age-Independent"]
    is_age_aware: bool
    supports_attention: bool
    checkpoint_filename: str
    version: str
    epoch: int
    preprocessing_summary: str


class ModelSummary(BaseModel):
    id: str
    name: str
    short_name: str
    group: str
    is_default: bool
    details: ModelDetailsInfo
    metrics_at_default: ClassificationMetrics


class ModelListResponse(BaseModel):
    default_model_id: str
    models: list[ModelSummary]
    disclaimer: str


class ModelPerformanceResponse(BaseModel):
    model_id: str
    model_name: str
    formulation: Literal["Age-Aware", "Age-Independent"]
    cohort_name: str
    cohort_size: int
    threshold: float
    metrics: ClassificationMetrics
    confusion_matrix: ConfusionMatrixData
    roc_curve: RocCurveData


class GroundTruthInfo(BaseModel):
    classification: str
    classification_age_aware: str
    classification_age_independent: str
    diagnosis: Optional[str] = None
    significance: Optional[str] = None


class PatientSummary(BaseModel):
    patient_id: str
    study_instance_uid: str
    cohort: Literal["test", "val", "train"]
    clinical_age: int
    mri_sequence: str


class PatientListResponse(BaseModel):
    cohort: str
    total: int
    limit: int
    offset: int
    cohort_counts: dict[str, int]
    patients: list[PatientSummary]


class PatientDetailResponse(PatientSummary):
    original_slice_count: int
    retained_slice_count: int
    ground_truth: GroundTruthInfo


class InferenceRequest(BaseModel):
    patient_id: str = Field(..., min_length=1)
    model_id: Optional[str] = None
    threshold: float = Field(0.50, ge=0.01, le=0.99)
    age: Optional[int] = Field(None, ge=1, le=120)


class TriageRecommendation(BaseModel):
    level: Literal["routine", "urgent"]
    label: str
    description: str


class SliceAttentionItem(BaseModel):
    slice_index: int
    slice_number: int
    relative_position: float
    attention_weight: Optional[float] = None
    attention_percentage: Optional[float] = None
    is_top_contributing: bool = False
    top_rank: Optional[int] = None


class InferenceResponse(BaseModel):
    patient_id: str
    study_instance_uid: str
    cohort: Literal["test", "val", "train"]
    mri_sequence: str
    model_id: str
    model_name: str
    model_details: ModelDetailsInfo
    prediction: Literal["NORMAL", "ABNORMAL"]
    abnormality_probability: float
    confidence: float
    threshold: float
    triage_recommendation: TriageRecommendation
    is_age_aware: bool
    age_used: Optional[int] = None
    clinical_age: int
    original_slice_count: int
    retained_slice_count: int
    supports_attention: bool
    slices: list[SliceAttentionItem]
    top_contributing_slices: list[SliceAttentionItem]
    ground_truth: GroundTruthInfo
    is_concordant_with_ground_truth: bool
    disclaimer: str
