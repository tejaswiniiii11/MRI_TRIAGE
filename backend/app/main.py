from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from app.config import CodeConfig, DEFAULT_MODEL_ID, DISCLAIMER_TEXT, MRI_SEQUENCE
from app.schemas import (
    HealthResponse,
    InferenceRequest,
    InferenceResponse,
    ModelListResponse,
    ModelPerformanceResponse,
    ModelSummary,
    PatientDetailResponse,
    PatientListResponse,
)
from app.services.dicom_service import DicomService
from app.services.evaluation_service import EvaluationService
from app.services.model_registry import ModelRegistry
from app.services.patient_service import PatientService


class AppState:
    patient_service: PatientService
    dicom_service: DicomService
    model_registry: ModelRegistry
    evaluation_service: EvaluationService


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.patient_service = PatientService()
    state.dicom_service = DicomService(max_cached_patients=16)
    state.model_registry = ModelRegistry()
    state.evaluation_service = EvaluationService(
        model_registry=state.model_registry,
        patient_service=state.patient_service,
    )
    # Preload default champion checkpoint on startup
    state.model_registry.get_engine(DEFAULT_MODEL_ID)
    yield


app = FastAPI(
    title="Neuro Triage — Module 1 Inference API",
    description=(
        "FastAPI inference and visualization service for Module 1 (General Abnormality "
        "Classification) on Coronal T2-FLAIR Brain MRI studies."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "http://127.0.0.1:4200",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        device=str(CodeConfig.DEVICE),
        total_models=state.model_registry.total_models,
        total_patients=state.patient_service.total_patients,
        cohort_counts=state.patient_service.get_cohort_counts(),
        default_model_id=DEFAULT_MODEL_ID,
    )


@app.get("/api/models", response_model=ModelListResponse, tags=["Models"])
def list_models() -> ModelListResponse:
    summaries: list[ModelSummary] = []
    for meta in state.model_registry.list_model_metas():
        default_metrics = state.evaluation_service.get_default_metrics(meta.id)
        summaries.append(
            ModelSummary(
                id=meta.id,
                name=meta.name,
                short_name=meta.short_name,
                group=meta.group,
                is_default=meta.is_default,
                details=meta.details,
                metrics_at_default=default_metrics,
            )
        )
    return ModelListResponse(
        default_model_id=DEFAULT_MODEL_ID,
        models=summaries,
        disclaimer=DISCLAIMER_TEXT,
    )


@app.get(
    "/api/models/{model_id}/performance",
    response_model=ModelPerformanceResponse,
    tags=["Models"],
)
def get_model_performance(
    model_id: str,
    threshold: float = Query(0.50, ge=0.01, le=0.99),
) -> ModelPerformanceResponse:
    try:
        return state.evaluation_service.get_performance(model_id, threshold=threshold)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/patients", response_model=PatientListResponse, tags=["Patients"])
def list_patients(
    cohort: Literal["test", "val", "train", "all"] = Query("test"),
    search: str = Query(""),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> PatientListResponse:
    total, patients = state.patient_service.list_patients(
        cohort=cohort,
        search=search,
        limit=limit,
        offset=offset,
    )
    return PatientListResponse(
        cohort=cohort,
        total=total,
        limit=limit,
        offset=offset,
        cohort_counts=state.patient_service.get_cohort_counts(),
        patients=patients,
    )


@app.get(
    "/api/patients/{patient_id}",
    response_model=PatientDetailResponse,
    tags=["Patients"],
)
def get_patient_detail(patient_id: str) -> PatientDetailResponse:
    rec = state.patient_service.get_record(patient_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Patient not found: {patient_id}")

    try:
        original_count, retained_count = state.dicom_service.get_slice_counts(
            rec.patient_id, rec.dicom_dir
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PatientDetailResponse(
        patient_id=rec.patient_id,
        study_instance_uid=rec.study_instance_uid,
        cohort=rec.cohort,
        clinical_age=rec.clinical_age,
        mri_sequence=MRI_SEQUENCE,
        original_slice_count=original_count,
        retained_slice_count=retained_count,
        ground_truth=rec.ground_truth,
    )


@app.get(
    "/api/patients/{patient_id}/slices/{slice_index}",
    tags=["DICOM Slices"],
    responses={200: {"content": {"image/png": {}}}},
)
def get_patient_slice_image(
    patient_id: str,
    slice_index: int,
    mode: Literal["original", "preprocessed"] = Query("original"),
) -> Response:
    rec = state.patient_service.get_record(patient_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Patient not found: {patient_id}")

    try:
        png_bytes = state.dicom_service.get_slice_png(
            rec.patient_id,
            rec.dicom_dir,
            slice_index=slice_index,
            mode=mode,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/api/inference", response_model=InferenceResponse, tags=["Inference"])
def run_inference(payload: InferenceRequest) -> InferenceResponse:
    rec = state.patient_service.get_record(payload.patient_id)
    if rec is None:
        raise HTTPException(
            status_code=404, detail=f"Patient not found: {payload.patient_id}"
        )

    model_id = payload.model_id or DEFAULT_MODEL_ID
    if state.model_registry.get_meta(model_id) is None:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    try:
        return state.model_registry.run_inference(
            patient=rec,
            model_id=model_id,
            threshold=payload.threshold,
            age_override=payload.age,
            dicom_service=state.dicom_service,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
