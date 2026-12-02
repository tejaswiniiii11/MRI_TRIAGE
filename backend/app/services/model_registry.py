from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Optional
import torch

from app.config import (
    CURATED_MODELS,
    CURATED_MODEL_MAP,
    CodeConfig,
    DISCLAIMER_TEXT,
    MRI_SEQUENCE,
    PREPROCESSING_SUMMARY,
    get_backbone_display,
    get_pooling_display,
    pooling_supports_attention,
)
from app.schemas import (
    GroundTruthInfo,
    InferenceResponse,
    ModelDetailsInfo,
    SliceAttentionItem,
    TriageRecommendation,
)
from app.services.dicom_service import DicomService
from app.services.patient_service import PatientRecord
from src.inference import Module1InferenceEngine


@dataclass
class ModelMeta:
    id: str
    name: str
    short_name: str
    group: str
    is_default: bool
    checkpoint_path: Path
    details: ModelDetailsInfo


class ModelRegistry:
    """Manages curated Module 1 checkpoints, lazy-loaded inference engines, and predictions."""

    def __init__(self) -> None:
        self._meta_map: dict[str, ModelMeta] = {}
        self._ordered_ids: list[str] = []
        self._engines: dict[str, Module1InferenceEngine] = {}
        self._lock = threading.Lock()
        self._discover_models()

    def _discover_models(self) -> None:
        ckpt_dir = Path(CodeConfig.CHECKPOINTS_DIR)
        for cfg in CURATED_MODELS:
            ckpt_path = ckpt_dir / cfg["checkpoint_filename"]
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Required curated checkpoint missing: {ckpt_path}"
                )

            bundle = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            backbone = str(bundle.get("backbone", "dinov2"))
            pooling = str(bundle.get("pooling", "position_attention"))
            is_age_aware = bool(bundle.get("is_age_aware", False))
            backbone_cfg = CodeConfig.get_backbone_config(backbone)
            emb_dim = int(bundle.get("embedding_dim", backbone_cfg["embedding_dim"]))
            version = str(bundle.get("version", "v2"))
            epoch = int(bundle.get("epoch", -1))

            details = ModelDetailsInfo(
                backbone=backbone,
                backbone_display=get_backbone_display(backbone),
                embedding_dim=emb_dim,
                pooling=pooling,
                pooling_display=get_pooling_display(pooling),
                formulation="Age-Aware" if is_age_aware else "Age-Independent",
                is_age_aware=is_age_aware,
                supports_attention=pooling_supports_attention(pooling),
                checkpoint_filename=cfg["checkpoint_filename"],
                version=version,
                epoch=epoch,
                preprocessing_summary=PREPROCESSING_SUMMARY,
            )

            meta = ModelMeta(
                id=cfg["id"],
                name=cfg["name"],
                short_name=cfg["short_name"],
                group=cfg["group"],
                is_default=bool(cfg["is_default"]),
                checkpoint_path=ckpt_path,
                details=details,
            )
            self._meta_map[meta.id] = meta
            self._ordered_ids.append(meta.id)

    @property
    def total_models(self) -> int:
        return len(self._ordered_ids)

    def list_model_metas(self) -> list[ModelMeta]:
        return [self._meta_map[mid] for mid in self._ordered_ids]

    def get_meta(self, model_id: str) -> Optional[ModelMeta]:
        return self._meta_map.get(model_id)

    def get_engine(self, model_id: str) -> Module1InferenceEngine:
        if model_id not in self._meta_map:
            raise KeyError(f"Unknown model_id: {model_id}")

        with self._lock:
            engine = self._engines.get(model_id)
            if engine is not None:
                return engine

        meta = self._meta_map[model_id]
        loaded = Module1InferenceEngine(str(meta.checkpoint_path), device=CodeConfig.DEVICE)

        with self._lock:
            # Double-check in case another thread loaded concurrently
            if model_id not in self._engines:
                self._engines[model_id] = loaded
            return self._engines[model_id]

    def run_inference(
        self,
        patient: PatientRecord,
        model_id: str,
        threshold: float,
        age_override: Optional[int],
        dicom_service: DicomService,
    ) -> InferenceResponse:
        meta = self.get_meta(model_id)
        if meta is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        engine = self.get_engine(model_id)

        emb_path = Path(engine.embeddings_dir) / f"{patient.patient_id}.pt"
        if not emb_path.exists():
            raise FileNotFoundError(
                f"Precomputed embedding not found for patient {patient.patient_id} at {emb_path}"
            )

        data = torch.load(str(emb_path), map_location=engine.device, weights_only=False)
        embeddings = data["embeddings"]
        positions = data["positions"]

        if engine.is_age_aware:
            age_used: Optional[int] = int(age_override) if age_override is not None else int(patient.clinical_age)
        else:
            age_used = None

        raw_res = engine.predict_from_embeddings(
            embeddings,
            positions,
            age=age_used,
            threshold=threshold,
        )

        original_count, retained_count = dicom_service.get_slice_counts(
            patient.patient_id, patient.dicom_dir
        )

        supports_attention = meta.details.supports_attention
        breakdown = raw_res.get("slice_attention_breakdown", [])
        pos_list = positions.squeeze(0).cpu().numpy().tolist() if positions.ndim > 1 else positions.cpu().numpy().tolist()

        slices: list[SliceAttentionItem] = []
        top_contributing: list[SliceAttentionItem] = []

        if supports_attention and breakdown:
            ranked = sorted(breakdown, key=lambda x: x["attention_weight"], reverse=True)
            top_ranks = {item["slice_index"]: rank + 1 for rank, item in enumerate(ranked[:3])}

            for item in breakdown:
                idx = int(item["slice_index"])
                rank = top_ranks.get(idx)
                slices.append(
                    SliceAttentionItem(
                        slice_index=idx,
                        slice_number=idx + 1,
                        relative_position=float(item["relative_position"]),
                        attention_weight=float(item["attention_weight"]),
                        attention_percentage=float(item["attention_percentage"]),
                        is_top_contributing=rank is not None,
                        top_rank=rank,
                    )
                )

            slice_by_idx = {s.slice_index: s for s in slices}
            for item in ranked[:3]:
                top_contributing.append(slice_by_idx[int(item["slice_index"])])
        else:
            for idx, pos_val in enumerate(pos_list):
                slices.append(
                    SliceAttentionItem(
                        slice_index=idx,
                        slice_number=idx + 1,
                        relative_position=round(float(pos_val), 3),
                        attention_weight=None,
                        attention_percentage=None,
                        is_top_contributing=False,
                        top_rank=None,
                    )
                )

        prediction = raw_res["prediction"]
        prob = round(float(raw_res["abnormality_probability"]), 6)
        confidence = round(float(raw_res["confidence"]), 6)

        if prediction == "ABNORMAL":
            triage = TriageRecommendation(
                level="urgent",
                label="Prioritised / Urgent Review",
                description=(
                    "Elevated abnormality signal detected by AI triage. Recommend prioritised "
                    "placement on the radiologist review worklist."
                ),
            )
        else:
            triage = TriageRecommendation(
                level="routine",
                label="Routine Review",
                description=(
                    "Abnormality probability is below the triage threshold. Recommend standard "
                    "routine radiology worklist review."
                ),
            )

        active_gt_label = (
            patient.ground_truth.classification_age_aware
            if engine.is_age_aware
            else patient.ground_truth.classification_age_independent
        )
        gt = GroundTruthInfo(
            classification=active_gt_label,
            classification_age_aware=patient.ground_truth.classification_age_aware,
            classification_age_independent=patient.ground_truth.classification_age_independent,
            diagnosis=patient.ground_truth.diagnosis,
            significance=patient.ground_truth.significance,
        )

        return InferenceResponse(
            patient_id=patient.patient_id,
            study_instance_uid=patient.study_instance_uid,
            cohort=patient.cohort,
            mri_sequence=MRI_SEQUENCE,
            model_id=meta.id,
            model_name=meta.name,
            model_details=meta.details,
            prediction=prediction,
            abnormality_probability=prob,
            confidence=confidence,
            threshold=round(float(threshold), 4),
            triage_recommendation=triage,
            is_age_aware=engine.is_age_aware,
            age_used=age_used,
            clinical_age=patient.clinical_age,
            original_slice_count=original_count,
            retained_slice_count=retained_count,
            supports_attention=supports_attention,
            slices=slices,
            top_contributing_slices=top_contributing,
            ground_truth=gt,
            is_concordant_with_ground_truth=(prediction == active_gt_label),
            disclaimer=DISCLAIMER_TEXT,
        )
