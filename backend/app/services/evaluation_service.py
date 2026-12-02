from dataclasses import dataclass
from pathlib import Path
import threading
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from app.schemas import (
    ClassificationMetrics,
    ConfusionMatrixData,
    ModelPerformanceResponse,
    RocCurveData,
    RocOperatingPoint,
)
from app.services.model_registry import ModelRegistry
from app.services.patient_service import PatientService


@dataclass
class CachedCohortEvaluation:
    y_true: np.ndarray
    y_probs: np.ndarray
    fpr: list[float]
    tpr: list[float]
    roc_thresholds: list[float]
    auc: float


class EvaluationService:
    """Computes and caches external test cohort (130 patients) ROC & threshold metrics."""

    COHORT_NAME = "External Test Cohort (test_data_mri1 — 130 patients)"

    def __init__(
        self,
        model_registry: ModelRegistry,
        patient_service: PatientService,
    ) -> None:
        self._model_registry = model_registry
        self._patient_service = patient_service
        self._cache: dict[str, CachedCohortEvaluation] = {}
        self._lock = threading.Lock()

    def _get_or_compute_eval(self, model_id: str) -> CachedCohortEvaluation:
        with self._lock:
            cached = self._cache.get(model_id)
            if cached is not None:
                return cached

        engine = self._model_registry.get_engine(model_id)
        test_records = self._patient_service.get_test_records()

        y_true_list: list[int] = []
        y_prob_list: list[float] = []

        for rec in test_records:
            emb_path = Path(engine.embeddings_dir) / f"{rec.patient_id}.pt"
            data = torch.load(str(emb_path), map_location=engine.device, weights_only=False)
            embeddings = data["embeddings"]
            positions = data["positions"]

            if embeddings.ndim == 2:
                embeddings = embeddings.unsqueeze(0)
            if positions.ndim == 1:
                positions = positions.unsqueeze(0)

            embeddings = embeddings.to(engine.device)
            positions = positions.to(engine.device)
            mask = torch.ones(embeddings.shape[:2], dtype=torch.bool, device=engine.device)

            age_tensor = None
            if engine.is_age_aware:
                norm_age = (float(rec.clinical_age) - engine.age_mean) / engine.age_std
                age_tensor = torch.tensor([norm_age], dtype=torch.float32, device=engine.device)

            with torch.no_grad():
                logits, _ = engine.model(embeddings, positions, mask=mask, age=age_tensor)
                prob = float(torch.sigmoid(logits).item())

            gt_label = (
                rec.ground_truth.classification_age_aware
                if engine.is_age_aware
                else rec.ground_truth.classification_age_independent
            )
            y_true_list.append(1 if gt_label == "ABNORMAL" else 0)
            y_prob_list.append(prob)

        y_true = np.array(y_true_list, dtype=np.int64)
        y_probs = np.array(y_prob_list, dtype=np.float64)

        fpr_arr, tpr_arr, thresh_arr = roc_curve(y_true, y_probs)
        auc_val = float(roc_auc_score(y_true, y_probs))

        # Replace inf / nan thresholds so JSON serialization is strictly compliant
        clean_thresholds = []
        for t in thresh_arr:
            if np.isinf(t) or np.isnan(t):
                clean_thresholds.append(1.0)
            else:
                clean_thresholds.append(round(float(np.clip(t, 0.0, 1.0)), 6))

        result = CachedCohortEvaluation(
            y_true=y_true,
            y_probs=y_probs,
            fpr=[round(float(v), 6) for v in fpr_arr],
            tpr=[round(float(v), 6) for v in tpr_arr],
            roc_thresholds=clean_thresholds,
            auc=round(auc_val, 4),
        )

        with self._lock:
            self._cache[model_id] = result
        return result

    def _compute_metrics_at_threshold(
        self, eval_data: CachedCohortEvaluation, threshold: float
    ) -> tuple[ClassificationMetrics, ConfusionMatrixData, RocOperatingPoint]:
        y_true = eval_data.y_true
        y_pred = (eval_data.y_probs >= threshold).astype(np.int64)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(x) for x in cm.ravel())

        acc = float(accuracy_score(y_true, y_pred)) * 100.0
        bal_acc = float(balanced_accuracy_score(y_true, y_pred)) * 100.0
        sens = float(recall_score(y_true, y_pred, zero_division=0)) * 100.0
        spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
        prec = float(precision_score(y_true, y_pred, zero_division=0)) * 100.0
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        op_fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        op_tpr = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        metrics = ClassificationMetrics(
            roc_auc=eval_data.auc,
            accuracy=round(acc, 2),
            balanced_accuracy=round(bal_acc, 2),
            sensitivity=round(sens, 2),
            specificity=round(spec, 2),
            precision=round(prec, 2),
            f1_score=round(f1, 4),
        )

        cm_data = ConfusionMatrixData(
            tp=tp,
            tn=tn,
            fp=fp,
            fn=fn,
            total=tp + tn + fp + fn,
            matrix=[[tn, fp], [fn, tp]],
        )

        op_point = RocOperatingPoint(
            threshold=round(float(threshold), 4),
            fpr=round(float(op_fpr), 4),
            tpr=round(float(op_tpr), 4),
        )

        return metrics, cm_data, op_point

    def get_default_metrics(self, model_id: str) -> ClassificationMetrics:
        eval_data = self._get_or_compute_eval(model_id)
        metrics, _, _ = self._compute_metrics_at_threshold(eval_data, threshold=0.50)
        return metrics

    def get_performance(
        self, model_id: str, threshold: float = 0.50
    ) -> ModelPerformanceResponse:
        meta = self._model_registry.get_meta(model_id)
        if meta is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        eval_data = self._get_or_compute_eval(model_id)
        metrics, cm_data, op_point = self._compute_metrics_at_threshold(
            eval_data, threshold=threshold
        )

        return ModelPerformanceResponse(
            model_id=meta.id,
            model_name=meta.name,
            formulation=meta.details.formulation,
            cohort_name=self.COHORT_NAME,
            cohort_size=len(eval_data.y_true),
            threshold=round(float(threshold), 4),
            metrics=metrics,
            confusion_matrix=cm_data,
            roc_curve=RocCurveData(
                fpr=eval_data.fpr,
                tpr=eval_data.tpr,
                thresholds=eval_data.roc_thresholds,
                auc=eval_data.auc,
                operating_point=op_point,
            ),
        )
