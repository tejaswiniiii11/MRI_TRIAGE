from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import pandas as pd

from app.config import CodeConfig, MRI_SEQUENCE
from app.schemas import GroundTruthInfo, PatientSummary
from src.dataset import create_patient_splits


@dataclass
class PatientRecord:
    patient_id: str
    study_instance_uid: str
    cohort: str  # "test" | "val" | "train"
    clinical_age: int
    dicom_dir: Path
    ground_truth: GroundTruthInfo


def _clean_optional_str(val) -> Optional[str]:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    return s if s and s.lower() != "nan" else None


class PatientService:
    """Indexes all 986 patients across test (130), val (100), and train (756) cohorts."""

    def __init__(self) -> None:
        self._records: dict[str, PatientRecord] = {}
        self._ordered_ids: list[str] = []
        self._cohort_counts: dict[str, int] = {"test": 0, "val": 0, "train": 0}
        self._load_index()

    def _load_index(self) -> None:
        train_df, val_df, test_df = create_patient_splits(
            CodeConfig.BRIDGE_MODIFIED_EXCEL,
            is_age_aware=False,
            seed=CodeConfig.SEED,
            version="v2",
        )

        # Load bridge.xlsx for Age-Aware classification labels & Diagnosis/Significance metadata
        bridge_aware_df = pd.read_excel(CodeConfig.BRIDGE_EXCEL)
        aware_lookup = {}
        for _, row in bridge_aware_df.iterrows():
            pid = str(row["ANON_PatientID"]).strip()
            aware_lookup[pid] = {
                "classification": str(row["Classification"]).upper().strip(),
                "diagnosis": _clean_optional_str(row.get("Diagnosis")),
                "significance": _clean_optional_str(row.get("Significance")),
            }

        test_dataset_dir = Path(CodeConfig.TEST_DATASET_DIR)
        braingen_dir = Path(CodeConfig.DATASET_DIR)

        split_pairs = [
            ("test", test_df, test_dataset_dir),
            ("val", val_df, braingen_dir),
            ("train", train_df, braingen_dir),
        ]

        records: dict[str, PatientRecord] = {}
        for cohort_name, df, base_dicom_dir in split_pairs:
            self._cohort_counts[cohort_name] = len(df)
            for _, row in df.iterrows():
                pid = str(row["ANON_PatientID"]).strip()
                study_uid = str(row["ANON_StudyInstanceUID"]).strip()
                age_val = int(round(float(row["Age"])))
                cls_age_ind = str(row["Classification"]).upper().strip()

                aware_meta = aware_lookup.get(pid)
                if aware_meta is not None:
                    cls_age_aware = aware_meta["classification"]
                    diagnosis = aware_meta["diagnosis"]
                    significance = aware_meta["significance"]
                else:
                    # External test cohort uses test_groundtruth.xlsx for both formulations
                    cls_age_aware = cls_age_ind
                    diagnosis = _clean_optional_str(row.get("Diagnosis"))
                    significance = _clean_optional_str(row.get("Significance"))

                gt = GroundTruthInfo(
                    classification=cls_age_ind,
                    classification_age_aware=cls_age_aware,
                    classification_age_independent=cls_age_ind,
                    diagnosis=diagnosis,
                    significance=significance,
                )

                records[pid] = PatientRecord(
                    patient_id=pid,
                    study_instance_uid=study_uid,
                    cohort=cohort_name,
                    clinical_age=age_val,
                    dicom_dir=base_dicom_dir / pid,
                    ground_truth=gt,
                )

        # Deterministic sort: cohort priority (test -> val -> train), then patient_id
        cohort_order = {"test": 0, "val": 1, "train": 2}
        self._records = records
        self._ordered_ids = sorted(
            records.keys(),
            key=lambda pid: (cohort_order[records[pid].cohort], pid),
        )

    @property
    def total_patients(self) -> int:
        return len(self._records)

    def get_cohort_counts(self) -> dict[str, int]:
        return {
            "test": self._cohort_counts["test"],
            "val": self._cohort_counts["val"],
            "train": self._cohort_counts["train"],
            "all": self.total_patients,
        }

    def get_record(self, patient_id: str) -> Optional[PatientRecord]:
        return self._records.get(patient_id)

    def get_test_records(self) -> list[PatientRecord]:
        return [
            self._records[pid]
            for pid in self._ordered_ids
            if self._records[pid].cohort == "test"
        ]

    def list_patients(
        self,
        cohort: str = "test",
        search: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[int, list[PatientSummary]]:
        query = search.strip().lower()
        filtered: list[PatientRecord] = []

        for pid in self._ordered_ids:
            rec = self._records[pid]
            if cohort != "all" and rec.cohort != cohort:
                continue
            if query:
                if (
                    query not in rec.patient_id.lower()
                    and query not in rec.study_instance_uid.lower()
                ):
                    continue
            filtered.append(rec)

        total = len(filtered)
        page = filtered[offset : offset + limit]
        summaries = [
            PatientSummary(
                patient_id=r.patient_id,
                study_instance_uid=r.study_instance_uid,
                cohort=r.cohort,
                clinical_age=r.clinical_age,
                mri_sequence=MRI_SEQUENCE,
            )
            for r in page
        ]
        return total, summaries
