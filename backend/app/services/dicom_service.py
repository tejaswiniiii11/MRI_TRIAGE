from collections import OrderedDict
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import threading
import numpy as np
from PIL import Image

from app.config import CodeConfig
from src.preprocess import load_patient_dicom_slices, preprocess_slice


@dataclass
class CachedPatientSlices:
    original_slice_count: int
    retained_slice_count: int
    retained_arrays: list[np.ndarray]
    png_cache: dict[tuple[int, str], bytes] = field(default_factory=dict)


def _render_original_png(pixel_array: np.ndarray) -> bytes:
    """Renders a raw DICOM pixel array with robust 1st-99.5th percentile windowing."""
    img = pixel_array.astype(np.float32)
    non_zero = img[img > 0]
    if len(non_zero) > 0:
        p1, p995 = np.percentile(non_zero, (1.0, 99.5))
        img = np.clip(img, p1, p995)

    img_min = float(img.min())
    img_max = float(img.max())
    if img_max > img_min:
        img_norm = ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
    else:
        img_norm = np.zeros_like(img, dtype=np.uint8)

    pil_img = Image.fromarray(img_norm, mode="L")
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def _render_preprocessed_png(pixel_array: np.ndarray) -> bytes:
    """Renders the exact 224x224 RGB preprocessed slice fed into the frozen vision backbone."""
    pil_img = preprocess_slice(pixel_array, target_size=CodeConfig.IMAGE_SIZE)
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


class DicomService:
    """Thread-safe LRU-cached DICOM slice loader and PNG renderer."""

    def __init__(self, max_cached_patients: int = 16) -> None:
        self._max_cached_patients = max_cached_patients
        self._cache: OrderedDict[str, CachedPatientSlices] = OrderedDict()
        self._lock = threading.Lock()

    def _load_patient_entry(self, patient_id: str, dicom_dir: Path) -> CachedPatientSlices:
        with self._lock:
            existing = self._cache.get(patient_id)
            if existing is not None:
                self._cache.move_to_end(patient_id)
                return existing

        if not dicom_dir.exists():
            raise FileNotFoundError(f"DICOM directory not found for patient {patient_id}: {dicom_dir}")

        slices = load_patient_dicom_slices(str(dicom_dir))
        if not slices:
            raise ValueError(f"No readable DICOM slices found for patient {patient_id}")

        original_count = len(slices)
        retained_arrays: list[np.ndarray] = []

        # Match CODE/src/preprocess.py brain tissue coverage filter (>5%)
        for ds in slices:
            arr = ds.pixel_array
            max_val = float(arr.max())
            if max_val > 0:
                brain_ratio = float(np.mean(arr > (max_val * 0.1)))
            else:
                brain_ratio = 0.0
            if brain_ratio < CodeConfig.MIN_BRAIN_COVERAGE_RATIO:
                continue
            retained_arrays.append(arr)

        if not retained_arrays:
            retained_arrays = [ds.pixel_array for ds in slices]

        entry = CachedPatientSlices(
            original_slice_count=original_count,
            retained_slice_count=len(retained_arrays),
            retained_arrays=retained_arrays,
        )

        with self._lock:
            self._cache[patient_id] = entry
            self._cache.move_to_end(patient_id)
            while len(self._cache) > self._max_cached_patients:
                self._cache.popitem(last=False)

        return entry

    def get_slice_counts(self, patient_id: str, dicom_dir: Path) -> tuple[int, int]:
        entry = self._load_patient_entry(patient_id, dicom_dir)
        return entry.original_slice_count, entry.retained_slice_count

    def get_slice_png(
        self,
        patient_id: str,
        dicom_dir: Path,
        slice_index: int,
        mode: str = "original",
    ) -> bytes:
        if mode not in ("original", "preprocessed"):
            raise ValueError(f"Unsupported slice render mode: {mode}")

        entry = self._load_patient_entry(patient_id, dicom_dir)
        if slice_index < 0 or slice_index >= entry.retained_slice_count:
            raise IndexError(
                f"Slice index {slice_index} out of bounds [0, {entry.retained_slice_count - 1}]"
            )

        cache_key = (slice_index, mode)
        with self._lock:
            cached_png = entry.png_cache.get(cache_key)
        if cached_png is not None:
            return cached_png

        arr = entry.retained_arrays[slice_index]
        png_bytes = (
            _render_original_png(arr)
            if mode == "original"
            else _render_preprocessed_png(arr)
        )

        with self._lock:
            entry.png_cache[cache_key] = png_bytes
        return png_bytes
