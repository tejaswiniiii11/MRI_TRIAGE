# Neuro Triage — Module 1 REST API Reference

FastAPI inference, evaluation, and DICOM slice visualization backend for **Module 1: General Abnormality Classification** on Coronal T2-FLAIR Brain MRI studies.

- **Base URL (Local Dev):** `http://127.0.0.1:8000`
- **Interactive OpenAPI / Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **CORS Allowed Origins:** `http://localhost:4200`, `http://127.0.0.1:4200`

---

## Quick Start

### Start the API Server
Run from the `backend/` directory:
```powershell
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Run the Automated Test Suite
Run from the `backend/` directory:
```powershell
cd backend
python -m pytest tests/test_api.py -v
```

---

## Endpoint Summary

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health, compute device, model count, and patient cohort counts |
| `GET` | `/api/models` | List all 9 curated v2/v3 models with architecture details and default (`0.50`) test metrics |
| `GET` | `/api/models/{model_id}/performance` | External test cohort (130 patients) ROC curve, confusion matrix, and threshold-dependent metrics |
| `GET` | `/api/patients` | Paginated, searchable patient list filtered by cohort (`test`, `val`, `train`, `all`) |
| `GET` | `/api/patients/{patient_id}` | Detailed patient metadata, DICOM original/retained slice counts, and ground-truth labels |
| `GET` | `/api/patients/{patient_id}/slices/{slice_index}` | Render a single retained MRI slice as PNG (`original` windowed DICOM or `preprocessed` 224×224 input) |
| `POST` | `/api/inference` | Run Module 1 patient-level inference with selectable model, threshold, and optional Age-Aware age override |

---

## Conventions & Data Types

- **Metrics Units:**
  - `roc_auc`, `f1_score`, `abnormality_probability`, `confidence`, `threshold`, `attention_weight`, and `relative_position` are unit-interval ratios (`0.0` to `1.0`).
  - `accuracy`, `balanced_accuracy`, `sensitivity`, `specificity`, `precision`, and `attention_percentage` are percentages (`0.0` to `100.0`).
- **Patient Age:** Always a whole-number integer (`int`) representing years. Used only by `Age-Aware` models (`is_age_aware: true`).
- **Slice Indexing:** `slice_index` is 0-based (`0 .. retained_slice_count - 1`) and aligns 1:1 with the cached embedding & attention weight array. `slice_number` in slice breakdown items is 1-based (`1 .. retained_slice_count`) for UI display (`Slice 14 / 27`).
- **Error Responses:** Standard FastAPI JSON error format:
  - `404 Not Found` / `400 Bad Request`: `{"detail": "<reason>"}`
  - `422 Unprocessable Entity`: Pydantic validation error array describing invalid query/path/body fields.

---

## Detailed Endpoint Specifications

### 1. `GET /api/health`

Returns server readiness, PyTorch compute device (`cuda` or `cpu`), curated model count, and patient cohort breakdown.

**Example Request**
```http
GET /api/health HTTP/1.1
```

**Response `200 OK`**
```json
{
  "status": "ok",
  "device": "cuda",
  "total_models": 9,
  "total_patients": 986,
  "cohort_counts": {
    "test": 130,
    "val": 100,
    "train": 756,
    "all": 986
  },
  "default_model_id": "dinov2_attn_v3"
}
```

---

### 2. `GET /api/models`

Lists all **9 curated v2/v3 Module 1 checkpoints** grouped by architecture (`Primary DINOv2 Models`, `DINOv2 Pooling Ablations`, `ResNet-18 Baselines`), including architecture metadata and external test cohort (`test_data_mri1`, 130 patients) benchmark metrics evaluated at the default `0.50` threshold.

**Available Model IDs**

| `id` | Checkpoint | Formulation | Attention Weights |
| :--- | :--- | :--- | :--- |
| `dinov2_attn_v3` *(default)* | `best_module1_age_independent_v3.pt` | Age-Independent | Yes (`attention`) |
| `dinov2_pos_attn_v2_age_ind` | `best_module1_age_independent_v2.pt` | Age-Independent | Yes (`position_attention`) |
| `dinov2_pos_attn_v2_age_aware` | `best_module1_age_aware_v2.pt` | Age-Aware | Yes (`position_attention`) |
| `dinov2_max_v2` | `best_module1_age_independent_v2_dinov2_max.pt` | Age-Independent | No (`max`) |
| `dinov2_mean_v2` | `best_module1_age_independent_v2_dinov2_mean.pt` | Age-Independent | No (`mean`) |
| `resnet18_pos_attn_v2` | `best_module1_age_independent_v2_resnet18_position_attention.pt` | Age-Independent | Yes (`position_attention`) |
| `resnet18_attn_v2` | `best_module1_age_independent_v2_resnet18_attention.pt` | Age-Independent | Yes (`attention`) |
| `resnet18_max_v2` | `best_module1_age_independent_v2_resnet18_max.pt` | Age-Independent | No (`max`) |
| `resnet18_mean_v2` | `best_module1_age_independent_v2_resnet18_mean.pt` | Age-Independent | No (`mean`) |

**Example Request**
```http
GET /api/models HTTP/1.1
```

**Response `200 OK`**
```json
{
  "default_model_id": "dinov2_attn_v3",
  "models": [
    {
      "id": "dinov2_attn_v3",
      "name": "DINOv2 + Attention Pooling (Age-Independent v3 — Best)",
      "short_name": "DINOv2 · Attention (v3)",
      "group": "Primary DINOv2 Models",
      "is_default": true,
      "details": {
        "backbone": "dinov2",
        "backbone_display": "Frozen DINOv2-Base (ViT-B/14)",
        "embedding_dim": 768,
        "pooling": "attention",
        "pooling_display": "Standard Attention Pooling",
        "formulation": "Age-Independent",
        "is_age_aware": false,
        "supports_attention": true,
        "checkpoint_filename": "best_module1_age_independent_v3.pt",
        "version": "v3",
        "epoch": 5,
        "preprocessing_summary": "3D physical slice ordering (ImageOrientationPatient/ImagePositionPatient normal projection) with pre-filter [0, 1] physical position normalization, slice intensity normalization (1st-99th percentile z-score), >5% brain tissue coverage filtering, and aspect-ratio preserved resize & zero-padding to 224x224 RGB."
      },
      "metrics_at_default": {
        "roc_auc": 0.9496,
        "accuracy": 89.23,
        "balanced_accuracy": 89.45,
        "sensitivity": 88.0,
        "specificity": 90.91,
        "precision": 92.96,
        "f1_score": 0.9041
      }
    }
  ],
  "disclaimer": "This system is intended for AI-assisted MRI triage and worklist prioritisation. It does not provide an autonomous radiological diagnosis."
}
```

---

### 3. `GET /api/models/{model_id}/performance`

Computes external test cohort (`130` unseen patients) evaluation metrics, confusion matrix (`TP`, `TN`, `FP`, `FN`), and full ROC curve with the live operating point corresponding to `threshold`.

**Path Parameters**
- `model_id` (`string`, required): One of the 9 curated model IDs.

**Query Parameters**
- `threshold` (`float`, optional, default `0.50`, range `0.01 .. 0.99`): Classification probability cutoff used to recompute confusion matrix & operating metrics.

**Example Request**
```http
GET /api/models/dinov2_pos_attn_v2_age_aware/performance?threshold=0.50 HTTP/1.1
```

**Response `200 OK`**
```json
{
  "model_id": "dinov2_pos_attn_v2_age_aware",
  "model_name": "DINOv2 + Position-Aware Attention (Age-Aware v2)",
  "formulation": "Age-Aware",
  "cohort_name": "External Test Cohort (test_data_mri1 — 130 patients)",
  "cohort_size": 130,
  "threshold": 0.5,
  "metrics": {
    "roc_auc": 0.9183,
    "accuracy": 82.31,
    "balanced_accuracy": 83.21,
    "sensitivity": 77.33,
    "specificity": 89.09,
    "precision": 90.62,
    "f1_score": 0.8345
  },
  "confusion_matrix": {
    "tp": 58,
    "tn": 49,
    "fp": 6,
    "fn": 17,
    "total": 130,
    "matrix": [
      [49, 6],
      [17, 58]
    ]
  },
  "roc_curve": {
    "fpr": [0.0, 0.0, 0.018182, 1.0],
    "tpr": [0.0, 0.013333, 0.253333, 1.0],
    "thresholds": [1.0, 0.994211, 0.961023, 0.002145],
    "auc": 0.9183,
    "operating_point": {
      "threshold": 0.5,
      "fpr": 0.1091,
      "tpr": 0.7733
    }
  }
}
```

**Error Responses**
- `404 Not Found`: Unknown `model_id`.
- `422 Unprocessable Entity`: `threshold` outside `[0.01, 0.99]`.

---

### 4. `GET /api/patients`

Returns a paginated, searchable list of patients filtered by evaluation cohort.

**Query Parameters**
- `cohort` (`"test" | "val" | "train" | "all"`, optional, default `"test"`):
  - `test`: 130 unseen external test patients (`datasets/test_data_mri1`)
  - `val`: 100 BrainGen validation patients
  - `train`: 756 BrainGen training patients
  - `all`: All 986 patients
- `search` (`string`, optional, default `""`): Case-insensitive substring filter matched against `patient_id` or `study_instance_uid`.
- `limit` (`integer`, optional, default `100`, range `1 .. 1000`): Page size.
- `offset` (`integer`, optional, default `0`, `>= 0`): Pagination offset.

**Example Request**
```http
GET /api/patients?cohort=test&search=996299-000085&limit=20&offset=0 HTTP/1.1
```

**Response `200 OK`**
```json
{
  "cohort": "test",
  "total": 1,
  "limit": 20,
  "offset": 0,
  "cohort_counts": {
    "test": 130,
    "val": 100,
    "train": 756,
    "all": 986
  },
  "patients": [
    {
      "patient_id": "996299-000085",
      "study_instance_uid": "1.2.826.0.1.3680043.10.474.2.996299.2.61141134590376041158314868",
      "cohort": "test",
      "clinical_age": 62,
      "mri_sequence": "Coronal T2-FLAIR"
    }
  ]
}
```

---

### 5. `GET /api/patients/{patient_id}`

Returns patient study metadata, original vs. retained DICOM slice counts (after the >5% brain coverage filter), and ground-truth metadata.

**Path Parameters**
- `patient_id` (`string`, required): Anonymous patient identifier (e.g., `996299-000085`).

**Example Request**
```http
GET /api/patients/996299-000085 HTTP/1.1
```

**Response `200 OK`**
```json
{
  "patient_id": "996299-000085",
  "study_instance_uid": "1.2.826.0.1.3680043.10.474.2.996299.2.61141134590376041158314868",
  "cohort": "test",
  "clinical_age": 62,
  "mri_sequence": "Coronal T2-FLAIR",
  "original_slice_count": 25,
  "retained_slice_count": 25,
  "ground_truth": {
    "classification": "ABNORMAL",
    "classification_age_aware": "ABNORMAL",
    "classification_age_independent": "ABNORMAL",
    "diagnosis": null,
    "significance": "clear"
  }
}
```

**Error Responses**
- `404 Not Found`: Unknown `patient_id` or missing DICOM folder.

---

### 6. `GET /api/patients/{patient_id}/slices/{slice_index}`

Renders and returns a single retained Coronal T2-FLAIR MRI slice as a lossless PNG image (`image/png`).

**Path Parameters**
- `patient_id` (`string`, required): Anonymous patient identifier.
- `slice_index` (`integer`, required): 0-based index within the patient's retained slices (`0 .. retained_slice_count - 1`).

**Query Parameters**
- `mode` (`"original" | "preprocessed"`, optional, default `"original"`):
  - `original`: Native-resolution DICOM slice with 1st–99.5th percentile intensity windowing.
  - `preprocessed`: Exact `224×224` RGB padded & z-score normalized tensor input consumed by the vision backbone.

**Example Request**
```http
GET /api/patients/996299-000085/slices/12?mode=original HTTP/1.1
```

**Response `200 OK`**
- **Content-Type:** `image/png`
- **Cache-Control:** `public, max-age=3600`
- **Body:** Binary PNG image bytes.

**Error Responses**
- `404 Not Found`: Unknown `patient_id` or `slice_index` out of bounds (`< 0` or `>= retained_slice_count`).
- `422 Unprocessable Entity`: Invalid `mode` value.

---

### 7. `POST /api/inference`

Runs patient-level Module 1 general abnormality inference using the requested model checkpoint, classification threshold, and optional whole-number age override (for Age-Aware models).

**Request Body (`application/json`)**
```json
{
  "patient_id": "996299-000085",
  "model_id": "dinov2_pos_attn_v2_age_aware",
  "threshold": 0.50,
  "age": 62
}
```

| Field | Type | Required | Default | Constraints / Notes |
| :--- | :--- | :--- | :--- | :--- |
| `patient_id` | `string` | Yes | — | Must exist in indexed cohorts |
| `model_id` | `string` | No | `"dinov2_attn_v3"` | Curated model ID; defaults to champion v3 |
| `threshold` | `float` | No | `0.50` | `0.01 <= threshold <= 0.99` |
| `age` | `integer` | No | Patient's `clinical_age` | Whole-number age (`1..120`). Applied only when `is_age_aware` is `true`; ignored (`age_used: null`) for Age-Independent models. |

**Response `200 OK`**
```json
{
  "patient_id": "996299-000085",
  "study_instance_uid": "1.2.826.0.1.3680043.10.474.2.996299.2.61141134590376041158314868",
  "cohort": "test",
  "mri_sequence": "Coronal T2-FLAIR",
  "model_id": "dinov2_pos_attn_v2_age_aware",
  "model_name": "DINOv2 + Position-Aware Attention (Age-Aware v2)",
  "model_details": {
    "backbone": "dinov2",
    "backbone_display": "Frozen DINOv2-Base (ViT-B/14)",
    "embedding_dim": 768,
    "pooling": "position_attention",
    "pooling_display": "Position-Aware Attention Pooling",
    "formulation": "Age-Aware",
    "is_age_aware": true,
    "supports_attention": true,
    "checkpoint_filename": "best_module1_age_aware_v2.pt",
    "version": "v2",
    "epoch": 6,
    "preprocessing_summary": "3D physical slice ordering (ImageOrientationPatient/ImagePositionPatient normal projection) with pre-filter [0, 1] physical position normalization, slice intensity normalization (1st-99th percentile z-score), >5% brain tissue coverage filtering, and aspect-ratio preserved resize & zero-padding to 224x224 RGB."
  },
  "prediction": "ABNORMAL",
  "abnormality_probability": 0.924135,
  "confidence": 0.924135,
  "threshold": 0.5,
  "triage_recommendation": {
    "level": "urgent",
    "label": "Prioritised / Urgent Review",
    "description": "Elevated abnormality signal detected by AI triage. Recommend prioritised placement on the radiologist review worklist."
  },
  "is_age_aware": true,
  "age_used": 62,
  "clinical_age": 62,
  "original_slice_count": 25,
  "retained_slice_count": 25,
  "supports_attention": true,
  "slices": [
    {
      "slice_index": 0,
      "slice_number": 1,
      "relative_position": 0.0,
      "attention_weight": 0.01241,
      "attention_percentage": 1.24,
      "is_top_contributing": false,
      "top_rank": null
    }
  ],
  "top_contributing_slices": [
    {
      "slice_index": 12,
      "slice_number": 13,
      "relative_position": 0.5,
      "attention_weight": 0.14821,
      "attention_percentage": 14.82,
      "is_top_contributing": true,
      "top_rank": 1
    }
  ],
  "ground_truth": {
    "classification": "ABNORMAL",
    "classification_age_aware": "ABNORMAL",
    "classification_age_independent": "ABNORMAL",
    "diagnosis": null,
    "significance": "clear"
  },
  "is_concordant_with_ground_truth": true,
  "disclaimer": "This system is intended for AI-assisted MRI triage and worklist prioritisation. It does not provide an autonomous radiological diagnosis."
}
```

**Notes on Pooling Modes**
- When `supports_attention` is `false` (`dinov2_max_v2`, `dinov2_mean_v2`, `resnet18_max_v2`, `resnet18_mean_v2`), `slices` still lists all retained slices with `slice_index`, `slice_number`, and `relative_position`, while `attention_weight` and `attention_percentage` are `null`, and `top_contributing_slices` is `[]`.

**Error Responses**
- `404 Not Found`: Unknown `patient_id` or `model_id`, or missing embedding/DICOM files.
- `422 Unprocessable Entity`: Invalid `threshold` or `age`.

---

## Frontend (Angular) Integration Notes

1. **Image Preloading & Slice Scrubbing:** Bind `[src]` directly to `/api/patients/${patientId}/slices/${sliceIndex}?mode=${mode}` (using Angular's `proxy.conf.json` forwarding `/api` to `http://127.0.0.1:8000`). Because responses include `Cache-Control: public, max-age=3600`, preloading `0 .. retained_slice_count - 1` into browser `Image()` objects makes slider scrubbing instantaneous.
2. **Age-Aware Field Visibility:** Render the Patient Age input **only** when `response.is_age_aware === true`, initializing the whole-number input to `response.clinical_age` when switching patients or models.
3. **Ground Truth Privacy:** Keep `response.ground_truth` hidden behind a UI `"Reveal Ground Truth"` toggle so radiologist/demo workflows remain unbiased until toggled.
