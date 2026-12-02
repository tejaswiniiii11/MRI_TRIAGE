# MRI TRIAGE: Automated Brain MRI Triage System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.3](https://img.shields.io/badge/pytorch-2.3-EE4C2C.svg)](https://pytorch.org/)
[![Encoder DINOv2](https://img.shields.io/badge/encoder-DINOv2--Base-green.svg)](https://github.com/facebookresearch/dinov2)
[![Docker Ready](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)

An end-to-end, deep-learning-based triage pipeline for **Coronal T2-FLAIR Brain MRI** studies. The system performs patient-level binary classification into **Normal** vs. **Abnormal**, designed for emergency radiological prioritization.

---

## 📌 Architecture & Methodology

The triage system utilizes a modern foundation model approach combining self-supervised visual representations with position-aware attention aggregation:

```
Raw DICOM Series (17-33 slices)
            │
            ▼
[Preprocess: Sorting, Brain Coverage Filter (>5%), 
 Robust Normalization, 224x224 Aspect-Preserved Resize]
            │
            ▼
[Frozen DINOv2-Base Backbone (vit_base_patch14_dinov2)] ──► Slice Embeddings (N x 768)
            │
            ▼
[Relative Slice Positional Encoding (0.0 -> 1.0)]
            │
            ▼
[Position-Aware Multi-Head Attention Pooling] ──► Unified Patient Representation (768-D)
            │
            ▼
[Classification Head (with / without Normalized Patient Age)] ──► Normal vs Abnormal (+ Attention Heatmaps)
```

### Key Highlights
- **Frozen Foundation Model**: Employs `dinov2_vitb14.lvd142m` (768-D) without destructive fine-tuning, preventing overfitting on small medical cohorts.
- **Variable Slice Count Handling**: Dynamically processes variable clinical acquisitions (typically 17 to 33 slices per patient) using attention masking.
- **Position-Aware Aggregation**: Incorporates normalized slice positions along the patient's anatomical axis ($p_i \in [0.0, 1.0]$) to capture spatial slice context.
- **Dual Clinical Ablations**:
  - **Ablation 1 (Age-Aware)**: Integrates standardized patient age into the downstream classification head (`bridge.xlsx`).
  - **Ablation 2 (Age-Independent)**: Pure imaging evaluation with weighted cross-entropy loss (`bridge_modified.xlsx`).

---

## 🏆 Model Checkpoints & Performance

Pre-trained model checkpoint weights are provided in `CODE/checkpoints/` for **v3** (promoted champion from slice-aggregation & CNN-baseline ablations), **v2** (>750 training images, rest validation, `datasets/test_data_mri1` external test cohort), and **v1** (70/15/15 split):

### 🥇 v3 Promoted Best Model (DINOv2-Base + Attention Pooling, Age-Independent)

| Model Checkpoint | Description | Val ROC-AUC | Val Acc | Test ROC-AUC (`test_data_mri1`) | Test Accuracy | Test Bal. Acc | Test Sensitivity | Test Specificity | Test F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`best_module1_age_independent_v3.pt`** | **DINOv2-Base + Attention Pooling (imaging only, promoted v3)** | **0.9269** | **85.0%** | **0.9496** | **89.2%** | **89.5%** | **88.0%** | **90.9%** | **0.9041** |

### 🧪 Slice Aggregation & CNN Baseline Ablations (`age_independent`, v2/v3 Split)

| Backbone | Slice Aggregation | Val ROC-AUC | Val Acc | Test ROC-AUC (`test_data_mri1`) | Test Acc | Test Bal. Acc | Test Sens | Test Spec | Test F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DINOv2-Base (768-D)** | **Attention Pooling (`v3`)** | **0.9269** | **85.0%** | **0.9496** | **89.2%** | **89.5%** | 88.0% | **90.9%** | **0.9041** |
| DINOv2-Base (768-D) | Position-Aware Attention (`v2`) | 0.9208 | 84.0% | 0.9336 | 84.6% | 83.3% | **92.0%** | 74.5% | 0.8734 |
| DINOv2-Base (768-D) | Mean Pooling | 0.9105 | 62.0% | 0.9350 | 70.0% | 74.0% | 48.0% | 100.0% | 0.6486 |
| DINOv2-Base (768-D) | Max Pooling | 0.8350 | 73.0% | 0.8776 | 83.1% | 83.4% | 81.3% | 85.5% | 0.8472 |
| ResNet-18 (512-D) | Position-Aware Attention | 0.8768 | 81.0% | 0.9258 | 81.5% | 82.3% | 77.3% | 87.3% | 0.8286 |
| ResNet-18 (512-D) | Attention Pooling | 0.8621 | 73.0% | 0.9198 | 83.1% | 83.6% | 80.0% | 87.3% | 0.8451 |
| ResNet-18 (512-D) | Mean Pooling | 0.8810 | 73.0% | 0.9307 | 76.2% | 78.4% | 64.0% | 92.7% | 0.7559 |
| ResNet-18 (512-D) | Max Pooling | 0.8325 | 67.0% | 0.8890 | 79.2% | 81.0% | 69.3% | 92.7% | 0.7939 |

### 🌟 v2 Models (Trained on >750 Images, Evaluated on New Test Cohort)

| Model Checkpoint | Description | Val ROC-AUC | Val Acc | Test ROC-AUC (`test_data_mri1`) | Test Accuracy | Test Sensitivity | Test Specificity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `best_module1_age_aware_v2.pt` | Position-aware pooling + normalized age feature | **0.9037** | **83.0%** | **0.9045** | **82.3%** | **78.7%** | **87.3%** |
| `best_module1_age_independent_v2.pt` | Position-aware pooling on imaging features only | **0.9208** | **84.0%** | **0.9336** | **84.6%** | **92.0%** | **74.5%** |

### 📌 v1 Baseline Models

| Model Checkpoint | Description | Val ROC-AUC | Val Accuracy | Val Sensitivity | Val Specificity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `best_module1_age_aware.pt` | Position-aware pooling + normalized age feature (v1 split) | **0.8566** | **76.0%** | **77.9%** | **73.8%** |
| `best_module1_age_independent.pt` | Position-aware pooling on imaging features only (v1 split) | **0.8711** | **70.3%** | **52.7%** | **94.4%** |

---

## 📁 Repository Structure

```
MRI_TRIAGE/
├── CODE/
│   ├── checkpoints/                     # Saved PyTorch model checkpoint bundles (.pt)
│   │   ├── best_module1_age_aware_v2.pt        # v2 Age-Aware Checkpoint (>750 train)
│   │   ├── best_module1_age_independent_v2.pt  # v2 Age-Independent Checkpoint (>750 train)
│   │   ├── best_module1_age_aware.pt           # v1 Baseline Checkpoint
│   │   └── best_module1_age_independent.pt     # v1 Baseline Checkpoint
│   ├── src/                             # Core Python package
│   │   ├── config.py                    # Global configurations & paths
│   │   ├── dataset.py                   # PyTorch dataset, v1/v2 splits & collate functions
│   │   ├── evaluate.py                  # Evaluation metrics (ROC-AUC, Sens, Spec, Conf Matrix)
│   │   ├── inference.py                 # Single-study end-to-end inference engine
│   │   ├── models.py                    # Attention pooling & classification heads
│   │   ├── preprocess.py                # DICOM parsing & DINOv2 feature caching
│   │   ├── train.py                     # Training loop with early stopping & v1/v2 support
│   │   ├── utils.py                     # Seeding and logging utilities
│   │   └── verify_dataset.py            # Cohort integrity & DICOM validator
│   ├── run_module1_inference.py         # Quick demo script for inference
│   ├── Dockerfile                       # Container definition
│   ├── docker-compose.yml               # Container orchestrator
│   └── requirements.txt                 # Python dependencies
├── datasets/                            # Local datasets folder (git-ignored)
│   ├── BrainGen_deidentified/           # DICOM patient folders (856 patients)
│   └── test_data_mri1/                  # Test set patient studies (130 patients)
├── doc/                                 # Documentation & specifications
│   ├── module1_technical_details.md     # Detailed pipeline and ablation specifications
│   ├── Brain_MRI_Module1_Dataset_and_Modeling_Guide.pdf
│   ├── POSSIBLE_METHODOLOGY_WE_MAY_FOLLOW.pdf
│   └── proj_exp.pdf
├── bridge.xlsx                          # Clinical ground truth & labels (Ablation 1)
├── bridge_modified.xlsx                 # Re-annotated clinical ground truth (Ablation 2)
├── test_groundtruth.xlsx                # Ground truth for test_data_mri1 cohort (130 patients)
├── .gitignore                           # Repository ignore rules
└── README.md                            # Main project overview
```

---

## ⚡ Quick Start

### 1. Environment Setup

```bash
cd CODE
python -m venv venv

# On Linux/macOS:
source venv/bin/activate
# On Windows:
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run Inference on a Patient Study

Use the trained checkpoint to predict directly from a raw DICOM folder:

```bash
cd CODE
python run_module1_inference.py
```

Or via Python code:
```python
from src.inference import Module1InferenceEngine

# Load promoted v3 checkpoint (DINOv2 + Attention Pooling, Age-Independent)
engine = Module1InferenceEngine("checkpoints/best_module1_age_independent_v3.pt")

# Run prediction directly on raw DICOM series
result = engine.predict_from_dicom_folder("../datasets/BrainGen_deidentified/995030-000259")

print("Prediction:", result["prediction"])
print("Abnormality Probability:", result["abnormality_probability"])
print("Confidence:", result["confidence"])
```

### 3. Verification, Training & Ablations

To verify cohort data integrity:
```bash
python -m src.verify_dataset
```

To extract and cache backbone embeddings (`dinov2` or `resnet18`):
```bash
python -m src.preprocess --backbone dinov2 --batch_size 16
python -m src.preprocess --backbone resnet18 --batch_size 16
```

To train from scratch (v3 default: DINOv2 + Attention Pooling, Age-Independent):
```bash
# Best v3 Model (DINOv2 + Attention Pooling, Age-Independent)
python -m src.train --ablation age_independent --version v3 --backbone dinov2 --pooling attention --epochs 50 --lr 1e-3

# Slice Aggregation & CNN Baseline Ablations
python -m src.train --ablation age_independent --version v2 --backbone dinov2 --pooling max
python -m src.train --ablation age_independent --version v2 --backbone resnet18 --pooling position_attention
```

To evaluate trained models or regenerate the full ablation comparison table:
```bash
python -m src.evaluate --ablation age_independent --version v3
python -m src.ablation_report
```

---

## 🐳 Docker Support

To run everything in an isolated container environment:

```bash
cd CODE
docker-compose build
docker-compose run --rm brain-mri-module1 python run_module1_inference.py
```

---

## 📄 License & Attribution

Designed and developed for clinical brain MRI abnormality triage and radiological emergency prioritization.
