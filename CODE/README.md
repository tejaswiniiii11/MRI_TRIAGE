# Automated Brain MRI Triage System - Module 1 (General Abnormality Detection)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.3](https://img.shields.io/badge/pytorch-2.3-EE4C2C.svg)](https://pytorch.org/)
[![DINOv2](https://img.shields.io/badge/encoder-DINOv2--Base-green.svg)](https://github.com/facebookresearch/dinov2)
[![Docker Support](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)

---

## 📌 Executive Overview

This repository contains the containerized implementation of **Module 1 (General Abnormality Detection)** for the **Automated Brain MRI Triage System**. 

The system analyzes **Coronal T2-FLAIR** brain MRI studies to perform patient-level binary classification into **Normal** vs **Abnormal**. It orders DICOM slices using 3D physical normal projection (`ImageOrientationPatient` + `ImagePositionPatient`), normalizes physical coordinates to `[0.0, 1.0]` prior to foreground filtering, and uses a frozen **DINOv2-Base** Vision Transformer (`dinov2_vitb14`) for 2D slice feature extraction combined with **Attention / Position-Aware Attention Pooling** to aggregate variable slice counts (17 to 33 slices) into a unified 768-D patient representation.

Two main clinical experiments (ablations) are supported:
1. **Ablation 1 (Age-Aware)**: Uses `bridge.xlsx` (400 Normal including 41 `non_significant` mild age-expected cases vs 456 Abnormal). Patient age is normalized and concatenated to the patient MRI embedding before the classification head.
2. **Ablation 2 (Age-Independent)**: Uses `bridge_modified.xlsx` (359 Normal vs 497 Abnormal, where all 41 `non_significant` cases are relabeled Abnormal). Uses image data only (no age feature), stratified patient-level splitting, and class-imbalance weighting.

### 🏆 Model Checkpoints & Benchmark Performance

#### 🥇 v3 Promoted Best Model (DINOv2-Base + Attention Pooling, Age-Independent)
- **Age-Independent v3** (`checkpoints/best_module1_age_independent_v3.pt`):
  - **Test ROC-AUC**: **0.9496** | **Test Accuracy**: **89.23%** | **Balanced Acc**: **89.45%**
  - **Sensitivity**: **88.00%** | **Specificity**: **90.91%** | **F1 Score**: **0.9041**
  - **Validation ROC-AUC**: **0.9269** | **Val Accuracy**: **85.00%**

#### 🧪 Slice Aggregation & ResNet-18 CNN Baseline Ablations (`age_independent`, v2/v3 Split)
| Backbone | Pooling | Val ROC-AUC | Test ROC-AUC (`test_data_mri1`) | Test Acc | Test Bal. Acc | Test Sens | Test Spec | Test F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DINOv2-Base** | **Attention (`v3`)** | **0.9269** | **0.9496** | **89.23%** | **89.45%** | 88.00% | **90.91%** | **0.9041** |
| DINOv2-Base | Position-Aware Attn (`v2`) | 0.9158 | 0.9297 | 83.85% | 82.61% | **90.67%** | 74.55% | 0.8662 |
| DINOv2-Base | Mean | 0.9105 | 0.9350 | 70.00% | 74.00% | 48.00% | 100.00% | 0.6486 |
| DINOv2-Base | Max | 0.8350 | 0.8776 | 83.08% | 83.39% | 81.33% | 85.45% | 0.8472 |
| ResNet-18 | Position-Aware Attn | 0.8686 | 0.9229 | 83.08% | 84.12% | 77.33% | 90.91% | 0.8406 |
| ResNet-18 | Attention | 0.8621 | 0.9198 | 83.08% | 83.64% | 80.00% | 87.27% | 0.8451 |
| ResNet-18 | Mean | 0.8810 | 0.9307 | 76.15% | 78.36% | 64.00% | 92.73% | 0.7559 |
| ResNet-18 | Max | 0.8325 | 0.8890 | 79.23% | 81.03% | 69.33% | 92.73% | 0.7939 |

#### 🌟 v2 Models (>750 Training Samples, Evaluated on `test_data_mri1` 130 Patients)
- **Age-Aware v2** (`checkpoints/best_module1_age_aware_v2.pt`):
  - **Test ROC-AUC**: **0.9183** | **Test Accuracy**: **82.31%** | **Balanced Acc**: **83.21%**
  - **Sensitivity**: **77.33%** | **Specificity**: **89.09%** | **F1 Score**: **0.8345**
  - **Validation ROC-AUC**: **0.8908** | **Val Accuracy**: **80.00%**
- **Age-Independent v2** (`checkpoints/best_module1_age_independent_v2.pt`):
  - **Test ROC-AUC**: **0.9297** | **Test Accuracy**: **83.85%** | **Balanced Acc**: **82.61%**
  - **Sensitivity**: **90.67%** | **Specificity**: **74.55%** | **F1 Score**: **0.8662**
  - **Validation ROC-AUC**: **0.9158** | **Val Accuracy**: **83.00%**

#### 📌 v1 Baseline Models (70/15/15 BrainGen Cohort Split)
- **Age-Aware v1** (`checkpoints/best_module1_age_aware.pt`): Val ROC-AUC: **0.8566** | Val Acc: **76.0%** | Sens: **77.9%** | Spec: **73.8%**
- **Age-Independent v1** (`checkpoints/best_module1_age_independent.pt`): Val ROC-AUC: **0.8711** | Val Acc: **70.3%** | Sens: **52.7%** | Spec: **94.4%**

---

## 🚀 Quick Start Guide

### 1. Run with Docker & Docker Compose (Recommended)

#### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed.
- (Optional for GPU acceleration) NVIDIA GPU with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed.

#### Step 1: Build the Docker Image
```bash
docker-compose build
```

#### Step 2: Run Verification Script inside Container
```bash
docker-compose run --rm brain-mri-module1 python -m src.verify_dataset
```

#### Step 3: Run Full Preprocessing & DINOv2 Feature Caching
```bash
docker-compose run --rm brain-mri-module1 python -m src.preprocess --batch_size 16
```

#### Step 4: Train Ablation 1 (Age-Aware Model)
```bash
docker-compose run --rm brain-mri-module1 python -m src.train --ablation age_aware --epochs 50 --lr 1e-3
```

#### Step 5: Train Ablation 2 (Age-Independent Model)
```bash
docker-compose run --rm brain-mri-module1 python -m src.train --ablation age_independent --epochs 50 --lr 1e-3
```

---

### 2. Run Locally without Docker (Alternative)

If you prefer running directly in your local Python environment:

#### Prerequisites
- Python 3.10 or 3.11+
- CUDA-enabled GPU (optional but recommended)

#### Setup Environment
```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Linux/macOS
# or .venv\Scripts\activate on Windows

# 2. Install dependencies
pip install -r requirements.txt
```

#### Commands
```bash
# Verify Dataset
python -m src.verify_dataset

# Preprocess DICOMs & Cache DINOv2 Features (add --force to regenerate)
python -m src.preprocess --backbone dinov2 --batch_size 16

# Train Best v3 Model (DINOv2 + Attention Pooling, Age-Independent)
python -m src.train --ablation age_independent --version v3 --backbone dinov2 --pooling attention

# Evaluate Best v3 Model & Generate Full Ablation Comparison Table
python -m src.evaluate --ablation age_independent --version v3
python -m src.ablation_report
```

---

## 📁 Repository Structure

```
CODE/
├── Dockerfile                   # PyTorch CUDA-enabled container environment
├── docker-compose.yml           # Docker service definition with volume mounts
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore patterns
├── .dockerignore                # Docker build ignore rules
├── README.md                    # Setup and execution guide
├── TECHNICAL_DESIGN_AND_MODULE1_ROADMAP.md # Comprehensive Technical Specification
└── src/                         # Source code directory
    ├── __init__.py              # Package initializer
    ├── config.py                # Hyperparameters, paths, and global settings
    ├── utils.py                 # Logging, random seed, metrics calculation utilities
    ├── verify_dataset.py        # Dataset & metadata QC verification tool
    ├── dataset.py               # DICOM slice dataset & embedding dataloaders
    ├── models.py                # DINOv2, Position-Aware Attention Pooling & MLP models
    ├── preprocess.py            # Preprocessing & feature caching pipeline
    ├── train.py                 # Patient-level training and validation loop
    └── evaluate.py              # Performance evaluation and metrics reporting
```

---

## 📖 Documentation & Technical Specification

For the complete technical blueprint, clinical rationale, mathematical formulas for position-aware attention, slice cropping, age normalization, and phase-by-phase implementation details, refer to:

👉 **[TECHNICAL_DESIGN_AND_MODULE1_ROADMAP.md](./TECHNICAL_DESIGN_AND_MODULE1_ROADMAP.md)**

---

## 📊 Evaluation Metrics

The system reports the following clinical & statistical metrics on unseen validation/test sets:
- **Accuracy & Balanced Accuracy**
- **Sensitivity / Recall** (Abnormal detection sensitivity)
- **Specificity** (Normal detection specificity)
- **Precision & F1-Score**
- **ROC-AUC Score & ROC Curve**
- **Confusion Matrix**
