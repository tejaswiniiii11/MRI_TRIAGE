Viewed pdf2_dump.txt:1-66
Viewed dataset.py:1-100
Viewed dataset.py:101-167
Ran command: `python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"`
Checked task Check CUDA device info

### 1. Preprocessing Pipeline (Comparison with PDF)

**Yes, the implemented pipeline matches the guide PDF ([`Brain_MRI_Module1_Dataset_and_Modeling_Guide.pdf`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/Brain_MRI_Module1_Dataset_and_Modeling_Guide.pdf) and [`POSSIBLE METHODOLOGY WE MAY FOLLOW.pdf`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/POSSIBLE%20METHODOLOGY%20WE%20MAY%20FOLLOW.pdf)) exactly.**

Here is the exact step-by-step pipeline executed in [`CODE/src/preprocess.py`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/src/preprocess.py#L26-L134):

1. **Patient DICOM Ingestion & Anatomical Ordering**:
   - Reads all Coronal T2-FLAIR `.dcm` files for each patient.
   - Slices are sorted along the patient's anatomical axis using `ImagePositionPatient[2]` (or `InstanceNumber`), ensuring slices are correctly ordered from anterior to posterior.
2. **Brain Coverage Filtering (Non-brain slice exclusion)**:
   - Slices with less than 5% brain tissue signal (`MIN_BRAIN_COVERAGE_RATIO = 0.05`) are discarded so empty/background skull-edge slices don't pollute the aggregation.
3. **Robust Intensity Normalization**:
   - For non-zero brain pixels, outliers are clipped to the 1st and 99th percentiles ($p_1, p_{99}$).
   - Intensity z-score standardization: $(I - \mu) / \sigma$.
4. **Aspect-Ratio Preserving Resize & Square Padding**:
   - Resized while maintaining native anatomical aspect ratio and zero-padded symmetrically into a square matrix of $224 \times 224$.
5. **Channel Replication**:
   - As mandated by the PDF, single-channel grayscale MR intensities are replicated across 3 identical channels (`[X, X, X]`) to meet ImageNet/ViT input requirements without inventing artificial false colors.
6. **Relative Slice Position Indexing**:
   - For a patient with $N$ valid slices, each slice $i$ receives a normalized relative position $p_i = \frac{i}{N-1} \in [0.0, 1.0]$.

---

### 2. DINOv2 Feature Extraction (Comparison with PDF)

**Yes, the DINOv2 feature extraction strictly implements the PDF specifications.**

- **Frozen Backbone Extraction**:
  - Model is loaded via `timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)`.
  - Placed in `.eval()` mode with `torch.no_grad()`. The ViT weights remain completely frozen, preventing catastrophic forgetting and overfitting.
- **Slice Representation**:
  - Every 2D slice is encoded into a high-dimensional semantic feature vector of shape **$(1, 768)$**.
  - A patient study with $N$ slices produces an embedding matrix of shape **$(N, 768)$**, accompanied by a position vector of shape **$(N,)$**.
- **Pre-cached Embeddings**:
  - All **856 patients** have been pre-extracted and cached as `.pt` files in [`CODE/processed/embeddings/`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/processed/embeddings).

---

### 3. Training Configuration & Complete Details

The training setup across all 856 patients follows the configuration in [`CODE/src/config.py`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/src/config.py), [`train.py`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/src/train.py), and [`dataset.py`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/src/dataset.py):

| Parameter / Component | Configuration Details | Rationale / PDF Reference |
| :--- | :--- | :--- |
| **Deep Learning Framework** | **PyTorch 2.x** (`torch`, `torchvision`, `timm`) | Native standard |
| **Optimizer** | **AdamW** | `weight_decay = 1e-4` for regularization |
| **Learning Rate** | **`1e-3` (0.001)** with **Cosine Annealing LR Scheduler** | Smooth annealing over epochs |
| **Loss Function** | **BCEWithLogitsLoss** | For Age-Independent ablation: loss is weighted using `pos_weight = N_neg / N_pos` (359/497) to balance class penalization. |
| **Batch Size** | **16 patients** | Studies are padded dynamically with a mask per batch |
| **Number of Epochs** | **50 Epochs** max | Sufficient convergence on frozen embeddings |
| **Early Stopping** | **Patience = 10 epochs** | Monitored on **Validation ROC-AUC**; saves the best checkpoint bundle automatically |
| **Hardware Used** | **GPU**: NVIDIA GeForce MX450 (CUDA enabled)<br>**Host OS**: Windows | Training downstream heads takes < 2 minutes |
| **Augmentation Details** | **Deterministic Feature Domain Training**: In the frozen feature caching regime, raw pixel transformations are omitted during head training to maintain deterministic embeddings. The PDF recommends mild spatial shifts/jitter only if training end-to-end; here, dropout ($p=0.3$ and $p=0.2$) is applied in the classification head for regularization. |
| **Variable Slice Handling** | **Dynamic Batch Padding + Attention Mask**: In each batch of size 16, patients with fewer slices are zero-padded to `max_len`. A boolean mask ($B, \text{max\_N}$) masks out padded slices with $-10^9$ before Softmax so they receive zero attention. |

---

### 4. Patient Split Details (Strict Zero-Leakage)

Splits are strictly partitioned at the **patient level** (all slices for any single patient are kept in only one set):

#### **Ablation 1: Age-Aware Model (`bridge.xlsx`)**
- **Total Cohort**: 856 Patients (400 Normal, 456 Abnormal)
- **Special `non_significant` Cohort Allocation (41 cases)**:
  - Exactly **34** allocated to the **Training set**
  - Exactly **7** allocated to the **Validation set** (as requested by the guide PDF)
  - **0** in the final Test set
- **Split Distribution**:
  - **Train**: 604 patients (70.5%)
  - **Validation**: 124 patients (14.5%)
  - **Test**: 128 patients (15.0%)
- **Age Feature**: Patient age is normalized using **training-set statistics only** ($\mu_{\text{train}} = 46.85, \sigma_{\text{train}} = 16.52$). Validation and test sets use these training stats to eliminate data leakage.

#### **Ablation 2: Age-Independent Model (`bridge_modified.xlsx`)**
- **Total Cohort**: 856 Patients (359 Normal, 497 Abnormal)
- **41 `non_significant` cases**: Relabeled as **ABNORMAL**
- **Stratified Split**:
  - **Train**: 599 patients (70%)
  - **Validation**: 128 patients (15%)
  - **Test**: 129 patients (15%)
- **Age Feature**: Completely omitted from model input.

---

### 5. Enhanced v2 Split (>750 Images for Training + External Test Cohort)

To maximize learning representation while evaluating generalization on new data, the **v2** split was introduced:
- **Training Cohort**: **756 patients** (> 750 images) sampled with stratification from BrainGen_deidentified (ridge.xlsx / ridge_modified.xlsx).
- **Validation Cohort**: **100 patients** (the remaining held-out portion of BrainGen_deidentified).
- **Test Cohort**: **130 patients** from the newly added datasets/test_data_mri1/ with ground truth from 	est_groundtruth.xlsx (55 Normal, 75 Abnormal).

---

### 6. Checkpoint Status & Benchmark Results

All models (v1 baselines and new v2 models) are preserved and available in [CODE/checkpoints/](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/checkpoints):

#### 🥇 v3 Promoted Champion & Ablation Benchmark (Trained on 756 Patients, Evaluated on `test_data_mri1` 130 Patients)

| Model / Experiment | Backbone | Pooling | Val ROC-AUC | Val Acc | Test ROC-AUC | Test Acc | Test Bal. Acc | Test Sens | Test Spec | Test F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Age-Independent v3 (PROMOTED)**<br>[`best_module1_age_independent_v3.pt`](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/checkpoints/best_module1_age_independent_v3.pt) | **DINOv2** | **Attention** | **0.9269** | **85.00%** | **0.9496** | **89.23%** | **89.45%** | 88.00% | **90.91%** | **0.9041** |
| Age-Independent v2 | DINOv2 | Position-Aware Attn | 0.9208 | 84.00% | 0.9336 | 84.62% | 83.27% | **92.00%** | 74.55% | 0.8734 |
| Age-Independent (Mean) | DINOv2 | Mean | 0.9105 | 62.00% | 0.9350 | 70.00% | 74.00% | 48.00% | 100.00% | 0.6486 |
| Age-Independent (Max) | DINOv2 | Max | 0.8350 | 73.00% | 0.8776 | 83.08% | 83.39% | 81.33% | 85.45% | 0.8472 |
| ResNet-18 Baseline (Pos-Attn) | ResNet-18 | Position-Aware Attn | 0.8768 | 81.00% | 0.9258 | 81.54% | 82.30% | 77.33% | 87.27% | 0.8286 |
| ResNet-18 Baseline (Attn) | ResNet-18 | Attention | 0.8621 | 73.00% | 0.9198 | 83.08% | 83.64% | 80.00% | 87.27% | 0.8451 |
| ResNet-18 Baseline (Mean) | ResNet-18 | Mean | 0.8810 | 73.00% | 0.9307 | 76.15% | 78.36% | 64.00% | 92.73% | 0.7559 |
| ResNet-18 Baseline (Max) | ResNet-18 | Max | 0.8325 | 67.00% | 0.8890 | 79.23% | 81.03% | 69.33% | 92.73% | 0.7939 |

#### 🌟 v2 Models (Trained on 756 Patients, Evaluated on `test_data_mri1` 130 Patients)

| Model / Checkpoint | Target Split | ROC-AUC | Accuracy | Balanced Acc | Sensitivity | Specificity | F1 Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Age-Aware v2**<br>[est_module1_age_aware_v2.pt](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/checkpoints/best_module1_age_aware_v2.pt) | **Test (	est_data_mri1)**<br>Val (BrainGen Rest) | **0.9045**<br>0.9037 | **82.31%**<br>83.00% | **82.97%**<br>83.60% | **78.67%**<br>73.58% | **87.27%**<br>93.62% | **0.8369**<br>0.8211 |
| **Age-Independent v2**<br>[est_module1_age_independent_v2.pt](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/checkpoints/best_module1_age_independent_v2.pt) | **Test (	est_data_mri1)**<br>Val (BrainGen Rest) | **0.9336**<br>0.9208 | **84.62%**<br>84.00% | **83.27%**<br>82.92% | **92.00%**<br>89.66% | **74.55%**<br>76.19% | **0.8734**<br>0.8667 |

#### 📌 v1 Baseline Models (70/15/15 BrainGen Split)

1. **Age-Aware Best Checkpoint** ([est_module1_age_aware.pt](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/checkpoints/best_module1_age_aware.pt)):
   - **Validation ROC-AUC**: **0.8566** | Accuracy: **76.0%** | Sensitivity: **77.9%** | Specificity: **73.8%**
2. **Age-Independent Best Checkpoint** ([est_module1_age_independent.pt](file:///c:/Users/Akash/OneDrive/Desktop/Project/MRI%20Stroke%20(Bro)/CODE/checkpoints/best_module1_age_independent.pt)):
   - **Validation ROC-AUC**: **0.8711** | Accuracy: **70.3%** | Sensitivity: **52.7%** | Specificity: **94.4%**
