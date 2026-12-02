import os
import glob
import argparse
import numpy as np
import pandas as pd
import pydicom
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
import timm
from concurrent.futures import ThreadPoolExecutor

from src.config import Config
from src.utils import get_logger, set_seed

logger = get_logger("preprocess")


def load_backbone(backbone_name="dinov2", device=Config.DEVICE):
    """Loads a frozen timm feature extractor backbone by registry key."""
    cfg = Config.get_backbone_config(backbone_name)
    model = timm.create_model(
        cfg["timm_name"],
        pretrained=True,
        num_classes=0,
        **cfg["create_kwargs"],
    )
    model = model.to(device)
    model.eval()
    return model, cfg

def load_single_dicom(fpath):
    try:
        ds = pydicom.dcmread(fpath)
        pos_z = float(ds.ImagePositionPatient[2]) if hasattr(ds, 'ImagePositionPatient') else float(getattr(ds, 'InstanceNumber', 0))
        return (pos_z, ds)
    except Exception:
        return None

def load_patient_dicom_slices(patient_dir, max_workers=8):
    """Reads and orders DICOM slices spatially for a patient using multi-threading."""
    dcm_files = []
    for root, _, files in os.walk(patient_dir):
        for f in files:
            if f.endswith(('.dcm', '.DCM', '')) and not f.startswith('.'):
                dcm_files.append(os.path.join(root, f))
                
    if not dcm_files:
        return []
        
    slices = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(load_single_dicom, dcm_files)
        for res in results:
            if res is not None:
                slices.append(res)
            
    slices.sort(key=lambda x: x[0])
    return [s[1] for s in slices]


def preprocess_slice(pixel_array, target_size=224):
    """
    Preprocesses a single 2D slice:
    - Robust intensity z-score normalization
    - Aspect ratio preserving resize & square padding
    - Duplicate grayscale to 3 identical RGB channels
    """
    img = pixel_array.astype(np.float32)
    
    # Brain tissue intensity normalization
    non_zero = img[img > 0]
    if len(non_zero) > 0:
        p1, p99 = np.percentile(non_zero, (1, 99))
        img = np.clip(img, p1, p99)
        mean_val, std_val = non_zero.mean(), non_zero.std() + 1e-8
        img = (img - mean_val) / std_val
    else:
        img = img - img.mean()

    # Convert to 8-bit image for PIL operations
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img_norm = ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
    else:
        img_norm = np.zeros_like(img, dtype=np.uint8)
        
    pil_img = Image.fromarray(img_norm).convert("RGB")
    
    # Aspect-ratio preserving resize & padding
    w, h = pil_img.size
    scale = target_size / float(max(w, h))
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized_img = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    
    padded_img = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    padded_img.paste(resized_img, (pad_left, pad_top))
    
    return padded_img


def extract_patient_embeddings(model, dicom_slices, device=Config.DEVICE, batch_size=16):
    """
    Filters low-coverage slices, extracts backbone slice embeddings,
    and computes relative slice positions.
    """
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    valid_images = []
    
    for ds in dicom_slices:
        arr = ds.pixel_array
        
        # Simple threshold for brain tissue coverage check (>5% non-background)
        brain_ratio = np.mean(arr > (arr.max() * 0.1))
        if brain_ratio < Config.MIN_BRAIN_COVERAGE_RATIO:
            continue
            
        prep_img = preprocess_slice(arr, target_size=Config.IMAGE_SIZE)
        tensor_img = transform(prep_img)
        valid_images.append(tensor_img)
        
    # If all slices filtered out, keep at least middle slices
    if not valid_images:
        for ds in dicom_slices:
            prep_img = preprocess_slice(ds.pixel_array, target_size=Config.IMAGE_SIZE)
            valid_images.append(transform(prep_img))

    N = len(valid_images)
    all_tensors = torch.stack(valid_images)  # (N, 3, 224, 224)
    
    # Calculate relative positions p_i in [0.0, 1.0]
    if N > 1:
        positions = torch.linspace(0.0, 1.0, steps=N, dtype=torch.float32)
    else:
        positions = torch.tensor([0.5], dtype=torch.float32)
        
    emb_chunks = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            batch_tensors = all_tensors[start:start + batch_size].to(device)
            emb_chunks.append(model(batch_tensors).cpu())
    embeddings = torch.cat(emb_chunks, dim=0)  # (N, D)
        
    return embeddings, positions.cpu()


def run_preprocessing(backbone="dinov2", batch_size=16):
    set_seed(Config.SEED)
    Config.ensure_dirs()
    
    device = Config.DEVICE
    backbone_cfg = Config.get_backbone_config(backbone)
    embeddings_dir = backbone_cfg["embeddings_dir"]
    os.makedirs(embeddings_dir, exist_ok=True)
    
    logger.info(f"Initializing Frozen Feature Extractor: {backbone} ({backbone_cfg['timm_name']}, dim={backbone_cfg['embedding_dim']})...")
    model, _ = load_backbone(backbone, device=device)
    
    df1 = pd.read_excel(Config.BRIDGE_EXCEL)
    patient_ids = df1['ANON_PatientID'].tolist()
    
    logger.info(f"Processing and caching {backbone} slice embeddings for {len(patient_ids)} patients -> {embeddings_dir}")
    
    cached_count = 0
    for pid in tqdm(patient_ids, desc=f"Caching {backbone} Embeddings"):
        save_path = os.path.join(embeddings_dir, f"{pid}.pt")
        if os.path.exists(save_path):
            cached_count += 1
            continue
            
        p_dir = os.path.join(Config.DATASET_DIR, pid)
        slices = load_patient_dicom_slices(p_dir)
        
        if not slices:
            logger.warning(f"No valid DICOM slices found for patient {pid}")
            continue
            
        embeddings, positions = extract_patient_embeddings(model, slices, device=device, batch_size=batch_size)
        
        torch.save({
            'patient_id': pid,
            'backbone': backbone,
            'embeddings': embeddings,  # Shape: (N, D)
            'positions': positions     # Shape: (N,)
        }, save_path)
        
        cached_count += 1
        
    logger.info(f"✓ Feature pre-caching complete ({backbone}). Total cached patient files: {cached_count}/{len(patient_ids)}")

    # Also preprocess test cohort if available
    if os.path.exists(Config.TEST_GROUNDTRUTH_EXCEL) and os.path.exists(Config.TEST_DATASET_DIR):
        df_test = pd.read_excel(Config.TEST_GROUNDTRUTH_EXCEL)
        pid_col = 'ANON_PatientID' if 'ANON_PatientID' in df_test.columns else 'ANON-PatientID'
        test_patient_ids = df_test[pid_col].tolist()
        logger.info(f"Processing and caching {backbone} slice embeddings for {len(test_patient_ids)} test cohort patients...")
        test_cached_count = 0
        for pid in tqdm(test_patient_ids, desc=f"Caching Test {backbone} Embeddings"):
            save_path = os.path.join(embeddings_dir, f"{pid}.pt")
            if os.path.exists(save_path):
                test_cached_count += 1
                continue
            p_dir = os.path.join(Config.TEST_DATASET_DIR, pid)
            slices = load_patient_dicom_slices(p_dir)
            if not slices:
                logger.warning(f"No valid DICOM slices found for test patient {pid}")
                continue
            embeddings, positions = extract_patient_embeddings(model, slices, device=device, batch_size=batch_size)
            torch.save({
                'patient_id': pid,
                'backbone': backbone,
                'embeddings': embeddings,
                'positions': positions
            }, save_path)
            test_cached_count += 1
        logger.info(f"✓ Test cohort feature caching complete ({backbone}): {test_cached_count}/{len(test_patient_ids)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess DICOM slices and cache frozen backbone embeddings")
    parser.add_argument("--backbone", type=str, choices=list(Config.BACKBONES.keys()), default="dinov2",
                        help="Frozen vision backbone to extract slice embeddings with")
    parser.add_argument("--batch_size", type=int, default=16, help="Slice batch size for feature extraction")
    args = parser.parse_args()
    run_preprocessing(backbone=args.backbone, batch_size=args.batch_size)
