"""
Evaluates and compares all Module 1 ablation checkpoints (slice pooling ablations
and backbone baselines) on the exact same v2 validation (100 patients) and external
test cohort (test_data_mri1, 130 patients) splits, saving a CSV summary.

Usage:
    python -m src.ablation_report
"""

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.utils import set_seed, get_logger, compute_metrics
from src.dataset import create_patient_splits, PatientEmbeddingDataset, pad_collate_fn
from src.models import Module1Classifier

logger = get_logger("ablation_report")


DEFAULT_EXPERIMENTS = [
    # Promoted v3 champion
    ("DINOv2 + Attention Pooling (Age-Independent v3 - BEST)", "best_module1_age_independent_v3.pt"),
    # Existing v2 models
    ("DINOv2 + Position-Aware Attn (Age-Independent v2)", "best_module1_age_independent_v2.pt"),
    ("DINOv2 + Position-Aware Attn (Age-Aware v2)", "best_module1_age_aware_v2.pt"),
    # Remaining slice aggregation ablations on Age-Independent
    ("DINOv2 + Max Pooling (Age-Independent)", "best_module1_age_independent_v2_dinov2_max.pt"),
    ("DINOv2 + Mean Pooling (Age-Independent)", "best_module1_age_independent_v2_dinov2_mean.pt"),
    # CNN baseline (ResNet-18) ablations on Age-Independent
    ("ResNet-18 + Position-Aware Attn (Age-Independent)", "best_module1_age_independent_v2_resnet18_position_attention.pt"),
    ("ResNet-18 + Attention Pooling (Age-Independent)", "best_module1_age_independent_v2_resnet18_attention.pt"),
    ("ResNet-18 + Max Pooling (Age-Independent)", "best_module1_age_independent_v2_resnet18_max.pt"),
    ("ResNet-18 + Mean Pooling (Age-Independent)", "best_module1_age_independent_v2_resnet18_mean.pt"),
]


def _eval_model_on_df(model, df_split, embeddings_dir, is_age_aware):
    dataset = PatientEmbeddingDataset(df_split, embeddings_dir=embeddings_dir, is_age_aware=is_age_aware)
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=pad_collate_fn)
    all_targets, all_probs = [], []
    with torch.no_grad():
        for batch in loader:
            embeddings = batch["embeddings"].to(Config.DEVICE)
            positions = batch["positions"].to(Config.DEVICE)
            mask = batch["mask"].to(Config.DEVICE)
            targets = batch["targets"].to(Config.DEVICE)
            ages = batch["ages"].to(Config.DEVICE) if "ages" in batch else None

            logits, _ = model(embeddings, positions, mask=mask, age=ages)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())

    return compute_metrics(all_targets, all_probs)


def run_ablation_report(output_csv=None):
    set_seed(Config.SEED)
    Config.ensure_dirs()

    rows = []
    splits_cache = {}

    for label, ckpt_filename in DEFAULT_EXPERIMENTS:
        ckpt_path = os.path.join(Config.CHECKPOINTS_DIR, ckpt_filename)
        if not os.path.exists(ckpt_path):
            logger.warning(f"Skipping missing checkpoint: {ckpt_filename}")
            continue

        bundle = torch.load(ckpt_path, map_location=Config.DEVICE)
        ablation = bundle.get("ablation", "age_independent")
        is_age_aware = bundle.get("is_age_aware", ablation == "age_aware")
        pooling = bundle.get("pooling", "position_attention")
        backbone = bundle.get("backbone", "dinov2")
        backbone_cfg = Config.get_backbone_config(backbone)
        emb_dim = bundle.get("embedding_dim", backbone_cfg["embedding_dim"])
        embeddings_dir = backbone_cfg["embeddings_dir"]
        epoch = bundle.get("epoch", -1)

        if ablation not in splits_cache:
            excel_path = Config.BRIDGE_EXCEL if is_age_aware else Config.BRIDGE_MODIFIED_EXCEL
            splits_cache[ablation] = create_patient_splits(
                excel_path, is_age_aware=is_age_aware, seed=Config.SEED, version="v2"
            )
        _, val_df, test_df = splits_cache[ablation]

        model = Module1Classifier(
            is_age_aware=is_age_aware, pooling_type=pooling, emb_dim=emb_dim
        ).to(Config.DEVICE)
        model.load_state_dict(bundle["model_state_dict"])
        model.eval()

        val_m = _eval_model_on_df(model, val_df, embeddings_dir, is_age_aware)
        test_m = _eval_model_on_df(model, test_df, embeddings_dir, is_age_aware)

        rows.append({
            "Experiment": label,
            "Checkpoint": ckpt_filename,
            "Backbone": backbone,
            "Pooling": pooling,
            "Ablation": ablation,
            "BestEpoch": epoch,
            "Val_AUC": round(val_m["roc_auc"], 4),
            "Val_Acc": round(val_m["accuracy"] * 100, 2),
            "Val_BalAcc": round(val_m["balanced_accuracy"] * 100, 2),
            "Test_AUC": round(test_m["roc_auc"], 4),
            "Test_Acc": round(test_m["accuracy"] * 100, 2),
            "Test_BalAcc": round(test_m["balanced_accuracy"] * 100, 2),
            "Test_Sens": round(test_m["sensitivity"] * 100, 2),
            "Test_Spec": round(test_m["specificity"] * 100, 2),
            "Test_F1": round(test_m["f1_score"], 4),
        })

    df_out = pd.DataFrame(rows)
    out_path = output_csv or os.path.join(Config.OUTPUTS_DIR, "ablation_comparison_v2.csv")
    df_out.to_csv(out_path, index=False)

    print("\n================ MODULE 1 ABLATION COMPARISON (v2 SPLIT) ================")
    print(df_out.to_string(index=False))
    print(f"\nSaved comparison CSV to: {out_path}")
    return df_out


if __name__ == "__main__":
    run_ablation_report()
