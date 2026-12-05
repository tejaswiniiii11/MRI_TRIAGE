import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = BACKEND_DIR.parent
CODE_DIR = WORKSPACE_ROOT / "CODE"

# Ensure CODE/ is first on sys.path so `from src.* import ...` resolves cleanly
code_dir_str = str(CODE_DIR)
if code_dir_str not in sys.path:
    sys.path.insert(0, code_dir_str)

from src.config import Config as CodeConfig  # noqa: E402

MRI_SEQUENCE = "Coronal T2-FLAIR"
DISCLAIMER_TEXT = (
    "This system is intended for AI-assisted MRI triage and worklist prioritisation. "
    "It does not provide an autonomous radiological diagnosis."
)

BACKBONE_DISPLAY_NAMES = {
    "dinov2": "Frozen DINOv2-Base (ViT-B/14)",
    "resnet18": "Frozen ResNet-18",
    "efficientnetv2": "Frozen EfficientNetV2-S",
}

POOLING_DISPLAY_NAMES = {
    "position_attention": "Position-Aware Attention Pooling",
    "attention": "Standard Attention Pooling",
    "max": "Max Pooling",
    "mean": "Mean Pooling",
}

ATTENTION_POOLING_TYPES = {"position_attention", "attention"}

PREPROCESSING_SUMMARY = (
    "3D physical slice ordering (ImageOrientationPatient/ImagePositionPatient normal projection) "
    "with pre-filter [0, 1] physical position normalization, slice intensity normalization "
    "(1st-99th percentile z-score), >5% brain tissue coverage filtering, and aspect-ratio "
    "preserved resize & zero-padding to 224x224 RGB."
)

DEFAULT_MODEL_ID = "dinov2_attn_v3"

CURATED_MODELS = [
    {
        "id": "dinov2_attn_v3",
        "name": "DINOv2 + Attention Pooling (Age-Independent v3 — Best)",
        "short_name": "DINOv2 · Attention (v3)",
        "group": "Primary DINOv2 Models",
        "checkpoint_filename": "best_module1_age_independent_v3.pt",
        "is_default": True,
    },
    {
        "id": "dinov2_pos_attn_v2_age_ind",
        "name": "DINOv2 + Position-Aware Attention (Age-Independent v2)",
        "short_name": "DINOv2 · Pos-Attn (Age-Ind)",
        "group": "Primary DINOv2 Models",
        "checkpoint_filename": "best_module1_age_independent_v2.pt",
        "is_default": False,
    },
    {
        "id": "dinov2_pos_attn_v2_age_aware",
        "name": "DINOv2 + Position-Aware Attention (Age-Aware v2)",
        "short_name": "DINOv2 · Pos-Attn (Age-Aware)",
        "group": "Primary DINOv2 Models",
        "checkpoint_filename": "best_module1_age_aware_v2.pt",
        "is_default": False,
    },
    {
        "id": "dinov2_max_v2",
        "name": "DINOv2 + Max Pooling (Age-Independent)",
        "short_name": "DINOv2 · Max Pool",
        "group": "DINOv2 Pooling Ablations",
        "checkpoint_filename": "best_module1_age_independent_v2_dinov2_max.pt",
        "is_default": False,
    },
    {
        "id": "dinov2_mean_v2",
        "name": "DINOv2 + Mean Pooling (Age-Independent)",
        "short_name": "DINOv2 · Mean Pool",
        "group": "DINOv2 Pooling Ablations",
        "checkpoint_filename": "best_module1_age_independent_v2_dinov2_mean.pt",
        "is_default": False,
    },
    {
        "id": "resnet18_pos_attn_v2",
        "name": "ResNet-18 + Position-Aware Attention (Age-Independent)",
        "short_name": "ResNet-18 · Pos-Attn",
        "group": "ResNet-18 Baselines",
        "checkpoint_filename": "best_module1_age_independent_v2_resnet18_position_attention.pt",
        "is_default": False,
    },
    {
        "id": "resnet18_attn_v2",
        "name": "ResNet-18 + Attention Pooling (Age-Independent)",
        "short_name": "ResNet-18 · Attention",
        "group": "ResNet-18 Baselines",
        "checkpoint_filename": "best_module1_age_independent_v2_resnet18_attention.pt",
        "is_default": False,
    },
    {
        "id": "resnet18_max_v2",
        "name": "ResNet-18 + Max Pooling (Age-Independent)",
        "short_name": "ResNet-18 · Max Pool",
        "group": "ResNet-18 Baselines",
        "checkpoint_filename": "best_module1_age_independent_v2_resnet18_max.pt",
        "is_default": False,
    },
    {
        "id": "resnet18_mean_v2",
        "name": "ResNet-18 + Mean Pooling (Age-Independent)",
        "short_name": "ResNet-18 · Mean Pool",
        "group": "ResNet-18 Baselines",
        "checkpoint_filename": "best_module1_age_independent_v2_resnet18_mean.pt",
        "is_default": False,
    },
]

CURATED_MODEL_MAP = {m["id"]: m for m in CURATED_MODELS}


def get_backbone_display(backbone: str) -> str:
    return BACKBONE_DISPLAY_NAMES.get(backbone, backbone)


def get_pooling_display(pooling: str) -> str:
    return POOLING_DISPLAY_NAMES.get(pooling, pooling)


def pooling_supports_attention(pooling: str) -> bool:
    return pooling in ATTENTION_POOLING_TYPES
