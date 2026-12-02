import os

class Config:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42
    
    # Root Paths
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # Dataset Paths (Mount points inside container or local paths)
    DATASET_DIR = os.environ.get(
        "DATASET_DIR", 
        os.path.join(BASE_DIR, "data", "BrainGen_deidentified")
        if os.path.exists(os.path.join(BASE_DIR, "data", "BrainGen_deidentified"))
        else (
            os.path.abspath(os.path.join(BASE_DIR, "..", "datasets", "BrainGen_deidentified"))
            if os.path.exists(os.path.join(BASE_DIR, "..", "datasets", "BrainGen_deidentified"))
            else os.path.abspath(os.path.join(BASE_DIR, "..", "BrainGen_deidentified"))
        )
    )
    
    BRIDGE_EXCEL = os.environ.get(
        "BRIDGE_EXCEL",
        os.path.join(BASE_DIR, "data", "bridge.xlsx")
        if os.path.exists(os.path.join(BASE_DIR, "data", "bridge.xlsx"))
        else os.path.abspath(os.path.join(BASE_DIR, "..", "bridge.xlsx"))
    )
    
    BRIDGE_MODIFIED_EXCEL = os.environ.get(
        "BRIDGE_MODIFIED_EXCEL",
        os.path.join(BASE_DIR, "data", "bridge_modified.xlsx")
        if os.path.exists(os.path.join(BASE_DIR, "data", "bridge_modified.xlsx"))
        else os.path.abspath(os.path.join(BASE_DIR, "..", "bridge_modified.xlsx"))
    )
    
    TEST_DATASET_DIR = os.environ.get(
        "TEST_DATASET_DIR",
        os.path.join(BASE_DIR, "data", "test_data_mri1")
        if os.path.exists(os.path.join(BASE_DIR, "data", "test_data_mri1"))
        else (
            os.path.abspath(os.path.join(BASE_DIR, "..", "datasets", "test_data_mri1"))
            if os.path.exists(os.path.join(BASE_DIR, "..", "datasets", "test_data_mri1"))
            else os.path.abspath(os.path.join(BASE_DIR, "..", "test_data_mri1"))
        )
    )

    TEST_GROUNDTRUTH_EXCEL = os.environ.get(
        "TEST_GROUNDTRUTH_EXCEL",
        os.path.join(BASE_DIR, "data", "test_groundtruth.xlsx")
        if os.path.exists(os.path.join(BASE_DIR, "data", "test_groundtruth.xlsx"))
        else os.path.abspath(os.path.join(BASE_DIR, "..", "test_groundtruth.xlsx"))
    )
    
    # Output Directories
    PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
    EMBEDDINGS_DIR = os.path.join(PROCESSED_DIR, "embeddings")
    CHECKPOINTS_DIR = os.path.join(BASE_DIR, "checkpoints")
    OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
    
    # Preprocessing Specs
    IMAGE_SIZE = 224
    DINOV2_MODEL_NAME = "dinov2_vitb14"
    EMBEDDING_DIM = 768
    MIN_BRAIN_COVERAGE_RATIO = 0.05  # Filter slices with < 5% brain pixels

    # Supported Frozen Backbone Configurations
    BACKBONES = {
        "dinov2": {
            "timm_name": "vit_base_patch14_dinov2.lvd142m",
            "embedding_dim": 768,
            "embeddings_dir": EMBEDDINGS_DIR,
            "create_kwargs": {"dynamic_img_size": True},
        },
        "resnet18": {
            "timm_name": "resnet18",
            "embedding_dim": 512,
            "embeddings_dir": os.path.join(PROCESSED_DIR, "embeddings_resnet18"),
            "create_kwargs": {},
        },
        "efficientnetv2": {
            "timm_name": "tf_efficientnetv2_s.in21k_ft_in1k",
            "embedding_dim": 1280,
            "embeddings_dir": os.path.join(PROCESSED_DIR, "embeddings_efficientnetv2"),
            "create_kwargs": {},
        },
    }

    @classmethod
    def get_backbone_config(cls, backbone="dinov2"):
        if backbone not in cls.BACKBONES:
            raise ValueError(f"Unknown backbone '{backbone}'. Supported: {list(cls.BACKBONES.keys())}")
        return cls.BACKBONES[backbone]
    
    # Training & Split Specs
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    NON_SIG_TRAIN_COUNT = 34
    NON_SIG_VAL_COUNT = 7
    TRAIN_COUNT_V2 = 756  # >750 images from BrainGen for training in v2 split
    
    # Hyperparameters
    BATCH_SIZE = 16
    NUM_WORKERS = 2
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    EPOCHS = 50
    PATIENCE = 10

    @classmethod
    def ensure_dirs(cls):
        os.makedirs(cls.PROCESSED_DIR, exist_ok=True)
        os.makedirs(cls.EMBEDDINGS_DIR, exist_ok=True)
        os.makedirs(cls.CHECKPOINTS_DIR, exist_ok=True)
        os.makedirs(cls.OUTPUTS_DIR, exist_ok=True)
