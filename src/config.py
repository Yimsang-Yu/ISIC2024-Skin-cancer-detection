"""Training configuration."""

import torch
from pathlib import Path

CONFIG = {
    "seed": 42,
    
    "epochs": 100,
    "train_batch_size": 64,
    "valid_batch_size": 64,
    "n_accumulate": 1,
    "early_stopping_patience": 10,
    
    "model_name": "tf_efficientnet_b0_ns",
    "img_size": 224,
    "dropout_rate": 0.5,
    "checkpoint_path": None,
    
    "learning_rate": 1e-4,
    "weight_decay": 5e-3,
    "scheduler": "CosineAnnealingWarmRestarts",
    "min_lr": 1e-6,
    "T_max": 500,
    "T_0": 1000,
    
    "fold": 0,
    "n_fold": 5,
    
    "center_crop_prob": 0.5,
    "cutmix_prob": 0.5,
    "cutmix_alpha": 1.0,
    "label_smoothing": 0.05,
    
    "device": torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
    
    "work_dir": Path("/home/yysang/ISIC 2024"),
    "load_saved_model": False,
    "saved_model_path": None,
}

CONFIG["root_dir"] = CONFIG["work_dir"] / "kaggle" / "input" / "isic-2024-challenge"
CONFIG["train_dir"] = CONFIG["root_dir"] / "train-image" / "image"
CONFIG["test_hdf5_path"] = CONFIG["root_dir"] / "test-image.hdf5"
CONFIG["train_metadata_path"] = CONFIG["root_dir"] / "train-metadata.csv"
CONFIG["test_metadata_path"] = CONFIG["root_dir"] / "test-metadata.csv"
CONFIG["sample_submission_path"] = CONFIG["root_dir"] / "sample_submission.csv"
