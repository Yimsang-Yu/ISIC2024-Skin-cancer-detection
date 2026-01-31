"""Utility functions."""

import os
import glob
import random
import numpy as np
import torch
import pandas as pd
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedGroupKFold

from .dataset import ISICDataset
from .transforms import get_transforms


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def create_folds(df, n_fold=5, target_col='target', group_col='patient_id'):
    sgkf = StratifiedGroupKFold(n_splits=n_fold)
    for fold, (_, val_idx) in enumerate(sgkf.split(df, df[target_col], df[group_col])):
        df.loc[val_idx, "kfold"] = int(fold)
    return df


def prepare_loaders(df, fold, config):
    transforms = get_transforms(
        img_size=config['img_size'],
        center_crop_prob=config['center_crop_prob']
    )
    
    df_train = df[df.kfold != fold].reset_index(drop=True)
    df_valid = df[df.kfold == fold].reset_index(drop=True)
    
    train_dataset = ISICDataset(df_train, transforms=transforms["train"])
    valid_dataset = ISICDataset(df_valid, transforms=transforms["valid"])
    
    # Weighted sampler for class imbalance
    class_counts = df_train['target'].value_counts().sort_index()
    class_weights = 1.0 / class_counts
    sample_weights = df_train['target'].map(class_weights)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['train_batch_size'],
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        prefetch_factor=2
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config['valid_batch_size'],
        num_workers=2,
        shuffle=False,
        pin_memory=True,
        prefetch_factor=2
    )
    
    return train_loader, valid_loader


def get_scheduler(optimizer, config):
    """Get learning rate scheduler."""
    if config['scheduler'] == 'CosineAnnealingLR':
        return lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config['T_max'], eta_min=config['min_lr']
        )
    elif config['scheduler'] == 'CosineAnnealingWarmRestarts':
        return lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=config['T_0'], eta_min=config['min_lr']
        )
    return None


def load_best_model(model, config, model_path=None):
    """Load best saved model weights."""
    if model_path is None:
        saved_models = sorted(glob.glob("checkpoints/pAUC*.bin"), reverse=True)
        model_path = saved_models[0] if saved_models else None
    
    if model_path is None:
        return False
    
    model.load_state_dict(
        torch.load(model_path, map_location=config['device'], weights_only=True)
    )
    print(f"✓ Loaded model: {model_path}")
    return True


def get_train_file_path(image_id, train_dir):
    """Get file path for a training image."""
    return f"{train_dir}/{image_id}.jpg"
