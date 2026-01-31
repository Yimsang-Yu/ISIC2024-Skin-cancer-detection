"""Inference functions for generating predictions."""

import torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from .dataset import ISICDataset, ISICDatasetHDF5
from .transforms import get_transforms


@torch.inference_mode()
def generate_image_predictions(model, isic_ids, image_dir, config, batch_size=64):
    model.eval()
    transforms = get_transforms(config['img_size'])
    
    temp_df = pd.DataFrame({
        'isic_id': isic_ids,
        'file_path': [f"{image_dir}/{isic_id}.jpg" for isic_id in isic_ids],
        'target': [0] * len(isic_ids)
    })
    
    dataset = ISICDataset(temp_df, transforms=transforms["valid"])
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, 
        num_workers=2, pin_memory=True
    )
    
    all_preds = []
    for batch in tqdm(dataloader, desc="Generating predictions"):
        images = batch['image'].to(config['device'], dtype=torch.float)
        outputs = model(images).squeeze()
        if outputs.dim() == 0:
            outputs = outputs.unsqueeze(0)
        all_preds.extend(outputs.cpu().numpy().tolist())
    
    return dict(zip(isic_ids, all_preds))


@torch.inference_mode()
def generate_image_predictions_from_hdf5(model, isic_ids, hdf5_path, config, batch_size=64):
    model.eval()
    transforms = get_transforms(config['img_size'])
    
    dataset = ISICDatasetHDF5(hdf5_path, isic_ids, transforms=transforms["valid"])
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, 
        num_workers=0, pin_memory=True
    )
    
    all_preds = []
    for batch in tqdm(dataloader, desc="Generating predictions from HDF5"):
        images = batch['image'].to(config['device'], dtype=torch.float)
        outputs = model(images).squeeze()
        if outputs.dim() == 0:
            outputs = outputs.unsqueeze(0)
        all_preds.extend(outputs.cpu().numpy().tolist())
    
    return dict(zip(isic_ids, all_preds))


def create_submission(df_subm, predictions, output_path):
    df_subm['target'] = predictions
    df_subm.to_csv(output_path)
    
    print(f"Saved: {output_path}")
    print(f"Stats: min={predictions.min():.4f}, max={predictions.max():.4f}, mean={predictions.mean():.4f}")
    
    return df_subm
