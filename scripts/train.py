"""Main training script."""

import os
import sys
import glob
import pandas as pd
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.config import CONFIG
from src.models import build_model
from src.losses import get_criterion
from src.trainer import run_training
from src.utils import set_seed, create_folds, prepare_loaders, get_scheduler, load_best_model


def main():
    set_seed(CONFIG['seed'])
    
    os.chdir(CONFIG['work_dir'])
    print(f"Working directory: {CONFIG['work_dir']}")
    
    os.makedirs("checkpoints", exist_ok=True)
    
    train_images = sorted(glob.glob(f"{CONFIG['train_dir']}/*.jpg"))
    df = pd.read_csv(CONFIG['train_metadata_path'])
    
    print(f"Original shape: {df.shape}, Positive cases: {df.target.sum()}")
    
    # Downsampling negative cases (1:20 ratio)
    df_positive = df[df["target"] == 1].reset_index(drop=True)
    df_negative = df[df["target"] == 0].reset_index(drop=True)
    df = pd.concat([df_positive, df_negative.iloc[:df_positive.shape[0] * 20, :]])
    
    print(f"After downsampling: {df.shape}, Positive cases: {df.target.sum()}")
    
    df['file_path'] = df['isic_id'].apply(lambda x: str(CONFIG['train_dir'] / f"{x}.jpg"))
    df = df[df["file_path"].isin(train_images)].reset_index(drop=True)
    
    df = create_folds(df, n_fold=CONFIG['n_fold'])
    
    # Update T_max for scheduler
    CONFIG['T_max'] = (
        df.shape[0] * (CONFIG["n_fold"] - 1) * CONFIG['epochs'] 
        // CONFIG['train_batch_size'] // CONFIG["n_fold"]
    )
    print(f"T_max: {CONFIG['T_max']}")
    
    train_loader, valid_loader = prepare_loaders(df, fold=CONFIG["fold"], config=CONFIG)
    print(f"Train batches: {len(train_loader)}, Valid batches: {len(valid_loader)}")
    
    model = build_model(CONFIG)
    print(f"Model: {CONFIG['model_name']}")
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    scheduler = get_scheduler(optimizer, CONFIG)
    
    criterion = get_criterion(CONFIG)
    
    if CONFIG['load_saved_model'] and load_best_model(model, CONFIG, CONFIG['saved_model_path']):
        history = pd.read_csv("history.csv") if os.path.exists("history.csv") else pd.DataFrame()
    else:
        model, history = run_training(
            model, optimizer, scheduler, train_loader, valid_loader,
            criterion, CONFIG, CONFIG['epochs'], CONFIG.get('early_stopping_patience', 10)
        )
        history_df = pd.DataFrame(history)
        history_df.to_csv("history.csv", index=False)
        print("Training history saved to history.csv")


if __name__ == "__main__":
    main()
