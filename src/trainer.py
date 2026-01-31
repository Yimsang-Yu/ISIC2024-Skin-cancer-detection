"""Training and validation functions."""

import gc
import copy
import time
import numpy as np
import torch
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import roc_auc_score

from colorama import Fore, Style
b_ = Fore.BLUE
sr_ = Style.RESET_ALL


def rand_bbox(size, lam):
    """Generate random bounding box for CutMix."""
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2


def partial_auc_score(y_true, y_score, min_tpr=0.80):
    """
    Calculate partial AUC at given min_tpr threshold.
    
    This is the competition metric for ISIC 2024.
    """
    max_fpr = abs(1 - min_tpr)
    v_gt = np.abs(np.array(y_true) - 1)
    v_pred = 1.0 - np.array(y_score)
    partial_auc_scaled = roc_auc_score(v_gt, v_pred, max_fpr=max_fpr)
    partial_auc = (
        0.5 * max_fpr**2 + 
        (max_fpr - 0.5 * max_fpr**2) / (1.0 - 0.5) * (partial_auc_scaled - 0.5)
    )
    return partial_auc


def train_one_epoch(model, optimizer, scheduler, dataloader, criterion, config, epoch):
    model.train()
    device = config['device']
    dataset_size = 0
    running_loss = 0.0
    all_targets, all_outputs = [], []
    
    bar = tqdm(enumerate(dataloader), total=len(dataloader))
    for step, data in bar:
        images = data['image'].to(device, dtype=torch.float)
        targets = data['target'].to(device, dtype=torch.float)
        batch_size = images.size(0)
        
        # CutMix augmentation
        if np.random.rand() < config.get('cutmix_prob', 0.0) and batch_size > 1:
            lam = np.random.beta(config['cutmix_alpha'], config['cutmix_alpha'])
            rand_index = torch.randperm(batch_size).to(device)
            target_a, target_b = targets, targets[rand_index]
            
            bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
            images[:, :, bbx1:bbx2, bby1:bby2] = images[rand_index, :, bbx1:bbx2, bby1:bby2]
            lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size()[-1] * images.size()[-2]))
            
            outputs = model(images).squeeze()
            loss = criterion(outputs, target_a) * lam + criterion(outputs, target_b) * (1. - lam)
        else:
            outputs = model(images).squeeze()
            loss = criterion(outputs, targets)

        loss = loss / config['n_accumulate']
        loss.backward()
    
        if (step + 1) % config['n_accumulate'] == 0:
            optimizer.step()
            optimizer.zero_grad()
            if scheduler is not None:
                scheduler.step()

        all_targets.extend(targets.detach().cpu().numpy().tolist())
        all_outputs.extend(outputs.detach().cpu().numpy().tolist())
        
        running_loss += loss.item() * batch_size
        dataset_size += batch_size
        epoch_loss = running_loss / dataset_size
        
        epoch_metric = (
            partial_auc_score(all_targets, all_outputs) 
            if len(np.unique(all_targets)) >= 2 else float('nan')
        )
        bar.set_postfix(
            Epoch=epoch, Train_Loss=epoch_loss, 
            Train_pAUC=epoch_metric, LR=optimizer.param_groups[0]['lr']
        )
    
    if (step + 1) % config['n_accumulate'] != 0:
        optimizer.step()
        optimizer.zero_grad()
    
    gc.collect()
    epoch_metric = (
        partial_auc_score(all_targets, all_outputs) 
        if len(np.unique(all_targets)) >= 2 else float('nan')
    )
    return epoch_loss, epoch_metric


@torch.inference_mode()
def valid_one_epoch(model, dataloader, criterion, config, epoch, current_lr=None):
    model.eval()
    device = config['device']
    dataset_size = 0
    running_loss = 0.0
    all_targets, all_outputs = [], []
    
    bar = tqdm(enumerate(dataloader), total=len(dataloader))
    for step, data in bar:
        images = data['image'].to(device, dtype=torch.float)
        targets = data['target'].to(device, dtype=torch.float)
        batch_size = images.size(0)

        outputs = model(images).squeeze()
        loss = criterion(outputs, targets)

        all_targets.extend(targets.detach().cpu().numpy().tolist())
        all_outputs.extend(outputs.detach().cpu().numpy().tolist())

        running_loss += loss.item() * batch_size
        dataset_size += batch_size
        epoch_loss = running_loss / dataset_size
        
        epoch_metric = (
            partial_auc_score(all_targets, all_outputs) 
            if len(np.unique(all_targets)) >= 2 else float('nan')
        )
        bar.set_postfix(
            Epoch=epoch, Valid_Loss=epoch_loss, 
            Valid_pAUC=epoch_metric, LR=current_lr or 0.0
        )
    
    gc.collect()
    epoch_metric = (
        partial_auc_score(all_targets, all_outputs) 
        if len(np.unique(all_targets)) >= 2 else float('nan')
    )
    return epoch_loss, epoch_metric


def run_training(model, optimizer, scheduler, train_loader, valid_loader, 
                 criterion, config, num_epochs, early_stopping_patience=10):
    if torch.cuda.is_available():
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name()}\n")
    
    start = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_epoch_metric = -np.inf
    history = defaultdict(list)
    epochs_no_improve = 0
    
    for epoch in range(1, num_epochs + 1):
        gc.collect()
        
        train_loss, train_metric = train_one_epoch(
            model, optimizer, scheduler, train_loader, criterion, config, epoch
        )
        
        current_lr = optimizer.param_groups[0]['lr']
        val_loss, val_metric = valid_one_epoch(
            model, valid_loader, criterion, config, epoch, current_lr
        )
    
        history['Train Loss'].append(train_loss)
        history['Valid Loss'].append(val_loss)
        history['Train pAUC'].append(train_metric)
        history['Valid pAUC'].append(val_metric)
        history['lr'].append(scheduler.get_lr()[0])

        train_str = f"{train_metric:.4f}" if np.isfinite(train_metric) else "nan"
        valid_str = f"{val_metric:.4f}" if np.isfinite(val_metric) else "nan"
        print(f"Train pAUC: {train_str} | Valid pAUC: {valid_str}")
        
        if best_epoch_metric < val_metric:
            print(f"{b_}Validation pAUC Improved ({best_epoch_metric:.4f} ---> {val_metric:.4f})")
            best_epoch_metric = val_metric
            best_model_wts = copy.deepcopy(model.state_dict())
            path = f"checkpoints/pAUC{val_metric:.4f}_Loss{val_loss:.4f}_epoch{epoch}.bin"
            torch.save(model.state_dict(), path)
            print(f"Model Saved{sr_}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s)")
            
        if epochs_no_improve >= early_stopping_patience:
            print(f"\n{b_}Early stopping triggered after {epoch} epochs{sr_}")
            break
            
        print()
    
    elapsed = time.time() - start
    print(f"Training complete in {elapsed//3600:.0f}h {(elapsed%3600)//60:.0f}m {elapsed%60:.0f}s")
    print(f"Best pAUC: {best_epoch_metric:.4f}")
    
    model.load_state_dict(best_model_wts)
    return model, dict(history)
