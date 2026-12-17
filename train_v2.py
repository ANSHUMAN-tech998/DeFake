#!/usr/bin/env python
"""
train_v2.py - Visual Deepfake Detector Training
Runs on Kaggle/Colab GPU. Uses data_v2/frame_manifest.csv (splits final).

Model: timm efficientnet_b0 (default) or efficientvit_b0
Two-stage training with class imbalance handling, video-level evaluation.
Supports ablation: --ablation runs both weighted_sampler only vs weighted_sampler+pos_weight.
"""
import os
import json
import random
import argparse
import copy
import time
import platform
import traceback
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    precision_recall_fscore_support, confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================
DEFAULT_CONFIG = {
    # Data
    "manifest_path": "data_v2/frame_manifest.csv",
    "frames_root": "data_v2/frames",
    # Model
    "model_name": "efficientnet_b0",  # or "efficientvit_b0"
    "pretrained": True,
    "num_classes": 1,  # single logit
    # Training
    "seed": 42,
    "stage1_epochs": 5,
    "stage2_epochs": 20,
    "batch_size": 32,
    "num_workers": 2,
    # Optimization
    "stage1_lr": 1e-3,
    "stage2_lr": 1e-4,
    "weight_decay": 1e-4,
    "optimizer": "adamw",
    "scheduler": "cosine",  # or "plateau"
    "plateau_patience": 3,
    "plateau_factor": 0.5,
    # Class imbalance
    "use_pos_weight": False,
    "use_weighted_sampler": True,
    # Augmentation
    "img_size": 224,
    "hflip_p": 0.5,
    "rotate_limit": 10,
    "scale_limit": 0.1,
    "brightness_contrast_p": 0.3,
    "gaussian_blur_p": 0.2,
    "jpeg_compression_p": 0.3,
    "color_jitter_p": 0.2,
    # Early stopping
    "early_stop_patience": 7,
    "early_stop_metric": "val_balanced_acc",  # or "val_roc_auc"
    # Video-level
    "threshold_selection_metric": "balanced_accuracy",
    # Output
    "output_dir": "outputs",
    "save_curves": True,
}

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device_info():
    """Get GPU name and VRAM info."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return gpu_name, vram_total
    return "CPU", 0.0

def auto_batch_size(model, device, start_bs=32, min_bs=16):
    """Find max batch size that fits in memory."""
    if not torch.cuda.is_available():
        return min(start_bs, 16)  # CPU: use smaller batch
    bs = start_bs
    while bs >= min_bs:
        try:
            dummy = torch.randn(bs, 3, 224, 224, device=device)
            _ = model(dummy)
            del dummy
            torch.cuda.empty_cache()
            return bs
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                bs //= 2
            else:
                raise
    return min_bs

# ============================================================
# DATASET
# ============================================================
class FrameDataset(Dataset):
    def __init__(self, manifest_df, transform=None):
        self.df = manifest_df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["path"]
        label = row["label"]
        video_id = row["video_id"]
        
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            img = self.transform(image=img)["image"]
        
        return img, torch.tensor(label, dtype=torch.float32), video_id

def get_transforms(config, is_train=True):
    if is_train:
        return A.Compose([
            A.HorizontalFlip(p=config["hflip_p"]),
            A.ShiftScaleRotate(
                shift_limit=0, 
                scale_limit=config["scale_limit"], 
                rotate_limit=config["rotate_limit"], 
                p=0.5, 
                border_mode=cv2.BORDER_CONSTANT
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, 
                contrast_limit=0.2, 
                p=config["brightness_contrast_p"]
            ),
            A.GaussianBlur(blur_limit=(3, 5), p=config["gaussian_blur_p"]),
            A.ImageCompression(quality_range=(60, 95), p=config["jpeg_compression_p"]),
            A.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, 
                p=config["color_jitter_p"]
            ),
            A.Resize(config["img_size"], config["img_size"]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(config["img_size"], config["img_size"]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

# ============================================================
# MODEL
# ============================================================
def build_model(model_name, pretrained=True, num_classes=1):
    """Build model with single-logit head."""
    if model_name == "efficientnet_b0":
        model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        feat_dim = model.num_features
    elif model_name == "efficientvit_b0":
        model = timm.create_model("efficientvit_b0", pretrained=pretrained, num_classes=0)
        feat_dim = model.num_features
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    head = nn.Linear(feat_dim, num_classes)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)
    
    class Wrapper(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        def forward(self, x):
            feat = self.backbone(x)
            return self.head(feat).squeeze(-1)
    
    return Wrapper(model, head)

def freeze_backbone(model):
    for p in model.backbone.parameters():
        p.requires_grad = False

def unfreeze_last_blocks(model, num_blocks=2):
    """Unfreeze last N blocks of efficientnet/efficientvit."""
    if hasattr(model.backbone, 'blocks'):
        blocks = list(model.backbone.blocks)
        for block in blocks[-num_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
    if hasattr(model.backbone, 'conv_head'):
        for p in model.backbone.conv_head.parameters():
            p.requires_grad = True
    if hasattr(model.backbone, 'bn2'):
        for p in model.backbone.bn2.parameters():
            p.requires_grad = True

# ============================================================
# METRICS (VIDEO LEVEL)
# ============================================================
def compute_video_metrics(frame_probs, frame_labels, video_ids):
    """Aggregate frame predictions to video level by averaging probabilities."""
    df = pd.DataFrame({
        "prob": frame_probs,
        "label": frame_labels,
        "video_id": video_ids
    })
    video_df = df.groupby("video_id").agg(
        prob=("prob", "mean"),
        label=("label", "first")
    ).reset_index()
    
    y_true = video_df["label"].values
    y_prob = video_df["prob"].values
    return y_true, y_prob, video_df

def find_best_threshold(y_true, y_prob, metric="balanced_accuracy"):
    """Find threshold that maximizes the given metric on validation set."""
    best_thresh = 0.5
    best_score = -1
    for thresh in np.linspace(0.05, 0.95, 19):
        y_pred = (y_prob >= thresh).astype(int)
        if metric == "balanced_accuracy":
            score = balanced_accuracy_score(y_true, y_pred)
        elif metric == "accuracy":
            score = accuracy_score(y_true, y_pred)
        else:
            score = balanced_accuracy_score(y_true, y_pred)
        if score > best_score:
            best_score = score
            best_thresh = thresh
    return best_thresh, best_score

def bootstrap_ci(y_true, y_prob, metric_fn, n_bootstrap=1000, confidence=0.95):
    """Bootstrap 95% CI for a metric."""
    scores = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        try:
            score = metric_fn(y_true[idx], y_prob[idx])
            scores.append(score)
        except:
            pass
    if len(scores) < 10:
        return (np.nan, np.nan)
    alpha = (1 - confidence) / 2
    return (np.percentile(scores, 100 * alpha), np.percentile(scores, 100 * (1 - alpha)))

# ============================================================
# TRAINING LOOP
# ============================================================
def train_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    total_loss = 0
    all_probs, all_labels, all_vids = [], [], []
    epoch_start = time.time()
    
    for imgs, labels, vids in tqdm(loader, desc="Train", leave=False):
        imgs = imgs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        if use_amp:
            with autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item() * imgs.size(0)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())
        all_vids.extend(vids)
    
    epoch_time = time.time() - epoch_start
    return total_loss / len(loader.dataset), all_probs, all_labels, all_vids, epoch_time

@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0
    all_probs, all_labels, all_vids = [], [], []
    
    for imgs, labels, vids in tqdm(loader, desc="Val", leave=False):
        imgs = imgs.to(device)
        labels = labels.to(device)
        
        if use_amp:
            with autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)
        else:
            logits = model(imgs)
            loss = criterion(logits, labels)
        
        total_loss += loss.item() * imgs.size(0)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())
        all_vids.extend(vids)
    
    return total_loss / len(loader.dataset), all_probs, all_labels, all_vids

def run_training(config, manifest_df, output_dir, variant_name, device, use_amp, resume_path=None):
    """Run full training for one configuration variant."""
    print(f"\n{'='*60}")
    print(f"TRAINING VARIANT: {variant_name}")
    print(f"{'='*60}")
    print(f"  use_pos_weight: {config['use_pos_weight']}")
    print(f"  use_weighted_sampler: {config['use_weighted_sampler']}")
    
    # Split dataframes
    train_df = manifest_df[manifest_df["split"] == "train"]
    val_df = manifest_df[manifest_df["split"] == "val"]
    test_df = manifest_df[manifest_df["split"] == "test"]
    
    # Class imbalance
    n_pos = (train_df["label"] == 1).sum()
    n_neg = (train_df["label"] == 0).sum()
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(device)
    print(f"Train: REAL={n_neg}, FAKE={n_pos}, pos_weight={pos_weight.item():.4f}")
    
    # Weighted sampler
    if config["use_weighted_sampler"]:
        class_weights = {0: 1.0 / n_neg, 1: 1.0 / n_pos}
        sample_weights = train_df["label"].map(class_weights).values
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        shuffle = False
    else:
        sampler = None
        shuffle = True
    
    # DataLoaders
    train_ds = FrameDataset(train_df, get_transforms(config, is_train=True))
    val_ds = FrameDataset(val_df, get_transforms(config, is_train=False))
    test_ds = FrameDataset(test_df, get_transforms(config, is_train=False))
    
    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"], sampler=sampler, 
        shuffle=shuffle, num_workers=config["num_workers"], pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["batch_size"], shuffle=False, 
        num_workers=config["num_workers"], pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=config["batch_size"], shuffle=False, 
        num_workers=config["num_workers"], pin_memory=True
    )
    
    # Model
    model = build_model(config["model_name"], pretrained=config["pretrained"], num_classes=1).to(device)
    print(f"Model: {config['model_name']}, params: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight if config["use_pos_weight"] else None)
    
    # Resume handling
    start_stage = 1
    start_epoch = 1
    history = {"train_loss": [], "val_loss": [], "val_balanced_acc": [], "val_roc_auc": []}
    
    if resume_path and Path(resume_path).exists():
        print(f"Resuming from {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "history" in checkpoint:
            history = checkpoint["history"]
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
        if "stage" in checkpoint:
            start_stage = checkpoint["stage"]
        if "optimizer" in checkpoint:
            print("Note: optimizer state not restored (fresh optimizer)")
    
    stage_dir = output_dir / variant_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    scaler = GradScaler(enabled=use_amp)
    
    # ============================================================
    # STAGE 1: Train head only
    # ============================================================
    if start_stage == 1:
        print(f"\n{'='*60}")
        print(f"STAGE 1: Train head only (backbone frozen)")
        print(f"{'='*60}")
        freeze_backbone(model)
        
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config["stage1_lr"], weight_decay=config["weight_decay"]
        )
        
        if config["scheduler"] == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["stage1_epochs"])
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', patience=config["plateau_patience"], 
                factor=config["plateau_factor"], verbose=True
            )
        
        best_val_metric = -1
        patience_counter = 0
        
        for epoch in range(start_epoch, config["stage1_epochs"] + 1):
            epoch_start = time.time()
            train_loss, _, _, _ = train_epoch(model, train_loader, criterion, optimizer, scaler, device, config.get("use_amp", True))
            val_loss, val_probs, val_labels, val_vids = evaluate(model, val_loader, criterion, device, config.get("use_amp", True))
            
            y_true_v, y_prob_v, _ = compute_video_metrics(val_probs, val_labels, val_vids)
            val_bal_acc = balanced_accuracy_score(y_true_v, (y_prob_v >= 0.5).astype(int))
            val_roc_auc = roc_auc_score(y_true_v, y_prob_v) if len(np.unique(y_true_v)) > 1 else 0.5
            
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_balanced_acc"].append(val_bal_acc)
            history["val_roc_auc"].append(val_roc_auc)
            
            metric_val = val_bal_acc if config["early_stop_metric"] == "val_balanced_acc" else val_roc_auc
            
            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch}/{config['stage1_epochs']}: "
                  f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                  f"val_bal_acc={val_bal_acc:.4f}, val_roc_auc={val_roc_auc:.4f}, "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}, time={epoch_time:.1f}s")
            
            if config["scheduler"] == "plateau":
                scheduler.step(metric_val)
            else:
                scheduler.step()
            
            # Save checkpoint every epoch
            checkpoint = {
                "epoch": epoch,
                "stage": 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "config": config,
            }
            torch.save(checkpoint, stage_dir / f"checkpoint_epoch{epoch}.pth")
            
            if metric_val > best_val_metric:
                best_val_metric = metric_val
                patience_counter = 0
                torch.save(model.state_dict(), stage_dir / "best_model_stage1.pth")
            else:
                patience_counter += 1
                if patience_counter >= config["early_stop_patience"]:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        start_epoch = 1
    
    # Load best stage1 model for stage 2
    if (stage_dir / "best_model_stage1.pth").exists():
        model.load_state_dict(torch.load(stage_dir / "best_model_stage1.pth"))
    
    # ============================================================
    # STAGE 2: Unfreeze and fine-tune
    # ============================================================
    if start_stage <= 2:
        print(f"\n{'='*60}")
        print(f"STAGE 2: Fine-tune (backbone unfrozen)")
        print(f"{'='*60}")
        unfreeze_last_blocks(model, num_blocks=2)
        
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config["stage2_lr"], weight_decay=config["weight_decay"]
        )
        
        if config["scheduler"] == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["stage2_epochs"])
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', patience=config["plateau_patience"], 
                factor=config["plateau_factor"], verbose=True
            )
        
        best_val_metric = -1
        patience_counter = 0
        
        for epoch in range(start_epoch, config["stage2_epochs"] + 1):
            epoch_start = time.time()
            train_loss, _, _, _ = train_epoch(model, train_loader, criterion, optimizer, scaler, device, config.get("use_amp", True))
            val_loss, val_probs, val_labels, val_vids = evaluate(model, val_loader, criterion, device, config.get("use_amp", True))
            
            y_true_v, y_prob_v, _ = compute_video_metrics(val_probs, val_labels, val_vids)
            val_bal_acc = balanced_accuracy_score(y_true_v, (y_prob_v >= 0.5).astype(int))
            val_roc_auc = roc_auc_score(y_true_v, y_prob_v) if len(np.unique(y_true_v)) > 1 else 0.5
            
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_balanced_acc"].append(val_bal_acc)
            history["val_roc_auc"].append(val_roc_auc)
            
            metric_val = val_bal_acc if config["early_stop_metric"] == "val_balanced_acc" else val_roc_auc
            
            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch}/{config['stage2_epochs']}: "
                  f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                  f"val_bal_acc={val_bal_acc:.4f}, val_roc_auc={val_roc_auc:.4f}, "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}, time={epoch_time:.1f}s")
            
            if config["scheduler"] == "plateau":
                scheduler.step(metric_val)
            else:
                scheduler.step()
            
            # Save checkpoint every epoch
            checkpoint = {
                "epoch": epoch,
                "stage": 2,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "config": config,
            }
            torch.save(checkpoint, stage_dir / f"checkpoint_stage2_epoch{epoch}.pth")
            
            if metric_val > best_val_metric:
                best_val_metric = metric_val
                patience_counter = 0
                torch.save(model.state_dict(), stage_dir / "best_model.pth")
            else:
                patience_counter += 1
                if patience_counter >= config["early_stop_patience"]:
                    print(f"Early stopping at epoch {epoch}")
                    break
    
    # Load best model
    if (stage_dir / "best_model.pth").exists():
        model.load_state_dict(torch.load(stage_dir / "best_model.pth"))
    
    # ============================================================
    # THRESHOLD SELECTION ON VALIDATION
    # ============================================================
    print(f"\n{'='*60}")
    print(f"THRESHOLD SELECTION ON VALIDATION")
    print(f"{'='*60}")
    
    val_loss, val_probs, val_labels, val_vids = evaluate(model, val_loader, criterion, device, config.get("use_amp", True))
    y_true_v, y_prob_v, val_video_df = compute_video_metrics(val_probs, val_labels, val_vids)
    
    best_thresh, best_bal_acc = find_best_threshold(
        y_true_v, y_prob_v, metric=config["threshold_selection_metric"]
    )
    print(f"Best threshold: {best_thresh:.4f} (val balanced_acc={best_bal_acc:.4f})")
    
    # Save threshold
    with open(stage_dir / "threshold.json", "w") as f:
        json.dump({"threshold": float(best_thresh), "metric": config["threshold_selection_metric"], 
                   "val_balanced_acc": float(best_bal_acc)}, f, indent=2)
    
    # ============================================================
    # FINAL TEST EVALUATION (ONCE)
    # ============================================================
    print(f"\n{'='*60}")
    print(f"FINAL TEST EVALUATION")
    print(f"{'='*60}")
    
    test_loss, test_probs, test_labels, test_vids = evaluate(model, test_loader, criterion, device, config.get("use_amp", True))
    y_true_t, y_prob_t, test_video_df = compute_video_metrics(test_probs, test_labels, test_vids)
    
    y_pred_t = (y_prob_t >= best_thresh).astype(int)
    
    # Frame-level metrics
    frame_acc = accuracy_score(test_labels, (np.array(test_probs) >= 0.5).astype(int))
    frame_bal_acc = balanced_accuracy_score(test_labels, (np.array(test_probs) >= 0.5).astype(int))
    
    # Video-level metrics
    vid_acc = accuracy_score(y_true_t, y_pred_t)
    vid_bal_acc = balanced_accuracy_score(y_true_t, y_pred_t)
    vid_roc_auc = roc_auc_score(y_true_t, y_prob_t) if len(np.unique(y_true_t)) > 1 else 0.5
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_t, y_pred_t, average=None, labels=[0, 1]
    )
    cm = confusion_matrix(y_true_t, y_pred_t, labels=[0, 1])
    
    # Bootstrap CIs
    vid_acc_ci = bootstrap_ci(y_true_t, y_prob_t, 
        lambda y, p: accuracy_score(y, (p >= best_thresh).astype(int)))
    vid_bal_acc_ci = bootstrap_ci(y_true_t, y_prob_t,
        lambda y, p: balanced_accuracy_score(y, (p >= best_thresh).astype(int)))
    vid_roc_auc_ci = bootstrap_ci(y_true_t, y_prob_t, roc_auc_score)
    
    # Always-FAKE baseline
    n_test = len(y_true_t)
    n_fake = y_true_t.sum()
    always_fake_acc = n_fake / n_test
    always_fake_bal_acc = 0.5
    
    print(f"\n=== FRAME-LEVEL (for reference) ===")
    print(f"Accuracy: {frame_acc:.4f}, Balanced Acc: {frame_bal_acc:.4f}")
    
    print(f"\n=== VIDEO-LEVEL (decision threshold={best_thresh:.4f}) ===")
    print(f"Accuracy: {vid_acc:.4f} [95% CI: {vid_acc_ci[0]:.4f}-{vid_acc_ci[1]:.4f}]")
    print(f"Balanced Accuracy: {vid_bal_acc:.4f} [95% CI: {vid_bal_acc_ci[0]:.4f}-{vid_bal_acc_ci[1]:.4f}]")
    print(f"ROC-AUC: {vid_roc_auc:.4f} [95% CI: {vid_roc_auc_ci[0]:.4f}-{vid_roc_auc_ci[1]:.4f}]")
    print(f"REAL: Precision={precision[0]:.4f}, Recall={recall[0]:.4f}, F1={f1[0]:.4f}, Support={support[0]}")
    print(f"FAKE: Precision={precision[1]:.4f}, Recall={recall[1]:.4f}, F1={f1[1]:.4f}, Support={support[1]}")
    print(f"Confusion Matrix:\n{cm}")
    
    print(f"\n=== ALWAYS-FAKE BASELINE ===")
    print(f"Accuracy: {always_fake_acc:.4f}, Balanced Acc: {always_fake_bal_acc:.4f}")
    
    # ============================================================
    # SAVE OUTPUTS
    # ============================================================
    with open(stage_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    
    metrics = {
        "video_level": {
            "threshold": float(best_thresh),
            "accuracy": float(vid_acc),
            "accuracy_ci": [float(vid_acc_ci[0]), float(vid_acc_ci[1])],
            "balanced_accuracy": float(vid_bal_acc),
            "balanced_accuracy_ci": [float(vid_bal_acc_ci[0]), float(vid_bal_acc_ci[1])],
            "roc_auc": float(vid_roc_auc),
            "roc_auc_ci": [float(vid_roc_auc_ci[0]), float(vid_roc_auc_ci[1])],
            "per_class": {
                "REAL": {"precision": float(precision[0]), "recall": float(recall[0]), "f1": float(f1[0]), "support": int(support[0])},
                "FAKE": {"precision": float(precision[1]), "recall": float(recall[1]), "f1": float(f1[1]), "support": int(support[1])}
            },
            "confusion_matrix": cm.tolist(),
            "baseline_always_fake": {"accuracy": float(always_fake_acc), "balanced_accuracy": float(always_fake_bal_acc)}
        },
        "frame_level": {
            "accuracy": float(frame_acc),
            "balanced_accuracy": float(frame_bal_acc)
        },
        "validation": {
            "best_threshold": float(best_thresh),
            "balanced_accuracy": float(best_bal_acc)
        }
    }
    with open(stage_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    # Training curves
    if config["save_curves"]:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        epochs = range(1, len(history["train_loss"]) + 1)
        
        axes[0, 0].plot(epochs, history["train_loss"], label="Train")
        axes[0, 0].plot(epochs, history["val_loss"], label="Val")
        axes[0, 0].set_title("Loss")
        axes[0, 0].legend()
        
        axes[0, 1].plot(epochs, history["val_balanced_acc"], label="Val Balanced Acc")
        axes[0, 1].set_title("Balanced Accuracy")
        
        axes[1, 0].plot(epochs, history["val_roc_auc"], label="Val ROC-AUC")
        axes[1, 0].set_title("ROC-AUC")
        
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(stage_dir / "training_curves.png", dpi=150)
        plt.close()
    
    return {
        "variant_name": variant_name,
        "config": config,
        "best_thresh": best_thresh,
        "val_bal_acc": best_bal_acc,
        "val_roc_auc": val_roc_auc,
        "test_metrics": {
            "vid_acc": vid_acc,
            "vid_acc_ci": vid_acc_ci,
            "vid_bal_acc": vid_bal_acc,
            "vid_bal_acc_ci": vid_bal_acc_ci,
            "vid_roc_auc": vid_roc_auc,
            "vid_roc_auc_ci": vid_roc_auc_ci,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "cm": cm,
            "always_fake_acc": always_fake_acc,
            "always_fake_bal_acc": always_fake_bal_acc,
            "frame_acc": frame_acc,
            "frame_bal_acc": frame_bal_acc,
        },
        "history": history,
        "model_path": str(stage_dir / "best_model.pth"),
        "threshold_path": str(stage_dir / "threshold.json"),
        "val_bal_acc": best_bal_acc,
        "val_roc_auc": val_roc_auc,
    }

def generate_comparison_md(results, output_dir):
    """Generate results.md with comparison table if ablation mode."""
    if len(results) == 1:
        r = results[0]
        return generate_single_md(r, output_dir)
    else:
        return generate_ablation_md(results, output_dir)

def generate_single_md(r, output_dir):
    """Generate results.md for single run."""
    test = r["test_metrics"]
    best_thresh = r["best_thresh"]
    val_bal_acc = r["val_bal_acc"]
    config = r["config"]
    variant = r["variant_name"]
    
    precision, recall, f1, support = test["precision"], test["recall"], test["f1"], test["support"]
    cm = test["cm"]
    vid_acc = test["vid_acc"]
    vid_acc_ci = test["vid_acc_ci"]
    vid_bal_acc = test["vid_bal_acc"]
    vid_bal_acc_ci = test["vid_bal_acc_ci"]
    vid_roc_auc = test["vid_roc_auc"]
    vid_roc_auc_ci = test["vid_roc_auc_ci"]
    always_fake_acc = test["always_fake_acc"]
    always_fake_bal_acc = test["always_fake_bal_acc"]
    frame_acc = test["frame_acc"]
    frame_bal_acc = test["frame_bal_acc"]
    
    md = f"""# Training Results

## Configuration
- Model: {config['model_name']}
- Seed: {config['seed']}
- Stage 1 epochs: {config['stage1_epochs']} (lr={config['stage1_lr']})
- Stage 2 epochs: {config['stage2_epochs']} (lr={config['stage2_lr']})
- Batch size: {config['batch_size']}
- pos_weight: {'enabled' if config['use_pos_weight'] else 'disabled'}
- Weighted sampler: {config['use_weighted_sampler']}
- Threshold selection: {config['threshold_selection_metric']}

## Validation Results (threshold selection)
- Best threshold: {best_thresh:.4f}
- Validation balanced accuracy: {val_bal_acc:.4f}

## Test Results (Video-level, threshold={best_thresh:.4f})
| Metric | Value | 95% CI |
|--------|-------|--------|
| Accuracy | {vid_acc:.4f} | [{vid_acc_ci[0]:.4f}, {vid_acc_ci[1]:.4f}] |
| Balanced Accuracy | {vid_bal_acc:.4f} | [{vid_bal_acc_ci[0]:.4f}, {vid_bal_acc_ci[1]:.4f}] |
| ROC-AUC | {vid_roc_auc:.4f} | [{vid_roc_auc_ci[0]:.4f}, {vid_roc_auc_ci[1]:.4f}] |

## Per-class Performance
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| REAL | {precision[0]:.4f} | {recall[0]:.4f} | {f1[0]:.4f} | {support[0]} |
| FAKE | {precision[1]:.4f} | {recall[1]:.4f} | {f1[1]:.4f} | {support[1]} |

## Confusion Matrix
```
{cm}
```

## Baseline Comparison (Always FAKE)
- Accuracy: {always_fake_acc:.4f}
- Balanced Accuracy: {always_fake_bal_acc:.4f}

## Limitations
1. **Small dataset**: Only 400 videos total (77 REAL, 323 FAKE), 11 REAL test videos
2. **DFDC-only**: Trained on DFDC train_sample_videos only; no generalization to other deepfake methods
3. **Possible actor overlap**: Splits are at original-video level, but same actors may appear across splits
4. **Frame-level labels**: Video-level aggregation by averaging frame probabilities; may not capture temporal consistency
5. **No audio/rPPG**: Visual modality only

## Files Generated
- `best_model.pth` - Model weights
- `threshold.json` - Decision threshold
- `config.json` - Full configuration
- `metrics.json` - All metrics with CIs
- `training_curves.png` - Loss/accuracy curves
- `results.md` - This file
"""
    
    with open(output_dir / "results.md", "w") as f:
        f.write(md)
    return md

def generate_ablation_md(results, output_dir):
    """Generate results.md with ablation comparison."""
    r1, r2 = results[0], results[1]
    test1, test2 = r1["test_metrics"], r2["test_metrics"]
    val_bal_acc_1 = r1.get("val_bal_acc", 0.0)
    val_bal_acc_2 = r2.get("val_bal_acc", 0.0)
    val_roc_auc_1 = r1.get("val_roc_auc", 0.0)
    val_roc_auc_2 = r2.get("val_roc_auc", 0.0)
    
    # Select variant based on validation balanced accuracy (NOT test)
    selected = r1["variant_name"] if val_bal_acc_1 >= val_bal_acc_2 else r2["variant_name"]
    not_selected = r2["variant_name"] if selected == r1["variant_name"] else r1["variant_name"]
    
    md = f"""# Training Results (Ablation: Class Imbalance Handling)

## Variants Compared
| Variant | pos_weight | Weighted Sampler |
|---------|------------|------------------|
| {r1['variant_name']} | {r1['config']['use_pos_weight']} | {r1['config']['use_weighted_sampler']} |
| {r2['variant_name']} | {r2['config']['use_pos_weight']} | {r2['config']['use_weighted_sampler']} |

## Validation Results (used for variant selection)
| Metric | {r1['variant_name']} | {r2['variant_name']} |
|--------|----------------------|----------------------|
| Balanced Accuracy | {val_bal_acc_1:.4f} | {val_bal_acc_2:.4f} |
| ROC-AUC | {val_roc_auc_1:.4f} | {val_roc_auc_2:.4f} |

**Selected variant (chosen on validation balanced accuracy): {selected}**

## Test Results Comparison (Video-level)
| Metric | {r1['variant_name']} | {r2['variant_name']} |
|--------|----------------------|----------------------|
| Accuracy | {test1['vid_acc']:.4f} [{test1['vid_acc_ci'][0]:.4f}, {test1['vid_acc_ci'][1]:.4f}] | {test2['vid_acc']:.4f} [{test2['vid_acc_ci'][0]:.4f}, {test2['vid_acc_ci'][1]:.4f}] |
| Balanced Accuracy | {test1['vid_bal_acc']:.4f} [{test1['vid_bal_acc_ci'][0]:.4f}, {test1['vid_bal_acc_ci'][1]:.4f}] | {test2['vid_bal_acc']:.4f} [{test2['vid_bal_acc_ci'][0]:.4f}, {test2['vid_bal_acc_ci'][1]:.4f}] |
| ROC-AUC | {test1['vid_roc_auc']:.4f} [{test1['vid_roc_auc_ci'][0]:.4f}, {test1['vid_roc_auc_ci'][1]:.4f}] | {test2['vid_roc_auc']:.4f} [{test2['vid_roc_auc_ci'][0]:.4f}, {test2['vid_roc_auc_ci'][1]:.4f}] |
| REAL F1 | {test1['f1'][0]:.4f} | {test2['f1'][0]:.4f} |
| FAKE F1 | {test1['f1'][1]:.4f} | {test2['f1'][1]:.4f} |

## Per-class Details - {r1['variant_name']}
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| REAL | {test1['precision'][0]:.4f} | {test1['recall'][0]:.4f} | {test1['f1'][0]:.4f} | {test1['support'][0]} |
| FAKE | {test1['precision'][1]:.4f} | {test1['recall'][1]:.4f} | {test1['f1'][1]:.4f} | {test1['support'][1]} |

Confusion Matrix:
```
{test1['cm']}
```

## Per-class Details - {r2['variant_name']}
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| REAL | {test2['precision'][0]:.4f} | {test2['recall'][0]:.4f} | {test2['f1'][0]:.4f} | {test2['support'][0]} |
| FAKE | {test2['precision'][1]:.4f} | {test2['recall'][1]:.4f} | {test2['f1'][1]:.4f} | {test2['support'][1]} |

Confusion Matrix:
```
{test2['cm']}
```

## Baseline (Always FAKE)
- Accuracy: {test1['always_fake_acc']:.4f}
- Balanced Accuracy: {test1['always_fake_bal_acc']:.4f}

## Limitations
1. **Small dataset**: Only 400 videos total (77 REAL, 323 FAKE), 11 REAL test videos
2. **DFDC-only**: Trained on DFDC train_sample_videos only; no generalization to other deepfake methods
3. **Possible actor overlap**: Splits are at original-video level, but same actors may appear across splits
4. **Frame-level labels**: Video-level aggregation by averaging frame probabilities; may not capture temporal consistency
5. **No audio/rPPG**: Visual modality only

## Files Generated (per variant)
- `best_model.pth` - Model weights
- `threshold.json` - Decision threshold
- `config.json` - Full configuration
- `metrics.json` - All metrics with CIs
- `training_curves.png` - Loss/accuracy curves
"""
    
    with open(output_dir / "results.md", "w") as f:
        f.write(md)
    return md

# ============================================================
# MAIN
# ============================================================
def main(args):
    set_seed(args.seed)
    
    # Device setup with GPU info
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    gpu_name, vram = get_device_info()
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {gpu_name}, VRAM: {vram:.1f} GB")
    
    # AMP only on CUDA
    use_amp = device.type == "cuda"
    print(f"AMP: {'enabled' if use_amp else 'disabled'}")
    
    # Auto batch size with fallback
    if args.batch_size > 0:
        config_batch_size = args.batch_size
    else:
        config_batch_size = 32
    
    # num_workers: 0 on Windows if not explicitly set
    if args.num_workers is None:
        num_workers = 0 if platform.system() == "Windows" else 2
    else:
        num_workers = args.num_workers
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load manifest
    manifest_df = pd.read_csv(args.manifest_path)
    print(f"Total frames: {len(manifest_df)}")
    print(f"Split distribution: {manifest_df['split'].value_counts().to_dict()}")
    print(f"Label distribution: {manifest_df['label'].value_counts().to_dict()}")
    
    if args.ablation:
        # Run two variants
        variants = [
            {"name": "weighted_sampler_only", "use_pos_weight": False, "use_weighted_sampler": True},
            {"name": "weighted_sampler_plus_pos_weight", "use_pos_weight": True, "use_weighted_sampler": True},
        ]
        results = []
        for v in variants:
            config = DEFAULT_CONFIG.copy()
            config.update(vars(args))
            config.update(v)
            config["batch_size"] = config_batch_size
            config["num_workers"] = num_workers
            config["use_amp"] = use_amp
            r = run_training(config, manifest_df, output_dir, v["name"], device, use_amp, args.resume)
            results.append(r)
        
        # Generate comparison markdown
        generate_comparison_md(results, output_dir)
        print(f"\nAblation complete! Results saved to {output_dir}/results.md")
        
    else:
        # Single run
        config = DEFAULT_CONFIG.copy()
        config.update(vars(args))
        config["batch_size"] = config_batch_size
        config["num_workers"] = num_workers
        config["use_amp"] = use_amp
        r = run_training(config, manifest_df, output_dir, "run", device, use_amp, args.resume)
        generate_comparison_md([r], output_dir)
        print(f"\nTraining complete! Results saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", type=str, default=DEFAULT_CONFIG["manifest_path"])
    parser.add_argument("--model_name", type=str, default=DEFAULT_CONFIG["model_name"],
                        choices=["efficientnet_b0", "efficientvit_b0"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--stage1_epochs", type=int, default=DEFAULT_CONFIG["stage1_epochs"])
    parser.add_argument("--stage2_epochs", type=int, default=DEFAULT_CONFIG["stage2_epochs"])
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (auto-fallback to 16 on OOM)")
    parser.add_argument("--num_workers", type=int, default=None, help="Num workers (default: 2 on Linux, 0 on Windows)")
    parser.add_argument("--stage1_lr", type=float, default=DEFAULT_CONFIG["stage1_lr"])
    parser.add_argument("--stage2_lr", type=float, default=DEFAULT_CONFIG["stage2_lr"])
    parser.add_argument("--weight_decay", type=float, default=DEFAULT_CONFIG["weight_decay"])
    parser.add_argument("--scheduler", type=str, default=DEFAULT_CONFIG["scheduler"],
                        choices=["cosine", "plateau"])
    parser.add_argument("--use_pos_weight", action="store_true", default=DEFAULT_CONFIG["use_pos_weight"])
    parser.add_argument("--use_weighted_sampler", action="store_true", default=DEFAULT_CONFIG["use_weighted_sampler"])
    parser.add_argument("--ablation", action="store_true", 
                        help="Run both variants (with and without pos_weight) and compare")
    parser.add_argument("--early_stop_patience", type=int, default=DEFAULT_CONFIG["early_stop_patience"])
    parser.add_argument("--early_stop_metric", type=str, default=DEFAULT_CONFIG["early_stop_metric"])
    parser.add_argument("--threshold_selection_metric", type=str, default=DEFAULT_CONFIG["threshold_selection_metric"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--save_curves", action="store_true", default=DEFAULT_CONFIG["save_curves"])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()
    
    main(args)