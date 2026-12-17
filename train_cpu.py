#!/usr/bin/env python
"""
train_cpu.py - CPU-friendly training for visual deepfake detector.
Two modes:
  --mode features: Extract frozen backbone embeddings and cache to disk
  --mode train: Train head (LogisticRegression / MLP) on cached features

Usage:
  # Extract features once
  python train_cpu.py --mode features --model efficientnet_b0 --frames_per_video 16

  # Train head on cached features
  python train_cpu.py --mode train --model efficientnet_b0 --head mlp --frames_per_video 16
"""
import os
import json
import random
import argparse
import time
import platform
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import autocast
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    precision_recall_fscore_support, confusion_matrix
)
from sklearn.utils.class_weight import compute_sample_weight
import joblib

# ============================================================
# CONFIGURATION
# ============================================================
DEFAULT_CONFIG = {
    # Data
    "manifest_path": "data_v2/frame_manifest.csv",
    "frames_root": "data_v2/frames",
    "cache_dir": "data_v2/cache",
    # Model
    "model_name": "efficientnet_b0",
    "pretrained": True,
    # Feature extraction
    "frames_per_video": 16,
    "batch_size": 32,
    "img_size": 224,
    # Head training
    "head": "mlp",  # or "logreg"
    "mlp_hidden": 256,
    "mlp_lr": 1e-3,
    "mlp_epochs": 50,
    "mlp_weight_decay": 1e-4,
    "logreg_C": 1.0,
    "logreg_max_iter": 1000,
    "class_weight": "balanced",  # or None
    # Evaluation
    "threshold_selection_metric": "balanced_accuracy",  # or "roc_auc"
    "n_bootstrap": 1000,
    # System
    "device": "auto",
    "num_workers": None,
    "seed": 42,
    "save_curves": True,
    "output_dir": "outputs",
}

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

# ============================================================
# DATASET FOR FEATURE EXTRACTION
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

def get_transforms(config, is_train=False):
    """No augmentation for feature extraction - just resize + normalize."""
    return A.Compose([
        A.Resize(config["img_size"], config["img_size"]),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

# ============================================================
# BACKBONE
# ============================================================
def build_backbone(model_name, pretrained=True):
    """Build feature extractor (backbone only, no head)."""
    if model_name == "efficientnet_b0":
        model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
        feat_dim = model.num_features
    elif model_name == "efficientvit_b0":
        model = timm.create_model("efficientvit_b0", pretrained=pretrained, num_classes=0)
        feat_dim = model.num_features
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, feat_dim

# ============================================================
# FEATURE EXTRACTION
# ============================================================
def extract_features(config, manifest_df, backbone, device, cache_dir, split):
    """Extract and cache features for a split."""
    split_df = manifest_df[manifest_df["split"] == split]
    if len(split_df) == 0:
        return None, None, None
    
    cache_path = cache_dir / f"features_{split}.npz"
    if cache_path.exists():
        print(f"Loading cached features for {split} from {cache_path}")
        data = np.load(cache_path)
        return data["features"], data["labels"], data["video_ids"]
    
    # Build dataset
    transform = get_transforms(config, is_train=False)
    ds = FrameDataset(split_df, transform)
    loader = DataLoader(
        ds, batch_size=config["batch_size"], shuffle=False,
        num_workers=config["num_workers"], pin_memory=False
    )
    
    backbone.to(device)
    backbone.eval()
    
    all_features = []
    all_labels = []
    all_video_ids = []
    
    with torch.no_grad():
        for imgs, labels, vids in tqdm(loader, desc=f"Extract {split}", leave=False):
            imgs = imgs.to(device)
            feats = backbone(imgs).cpu().numpy()
            all_features.append(feats)
            all_labels.append(labels.numpy())
            all_video_ids.extend(vids)
    
    features = np.vstack(all_features)
    labels = np.concatenate(all_labels)
    video_ids = np.array(all_video_ids)
    
    # Save cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=features, labels=labels, video_ids=video_ids)
    print(f"Cached {split}: features={features.shape}, labels={labels.shape}")
    
    return features, labels, video_ids

# ============================================================
# HEAD MODELS
# ============================================================
def build_head(config, feat_dim, device):
    if config["head"] == "logreg":
        clf = LogisticRegression(
            C=config["logreg_C"],
            max_iter=config["logreg_max_iter"],
            class_weight=config["class_weight"],
            solver="lbfgs",
            random_state=config["seed"],
            n_jobs=-1
        )
        return clf, "sklearn"
    elif config["head"] == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(config["mlp_hidden"],),
            activation="relu",
            alpha=config["mlp_weight_decay"],
            learning_rate_init=config["mlp_lr"],
            max_iter=config["mlp_epochs"],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=config["seed"],
        )
        return clf, "sklearn"
    else:
        raise ValueError(f"Unknown head: {config['head']}")

# ============================================================
# VIDEO-LEVEL METRICS
# ============================================================
def compute_video_metrics(frame_probs, frame_labels, video_ids):
    df = pd.DataFrame({"prob": frame_probs, "label": frame_labels, "video_id": video_ids})
    video_df = df.groupby("video_id").agg(prob=("prob", "mean"), label=("label", "first")).reset_index()
    return video_df["label"].values, video_df["prob"].values, video_df

def find_best_threshold(y_true, y_prob, metric="balanced_accuracy"):
    best_thresh = 0.5
    best_score = -1
    for thresh in np.linspace(0.05, 0.95, 19):
        y_pred = (y_prob >= thresh).astype(int)
        if metric == "balanced_accuracy":
            score = balanced_accuracy_score(y_true, y_pred)
        elif metric == "roc_auc":
            score = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
        else:
            score = balanced_accuracy_score(y_true, y_pred)
        if score > best_score:
            best_score = score
            best_thresh = thresh
    return best_thresh, best_score

def bootstrap_ci(y_true, y_prob, metric_fn, n_bootstrap=1000, confidence=0.95):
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
# MAIN MODES
# ============================================================
def mode_features(config, manifest_df, backbone, device, cache_dir):
    """Extract and cache features for all splits."""
    print(f"\n{'='*60}")
    print(f"MODE: FEATURE EXTRACTION")
    print(f"{'='*60}")
    print(f"Model: {config['model_name']}")
    print(f"Frames per video: {config['frames_per_video']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Device: {device}")
    
    for split in ["train", "val", "test"]:
        extract_features(config, manifest_df, backbone, device, cache_dir, split)
    
    print("\nFeature extraction complete!")

def mode_train(config, manifest_df, cache_dir, device, output_dir):
    """Train head on cached features."""
    print(f"\n{'='*60}")
    print(f"MODE: HEAD TRAINING")
    print(f"{'='*60}")
    print(f"Head: {config['head']}")
    print(f"Class weight: {config['class_weight']}")
    print(f"Threshold selection: {config['threshold_selection_metric']}")
    
    # Load cached features
    print("Loading cached features...")
    train_data = np.load(cache_dir / "features_train.npz")
    val_data = np.load(cache_dir / "features_val.npz")
    test_data = np.load(cache_dir / "features_test.npz")
    
    X_train, y_train, vid_train = train_data["features"], train_data["labels"], train_data["video_ids"]
    X_val, y_val, vid_val = val_data["features"], val_data["labels"], val_data["video_ids"]
    X_test, y_test, vid_test = test_data["features"], test_data["labels"], test_data["video_ids"]
    
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Standardize features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    
    # Build head
    clf, clf_type = build_head(config, X_train.shape[1], device)
    
    # Train with class weighting
    if config["class_weight"] == "balanced":
        # Use sample weights for sklearn models
        from sklearn.utils.class_weight import compute_sample_weight
        sample_weight = compute_sample_weight("balanced", y_train)
    else:
        sample_weight = None
    
    print(f"\nTraining {config['head'].upper()} head...")
    start = time.time()
    if clf_type == "sklearn":
        clf.fit(X_train_s, y_train, sample_weight=sample_weight)
    train_time = time.time() - start
    print(f"Training time: {train_time:.1f}s")
    
    # Predictions
    val_probs = clf.predict_proba(X_val_s)[:, 1]
    test_probs = clf.predict_proba(X_test_s)[:, 1]
    
    # Video-level metrics
    y_true_val, y_prob_val, _ = compute_video_metrics(val_probs, y_val, vid_val)
    y_true_test, y_prob_test, _ = compute_video_metrics(test_probs, y_test, vid_test)
    
    # Threshold selection on VALIDATION
    best_thresh, best_val_score = find_best_threshold(
        y_true_val, y_prob_val, metric=config["threshold_selection_metric"]
    )
    print(f"\nBest threshold (val {config['threshold_selection_metric']}): {best_thresh:.4f}")
    print(f"Val score at threshold: {best_val_score:.4f}")
    
    # Save threshold
    threshold_path = output_dir / "threshold.json"
    with open(threshold_path, "w") as f:
        json.dump({"threshold": float(best_thresh), "metric": config["threshold_selection_metric"], "val_score": float(best_val_score)}, f, indent=2)
    
    # Test evaluation with selected threshold
    y_pred_test = (y_prob_test >= best_thresh).astype(int)
    
    vid_acc = accuracy_score(y_true_test, y_pred_test)
    vid_bal_acc = balanced_accuracy_score(y_true_test, y_pred_test)
    vid_roc_auc = roc_auc_score(y_true_test, y_prob_test) if len(np.unique(y_true_test)) > 1 else 0.5
    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_test, y_pred_test, average=None, labels=[0, 1]
    )
    cm = confusion_matrix(y_true_test, y_pred_test, labels=[0, 1])
    
    # Bootstrap CIs
    vid_acc_ci = bootstrap_ci(y_true_test, y_prob_test, lambda y, p: accuracy_score(y, (p >= best_thresh).astype(int)), config["n_bootstrap"])
    vid_bal_acc_ci = bootstrap_ci(y_true_test, y_prob_test, lambda y, p: balanced_accuracy_score(y, (p >= best_thresh).astype(int)), config["n_bootstrap"])
    vid_roc_auc_ci = bootstrap_ci(y_true_test, y_prob_test, roc_auc_score, config["n_bootstrap"])
    
    # Always-FAKE baseline
    n_test = len(y_true_test)
    n_fake = y_true_test.sum()
    always_fake_acc = n_fake / n_test
    always_fake_bal_acc = 0.5
    
    # Print results
    print(f"\n=== TEST RESULTS (Video-level, threshold={best_thresh:.4f}) ===")
    print(f"Accuracy: {vid_acc:.4f} [95% CI: {vid_acc_ci[0]:.4f}-{vid_acc_ci[1]:.4f}]")
    print(f"Balanced Accuracy: {vid_bal_acc:.4f} [95% CI: {vid_bal_acc_ci[0]:.4f}-{vid_bal_acc_ci[1]:.4f}]")
    print(f"ROC-AUC: {vid_roc_auc:.4f} [95% CI: {vid_roc_auc_ci[0]:.4f}-{vid_roc_auc_ci[1]:.4f}]")
    print(f"REAL: Precision={precision[0]:.4f}, Recall={recall[0]:.4f}, F1={f1[0]:.4f}, Support={support[0]}")
    print(f"FAKE: Precision={precision[1]:.4f}, Recall={recall[1]:.4f}, F1={f1[1]:.4f}, Support={support[1]}")
    print(f"Confusion Matrix:\n{cm}")
    print(f"\n=== ALWAYS-FAKE BASELINE ===")
    print(f"Accuracy: {always_fake_acc:.4f}, Balanced Acc: {always_fake_bal_acc:.4f}")
    
    # Save results.md
    output_dir.mkdir(parents=True, exist_ok=True)
    results_md = f"""# CPU Training Results (Backbone Frozen)

## Configuration
- Model: {config['model_name']} (frozen pretrained backbone)
- Head: {config['head'].upper()}
- Frames per video: {config['frames_per_video']}
- Class weight: {config['class_weight']}
- Threshold selection: {config['threshold_selection_metric']}
- Seed: {config['seed']}

**Note: The backbone was NOT fine-tuned in this run. Only the head was trained on frozen embeddings.**

## Validation Results (Threshold Selection)
- Best threshold: {best_thresh:.4f}
- Validation {config['threshold_selection_metric']}: {best_val_score:.4f}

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
6. **Backbone frozen**: No fine-tuning of pretrained features; limited adaptation to deepfake domain

## Files Generated
- `threshold.json` - Decision threshold
- `config.json` - Full configuration
- `scaler.pkl` - Feature scaler
- `head_model.pkl` - Trained head model
"""
    
    with open(output_dir / "results.md", "w") as f:
        f.write(results_md)
    
    # Save artifacts
    joblib.dump(scaler, output_dir / "scaler.pkl")
    joblib.dump(clf, output_dir / "head_model.pkl")
    
    # Save config
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    
    # Save metrics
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
        "validation": {
            "best_threshold": float(best_thresh),
            "score": float(best_val_score),
            "metric": config["threshold_selection_metric"]
        }
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nResults saved to {output_dir}")

def main(args):
    set_seed(args.seed)
    
    # CPU threading
    torch.set_num_threads(os.cpu_count())
    print(f"Using {torch.get_num_threads()} CPU threads")
    
    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    
    # num_workers
    if args.num_workers is None:
        num_workers = 0 if platform.system() == "Windows" else 2
    else:
        num_workers = args.num_workers
    
    config = DEFAULT_CONFIG.copy()
    config.update(vars(args))
    config["num_workers"] = num_workers
    
    # Paths
    cache_dir = Path(config["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load manifest
    manifest_df = pd.read_csv(config["manifest_path"])
    print(f"Total frames: {len(manifest_df)}")
    print(f"Split distribution: {manifest_df['split'].value_counts().to_dict()}")
    print(f"Label distribution: {manifest_df['label'].value_counts().to_dict()}")
    
    # Build backbone
    backbone, feat_dim = build_backbone(config["model_name"], config["pretrained"])
    print(f"Backbone: {config['model_name']}, Feature dim: {feat_dim}")
    
    if args.mode == "features":
        mode_features(config, manifest_df, backbone, device, cache_dir)
    elif args.mode == "train":
        mode_train(config, manifest_df, cache_dir, device, output_dir)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["features", "train"])
    parser.add_argument("--manifest_path", type=str, default=DEFAULT_CONFIG["manifest_path"])
    parser.add_argument("--model_name", type=str, default=DEFAULT_CONFIG["model_name"],
                        choices=["efficientnet_b0", "efficientvit_b0"])
    parser.add_argument("--frames_per_video", type=int, default=DEFAULT_CONFIG["frames_per_video"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--head", type=str, default=DEFAULT_CONFIG["head"],
                        choices=["logreg", "mlp"])
    parser.add_argument("--class_weight", type=str, default=DEFAULT_CONFIG["class_weight"],
                        choices=["balanced", "none"])
    parser.add_argument("--threshold_selection_metric", type=str, default=DEFAULT_CONFIG["threshold_selection_metric"])
    parser.add_argument("--n_bootstrap", type=int, default=DEFAULT_CONFIG["n_bootstrap"])
    parser.add_argument("--device", type=str, default=DEFAULT_CONFIG["device"],
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--cache_dir", type=str, default=DEFAULT_CONFIG["cache_dir"])
    args = parser.parse_args()
    
    if args.class_weight == "none":
        args.class_weight = None
    
    main(args)