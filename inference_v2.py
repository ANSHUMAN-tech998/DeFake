#!/usr/bin/env python
"""
inference_v2.py - V2 inference pipeline for visual deepfake detection.
Loads frozen EfficientNet-B0 backbone + cached head (LogReg/MLP) from disk.
Uses exact same preprocessing as training: 32 evenly spaced frames, keep first 16 with faces.
"""
import json
import datetime
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import timm
import cv2
import joblib

from preprocess_visual_v2 import extract_face_crop, extract_faces_from_video

warnings.filterwarnings("ignore")

# ============================================================
# BASE DIRECTORY & CONFIG
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

# Import config values
import config
V2_HEAD_DIR = config.V2_HEAD_DIR
DEVICE = config.DEVICE
HEAD_MODEL_PATH = config.HEAD_MODEL_PATH
SCALER_PATH = config.SCALER_PATH
THRESHOLD_PATH = config.THRESHOLD_PATH
HEAD_CONFIG_PATH = config.HEAD_CONFIG_PATH


# ============================================================
# MODEL VERSION
# ============================================================
def get_model_version(head_dir: Path) -> str:
    """Generate version string from head directory and config."""
    head_name = head_dir.name
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    return f"v2-efficientnet_b0-frozen-{head_name}-{date_str}"


# ============================================================
# BACKBONE + HEAD LOADER (singleton)
# ============================================================
class V2Pipeline:
    _instance = None

    def __new__(cls, head_dir: Optional[Path] = None, device: Optional[str] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, head_dir: Optional[Path] = None, device: Optional[str] = None):
        if self._initialized:
            return

        self.head_dir = Path(head_dir) if head_dir else Path(V2_HEAD_DIR)
        self.device = torch.device(device) if device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        print(f"[V2Pipeline] Loading from {self.head_dir} on {self.device}")

        # Load config
        config_path = self.head_dir / "config.json"
        if not config_path.exists():
            # Fallback to absolute path from config module
            config_path = HEAD_CONFIG_PATH
        if not config_path.exists():
            raise FileNotFoundError(f"config.json not found in {self.head_dir} or {HEAD_CONFIG_PATH}")
        with open(config_path) as f:
            self.config = json.load(f)

        # Load threshold
        threshold_path = self.head_dir / "threshold.json"
        if not threshold_path.exists():
            threshold_path = THRESHOLD_PATH
        if not threshold_path.exists():
            raise FileNotFoundError(f"threshold.json not found in {self.head_dir} or {THRESHOLD_PATH}")
        with open(threshold_path) as f:
            thresh_data = json.load(f)
        self.threshold = float(thresh_data["threshold"])

        # Load scaler and head
        scaler_path = self.head_dir / "scaler.pkl"
        head_path = self.head_dir / "head_model.pkl"
        if not scaler_path.exists():
            scaler_path = SCALER_PATH
        if not head_path.exists():
            head_path = HEAD_MODEL_PATH
        if not scaler_path.exists() or not head_path.exists():
            raise FileNotFoundError(f"scaler.pkl or head_model.pkl not found in {self.head_dir} or config paths")
        self.scaler = joblib.load(scaler_path)
        self.head = joblib.load(head_path)

        # Build frozen backbone
        self.backbone, self.feat_dim = self._build_backbone()
        self.backbone.to(self.device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # ImageNet normalization (same as training)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        self.model_version = get_model_version(self.head_dir)
        self._initialized = True
        print(f"[V2Pipeline] Ready: {self.model_version}")

    def _build_backbone(self):
        model_name = self.config.get("model_name", "efficientnet_b0")
        pretrained = self.config.get("pretrained", True)
        if model_name == "efficientnet_b0":
            model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=0)
            feat_dim = model.num_features
        elif model_name == "efficientvit_b0":
            model = timm.create_model("efficientvit_b0", pretrained=pretrained, num_classes=0)
            feat_dim = model.num_features
        else:
            raise ValueError(f"Unknown model: {model_name}")
        return model, feat_dim

    def _preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """Preprocess a single face crop frame (already 224x224 RGB)."""
        img = frame.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(img).float()

    @torch.no_grad()
    def _embed_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract embeddings from a list of face crops (RGB, 224x224)."""
        if not frames:
            return np.zeros((0, self.feat_dim), dtype=np.float32)

        batch = torch.stack([self._preprocess_frame(f) for f in frames]).to(self.device)
        embeddings = self.backbone(batch).cpu().numpy()
        return embeddings

    def _get_frame_probs(self, embeddings: np.ndarray) -> np.ndarray:
        """Run head on embeddings -> frame probabilities."""
        if embeddings.shape[0] == 0:
            return np.array([])
        X = self.scaler.transform(embeddings)
        probs = self.head.predict_proba(X)[:, 1]
        return probs

    def predict_video(self, video_path: str,
                      n_sample_frames: int = 32,
                      max_crops: int = 16) -> Dict:
        """
        Predict on a video file.
        Samples 32 evenly spaced frames, keeps first 16 with detected faces.
        """
        crops, frame_indices, err = extract_faces_from_video(
            video_path,
            n_frames=n_sample_frames,
            target_crops=max_crops
        )

        if err:
            return {
                "label": "ERROR",
                "fake_probability": None,
                "threshold": self.threshold,
                "n_frames_used": 0,
                "per_frame_probs": [],
                "warnings": [f"Video read error: {err}"],
                "model_version": self.model_version
            }

        n_usable = len(crops)
        if n_usable == 0:
            return {
                "label": "INCONCLUSIVE",
                "fake_probability": None,
                "threshold": self.threshold,
                "n_frames_used": 0,
                "per_frame_probs": [],
                "warnings": ["No faces detected in any sampled frame"],
                "model_version": self.model_version
            }

        # Embed and predict
        embeddings = self._embed_frames(crops)
        frame_probs = self._get_frame_probs(embeddings)

        # Video-level aggregation: mean of frame probabilities
        video_prob = float(np.mean(frame_probs))

        # Determine label with threshold + inconclusive zone
        margin = 0.05
        if video_prob >= self.threshold + margin:
            label = "FAKE"
        elif video_prob <= self.threshold - margin:
            label = "REAL"
        else:
            label = "INCONCLUSIVE"

        # Additional inconclusive: too few frames
        if n_usable < 4:
            label = "INCONCLUSIVE"

        warnings = []
        if n_usable < max_crops:
            warnings.append(f"Only {n_usable}/{max_crops} usable frames (faces not detected in all samples)")
        if n_usable < 4:
            warnings.append("Fewer than 4 usable frames; result unreliable")
        if abs(video_prob - self.threshold) < margin:
            warnings.append(f"Probability ({video_prob:.3f}) within ±0.05 of threshold ({self.threshold:.3f})")

        return {
            "label": label,
            "fake_probability": video_prob,
            "threshold": self.threshold,
            "n_frames_used": n_usable,
            "per_frame_probs": [float(p) for p in frame_probs],
            "warnings": warnings,
            "model_version": self.model_version,
            "face_crops": crops,
            "frame_indices": frame_indices
        }

    def predict_image(self, image_path: str) -> Dict:
        """
        Predict on a single image file.
        """
        img = cv2.imread(image_path)
        if img is None:
            return {
                "label": "ERROR",
                "fake_probability": None,
                "threshold": self.threshold,
                "n_frames_used": 0,
                "per_frame_probs": [],
                "warnings": [f"Could not read image: {image_path}"],
                "model_version": self.model_version
            }

        # Extract face crop
        crop = extract_face_crop(img)
        if crop is None:
            return {
                "label": "INCONCLUSIVE",
                "fake_probability": None,
                "threshold": self.threshold,
                "n_frames_used": 0,
                "per_frame_probs": [],
                "warnings": ["No face detected in image"],
                "model_version": self.model_version
            }

        # Embed and predict
        embedding = self._embed_frames([crop])[0:1]
        frame_prob = float(self._get_frame_probs(embedding)[0])

        margin = 0.05
        if frame_prob >= self.threshold + margin:
            label = "FAKE"
        elif frame_prob <= self.threshold - margin:
            label = "REAL"
        else:
            label = "INCONCLUSIVE"

        warnings = [
            "single frame: lower reliability than video",
        ]
        if abs(frame_prob - self.threshold) < margin:
            warnings.append(f"Probability ({frame_prob:.3f}) within ±0.05 of threshold ({self.threshold:.3f})")

        return {
            "label": label,
            "fake_probability": frame_prob,
            "threshold": self.threshold,
            "n_frames_used": 1,
            "per_frame_probs": [frame_prob],
            "warnings": warnings,
            "model_version": self.model_version,
            "face_crops": [crop],
            "frame_indices": [0]
        }

    def predict_video_with_threshold(self, video_path: str,
                                     threshold: float,
                                     n_sample_frames: int = 32,
                                     max_crops: int = 16) -> Dict:
        """
        Predict on a video file using a custom threshold.
        """
        result = self.predict_video(video_path, n_sample_frames, max_crops)
        if result["label"] == "ERROR":
            return result

        video_prob = result["fake_probability"]
        n_usable = result["n_frames_used"]

        margin = 0.05
        if video_prob >= threshold + margin:
            label = "FAKE"
        elif video_prob <= threshold - margin:
            label = "REAL"
        else:
            label = "INCONCLUSIVE"

        if n_usable < 4:
            label = "INCONCLUSIVE"

        return {
            **result,
            "label": label,
            "threshold": threshold
        }

    def predict_image_with_threshold(self, image_path: str, threshold: float) -> Dict:
        """
        Predict on a single image file using a custom threshold.
        """
        result = self.predict_image(image_path)
        if result["label"] == "ERROR":
            return result

        frame_prob = result["fake_probability"]

        margin = 0.05
        if frame_prob >= threshold + margin:
            label = "FAKE"
        elif frame_prob <= threshold - margin:
            label = "REAL"
        else:
            label = "INCONCLUSIVE"

        return {
            **result,
            "label": label,
            "threshold": threshold
        }


# Convenience functions for direct import
_pipeline = None


def get_pipeline(head_dir: Optional[Path] = None, device: Optional[str] = None) -> V2Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = V2Pipeline(head_dir, device)
    return _pipeline


def predict_video(video_path: str, **kwargs) -> Dict:
    return get_pipeline().predict_video(video_path, **kwargs)


def predict_image(image_path: str) -> Dict:
    return get_pipeline().predict_image(image_path)