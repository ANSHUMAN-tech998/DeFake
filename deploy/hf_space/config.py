import os
import torch

# 1. Project Root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. V2 Pipeline Configuration
V2_HEAD_DIR = "outputs_logreg"  # or "outputs" for MLP head
DEVICE = "auto"  # "auto" | "cuda" | "cpu"

# 3. Preprocessing Constants (V2)
IMG_SIZE = (224, 224)  # Standard for EfficientNet-B0

# 4. Inference Configuration
# Classification threshold (probability > threshold = FAKE)
CLASSIFICATION_THRESHOLD = 0.5

# Minimum frames required for reliable inference
MIN_FRAMES_FOR_INFERENCE = 3

# Inconclusive threshold - if max confidence < this, return INCONCLUSIVE
INCONCLUSIVE_THRESHOLD = 0.55