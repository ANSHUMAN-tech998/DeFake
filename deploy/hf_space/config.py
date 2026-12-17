from pathlib import Path

# 1. Project Root
BASE_DIR = Path(__file__).resolve().parent

# 2. V2 Pipeline Configuration
V2_HEAD_DIR = str(BASE_DIR / "outputs_logreg")  # or "outputs" for MLP head
DEVICE = "auto"  # "auto" | "cuda" | "cpu"

# 3. Model file paths (absolute, relative to BASE_DIR)
HEAD_MODEL_PATH = BASE_DIR / "outputs_logreg" / "head_model.pkl"
SCALER_PATH = BASE_DIR / "outputs_logreg" / "scaler.pkl"
THRESHOLD_PATH = BASE_DIR / "outputs_logreg" / "threshold.json"
HEAD_CONFIG_PATH = BASE_DIR / "outputs_logreg" / "config.json"

# 4. MediaPipe face detector model
FACE_DETECTOR_MODEL = BASE_DIR / "blaze_face_full_range.tflite"

# 5. Preprocessing Constants (V2)
IMG_SIZE = (224, 224)  # Standard for EfficientNet-B0

# 6. Inference Configuration
CLASSIFICATION_THRESHOLD = 0.5
MIN_FRAMES_FOR_INFERENCE = 3
INCONCLUSIVE_THRESHOLD = 0.55