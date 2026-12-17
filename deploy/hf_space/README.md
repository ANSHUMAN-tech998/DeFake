---
title: Deepfake Detector V2
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.64.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# Deepfake Detector V2

**Visual deepfake detection with frozen EfficientNet-B0 + Logistic Regression head.**

Upload a video (MP4, AVI, MOV, MKV) or image (JPG, PNG, BMP) to get a real-time verdict: **FAKE**, **REAL**, or **INCONCLUSIVE**.

## How It Works

1. **Sample 32 frames** evenly spaced from the video
2. **Detect faces** with MediaPipe BlazeFace Full-Range (confidence 0.3)
3. **Keep first 16 crops** with detected faces, resize to 224×224 RGB
4. **Extract embeddings** from frozen EfficientNet-B0 (1280-d per frame)
5. **Scale** with StandardScaler (fitted on train split)
6. **Classify** with Logistic Regression head (C=1.0, balanced class weight)
7. **Aggregate** frame probabilities by mean → video-level fake probability
8. **Threshold** at 0.90 (validated on val split for balanced accuracy)

## Dataset & Results

- **Training data**: 400 DFDC `train_sample_videos` (77 REAL, 323 FAKE)
- **Splits**: Video-level, grouped by original video (no leakage)
- **Test set**: 60 videos (11 REAL, 49 FAKE)

| Metric | Value | 95% CI |
|--------|-------|--------|
| Accuracy | 0.7736 | [0.6604, 0.8684] |
| Balanced Accuracy | 0.8236 | [0.6957, 0.9186] |
| ROC-AUC | 0.9459 | [0.8701, 0.9953] |

**Always-FAKE baseline**: Accuracy 0.7925 | Balanced Accuracy 0.5000

## Limitations

⚠️ **Research prototype** — trained on 400 DFDC videos only; not validated on webcam/YouTube footage.

1. **Small test set**: Only 11 REAL videos in test split — wide confidence intervals.
2. **DFDC-only**: No generalization to other deepfake methods (FaceSwap, DeepFaceLab, etc.).
3. **Possible actor overlap**: Splits at original-video level; same actors may appear across different originals.
4. **Frozen backbone**: EfficientNet-B0 not fine-tuned; only logistic regression head trained.
5. **Single-frame images less reliable**: Image inference uses 1 frame vs 16 for video.
6. **No audio/rPPG**: Visual modality only.

## Usage Notes

- **Max upload**: 50 MB, videos capped at 30 seconds
- **Uploads processed in memory** — not stored
- **Test log** is session-only (temp file, cleared on Space restart)
- **Threshold slider** (0.30–0.95) for exploration; default 0.90 is validated threshold
- **Validation threshold table** in sidebar shows TPR/FPR/Balanced Acc/Precision at each threshold

## Local Development

```bash
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\Activate.ps1 on Windows
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m streamlit run app.py
```

## Files in this Space

| File | Purpose |
|------|---------|
| `app.py` | Streamlit dashboard |
| `inference_v2.py` | V2 inference pipeline (singleton) |
| `preprocess_visual_v2.py` | MediaPipe BlazeFace face extraction |
| `config.py` | V2 configuration |
| `blaze_face_full_range.tflite` | MediaPipe face detector model (bundled) |
| `blaze_face_short_range.tflite` | MediaPipe face detector model (bundled) |
| `face_landmarker.task` | MediaPipe face landmarker (bundled) |
| `outputs_logreg/head_model.pkl` | Trained LogisticRegression head |
| `outputs_logreg/scaler.pkl` | StandardScaler for embeddings |
| `outputs_logreg/threshold.json` | Decision threshold (0.90) |
| `outputs_logreg/config.json` | Training config |
| `requirements.txt` | Python dependencies |