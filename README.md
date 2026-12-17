# DeFake Pro V2: Visual Deepfake Detector

**A frozen-backbone EfficientNet-B0 + logistic regression head for visual deepfake detection.**  
Test accuracy: **77.36%** | Balanced accuracy: **82.36%** | ROC-AUC: **94.59%** (on DFDC, 400 videos)

> ⚠️ **Research prototype** — trained on 400 DFDC videos only; not validated on webcam/YouTube footage. See [Limitations](#limitations).
Scope: This model works best on short, DFDC-style face videos. It is not reliable on real webcam footage: real webcam clips can be scored as fake, because the model was trained on only 400 DFDC videos (77 real) and has not seen that kind of footage.
---

## Demo

| Platform | Link |
|----------|------|
| Streamlit | (https://defakev2.streamlit.app/)|
| Local | `python -m streamlit run app.py` |

![Demo screenshot](docs/demo.gif) *(placeholder)*

---

## What It Does

Upload a video (MP4, AVI, MOV, MKV) or image (JPG, PNG, BMP) → the app detects faces, extracts 224×224 crops, runs them through a frozen EfficientNet-B0 backbone, averages frame-level fake probabilities from a logistic regression head, and returns a verdict: **FAKE**, **REAL**, or **INCONCLUSIVE**.

---

## How It Works (Pipeline)

```
Video (30s max, 50 MB max)
    │
    ▼
Sample 32 evenly spaced frames
    │
    ▼
MediaPipe BlazeFace Full-Range (conf=0.3) → detect faces
    │
    ▼
Keep first 16 frames with detected faces
    │
    ▼
Crop + resize to 224×224 RGB (25% margin around bbox)
    │
    ▼
Frozen EfficientNet-B0 (timm, pretrained ImageNet, num_classes=0)
    │
    ▼
1280-d embeddings per frame
    │
    ▼
StandardScaler (fitted on train split)
    │
    ▼
Logistic Regression head (C=1.0, balanced class weight)
    │
    ▼
Frame-level fake probabilities → mean over frames
    │
    ▼
Threshold (default 0.90 from validation balanced accuracy)
    │
    ▼
Verdict: FAKE / REAL / INCONCLUSIVE (±0.05 margin, min 4 frames)
```

---

## Dataset

- **Source**: DFDC `train_sample_videos` (400 videos total)
- **Labels**: From DFDC `metadata.json` — **77 REAL, 323 FAKE**
- **Splits**: Video-level, grouped by original video (FAKE videos stay with their source REAL)
  - Train: 70% (280 videos)
  - Val: 15% (60 videos) — used for threshold selection
  - Test: 15% (60 videos) — **11 REAL, 49 FAKE**
- **No leakage**: Same actor never appears across splits (grouped by original video ID)

> The original codebase had **FAKE-only labels** (100% FAKE in train/test) due to a folder-naming bug. This was fixed by re-parsing DFDC metadata.json and ASVspoof/UBFC protocols. See [AUDIT.md](AUDIT.md) for the full audit.

---

## Results (from `outputs_logreg/results.md`)

| Metric | Value | 95% Bootstrap CI |
|--------|-------|------------------|
| **Accuracy** | 0.7736 | [0.6604, 0.8684] |
| **Balanced Accuracy** | 0.8236 | [0.6957, 0.9186] |
| **ROC-AUC** | 0.9459 | [0.8701, 0.9953] |

**Per-class (test, threshold=0.90):**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| REAL | 0.4762 | 0.9091 | 0.6250 | 11 |
| FAKE | 0.9688 | 0.7381 | 0.8378 | 42 |

These numbers are on DFDC test videos only (53 videos, 11 real) and do not describe performance on webcam or other real-world footage.

**Confusion Matrix (test):**
```
[[10  1]   ← 10 REAL correct, 1 REAL→FAKE
 [11 31]]  ← 11 FAKE→REAL, 31 FAKE correct
```

**Always-FAKE Baseline (test):** Accuracy 0.7925 | Balanced Accuracy 0.5000  
→ The model beats the baseline on balanced accuracy (0.8236 > 0.5000) but not on raw accuracy (0.7736 < 0.7925) due to class imbalance.

**Validation threshold selection** (balanced accuracy): 0.9000 (val balanced accuracy: 0.8462)

---

## What I Found and Fixed

| Issue | Original | Fixed |
|-------|----------|-------|
| **Labels** | 100% FAKE (folder name heuristic) | Parsed from DFDC `metadata.json` + ASVspoof protocols + UBFC |
| **Splits** | Random frame-level (leakage) | Video-level, grouped by original video / speaker |
| **Audio branch** | `nn.Linear(32000, 768)` placeholder | Removed — not used in V2 |
| **Bio branch** | Rigid 1D-CNN (150 timesteps) | Removed — not used in V2 |
| **Inference** | Mocked predictions based on filename | Real forward pass through EfficientNet-B0 + LogReg |
| **Paths** | Hardcoded `C:\Users\anshu\...` | All relative (`Path(__file__).parent`) |

---

## Limitations

1. **Small test set**: Only **11 REAL videos** in test split — confidence intervals are wide.
2. **DFDC-only**: Trained on DFDC `train_sample_videos` only; no generalization to other deepfake methods (FaceSwap, DeepFaceLab, etc.).
3. **Possible actor overlap**: Splits are at original-video level, but same actors may appear across different original videos.
4. **Frozen backbone**: EfficientNet-B0 is **not fine-tuned**; only the logistic regression head is trained on frozen embeddings.
5. **Not validated on webcam/YouTube**: Training data is curated DFDC; webcam lighting, compression, and angles differ significantly.
6. **Single-frame images are less reliable**: Image inference uses 1 frame vs 16 for video; the app shows a warning.
7. **Frame-level labels**: Video-level aggregation by averaging frame probabilities; may not capture temporal consistency.
8. **No audio/rPPG**: Visual modality only.

---

## Setup

### Windows (PowerShell)
```powershell
# Create virtual environment outside OneDrive (recommended)
py -3.12 -m venv C:\dev\defake-venv
C:\dev\defake-venv\Scripts\Activate.ps1

# Install PyTorch (CPU)
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
python -m pip install -r requirements.txt

# Run the app
python -m streamlit run app.py
```

### Linux / macOS (bash)
```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m streamlit run app.py
```

> **Note**: `torch` and `torchvision` are installed separately before `requirements.txt` because they require platform-specific wheels. See [pytorch.org](https://pytorch.org) for CUDA-enabled install commands.

---

## How to Run

```bash
# From project root
python -m streamlit run app.py
```

Then open http://localhost:8501 in your browser.

**Features in the app:**
- **Analyze tab**: Upload video/image → get verdict with probability bar, frame-by-frame chart, face crop strip
- **Sidebar**: Model version, experimental threshold slider (0.30–0.95), validation threshold table (TPR, FPR, balanced accuracy, precision)
- **Test Log tab**: Save predictions with true label + source (webcam/YouTube/other), export CSV, view metrics
- **Research banner**: Always visible — "not validated on webcam footage"

---

## Project Structure

```
.
├── app.py                      # Streamlit dashboard (V2)
├── inference_v2.py             # V2 inference pipeline (singleton)
├── preprocess_visual_v2.py     # MediaPipe BlazeFace face extraction
├── config.py                   # V2 configuration (relative paths)
├── train_v2.py                 # GPU training (fine-tune EfficientNet-B0)
├── train_cpu.py                # CPU feature extraction + head training
├── build_visual_v2.py          # Build data_v2 (16 frames/video)
├── build_visual_v2_final.py    # Build data_v2 (32→16 crops/video)
├── audit_and_build_manifests.py# Rebuild labels/splits from ground truth
├── generate_audit.py           # Fast DATA_AUDIT.md generation
├── verify_final.py             # Verify split integrity
├── requirements.txt            # Dependencies (no torch)
├── blaze_face_full_range.tflite   # MediaPipe face detector (bundled)
├── blaze_face_short_range.tflite  # MediaPipe face detector (bundled)
├── face_landmarker.task        # MediaPipe face landmarker (bundled)
├── data_v2/                    # Processed frames (gitignored)
│   ├── frames/<split>/<label>/  # 224×224 face crops
│   ├── frame_manifest.csv      # Frame-level manifest
│   ├── cache/features_*.npz    # Cached embeddings (gitignored)
│   └── contact_sheets/         # Visual QC
├── data_manifests/             # Video-level manifests (gitignored)
│   ├── visual_manifest.csv
│   ├── split_statistics.csv
│   └── DATA_AUDIT.md
├── outputs_logreg/             # Trained head (KEEP THESE)
│   ├── head_model.pkl          # LogisticRegression
│   ├── scaler.pkl              # StandardScaler
│   ├── threshold.json          # {threshold: 0.90, ...}
│   ├── config.json             # Training config
│   └── results.md              # Metrics table
├── outputs/                    # Other training runs (gitignored)
├── datasets/                   # Raw DFDC/ASVspoof/UBFC (gitignored)
├── processed_data/             # Old processed data (gitignored)
├── legacy/                     # Superseded multimodal codebase
│   └── README.md               # Why it was replaced
└── AUDIT.md                    # Full audit of the original bug
```

---

## License

[MIT License](LICENSE) *(placeholder)*

---

## Citation

If you use this work, please cite:
```bibtex
@misc{defake-v2,
  title = {DeFake Pro V2: Visual Deepfake Detection with Frozen EfficientNet-B0},
  author = {Your Name},
  year = {2025},
  note = {Research prototype — not validated on webcam footage}
}
```
