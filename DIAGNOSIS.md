# DIAGNOSIS: Why Real Selfie Gets 100% FAKE

## Executive Summary

**The model was trained on 100% FAKE data (label=1 only). No REAL samples exist in the training or test sets.** The model outputs logit≈0 (probability≈0.5) for ALL inputs because it never learned to distinguish REAL from FAKE.

---

## 1. Data Audit: Training Set Contains Zero REAL Samples

| Dataset | REAL Samples | FAKE Samples | Total |
|---------|-------------|--------------|-------|
| `train_mapping.csv` | 0 | 120 | 120 |
| `test_mapping.csv` | 0 | 72 | 72 |
| `processed_data/Training_Set/face_crops/` | 0 | 120 | 120 |
| `processed_data/Testing_Set/face_crops/` | 0 | 72 | 72 |

**Root cause**: `create_mapping.py` labels videos as REAL only if `video_id.startswith("subject")`. All processed video IDs are from DFDC fake videos (e.g., `aagfhgtpmv`, `abarnvbtwb`).

**REAL data that exists but was NEVER processed**:
- DFDC `train_sample_videos/`: 77 REAL videos (never extracted)
- UBFC `ubfc-2/`: 3 REAL subjects (subject3,4,5) - only used for rPPG signal slicing, not face extraction

---

## 2. Model Behavior: Outputs Random Logits

### Raw Logits (before sigmoid) for Various Inputs:

| Input | Visual Logit | Audio Logit | Bio Logit | Combined Logit | Prob(FAKE) |
|-------|-------------|-------------|-----------|----------------|------------|
| FAKE training crop | — | — | — | **+0.0856** | **0.521** |
| REAL DFDC frame | — | — | — | **-0.0061** | **0.498** |
| FAKE DFDC frame | — | — | — | **+0.0001** | **0.500** |
| Random noise | — | — | — | **+0.0027** | **0.501** |

**All logits ≈ 0 → Probability ≈ 0.5**. The model is guessing.

### Branch Feature Statistics:

| Branch | Feature Mean | Feature Std |
|--------|-------------|-------------|
| Visual | +0.017 | 0.45 |
| Audio | -0.068 | 0.56 |
| Bio | -0.014 | 0.17 |

---

## 3. Preprocessing Mismatch: Training vs Inference

### Training Pipeline (dataset_loader.py validation):
```python
transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMG_SIZE),        # Aspect-preserving resize (224 on short edge)
    transforms.ToTensor(),              # [0,1] RGB
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
```
- Input: Pre-cropped 224×224 face images from `face_alignment.py`
- `Resize(IMG_SIZE)` on 224×224 = **no-op** (identity)

### Inference Pipeline (inference.py):
```python
# 1. MediaPipe face detection (different bbox than training)
# 2. Crop with 0.25 padding
# 3. cv2.resize(face_crop, IMG_SIZE)  # Forces square, distorts if crop not square
# 4. Same normalize as training
```

### Measured Difference on Same Source Frame:
| Metric | Training Tensor | Inference Tensor | Diff |
|--------|----------------|------------------|------|
| Mean (ch0) | +0.0602 | +0.0693 | **0.009** |
| Mean (ch1) | -0.1482 | -0.1475 | 0.001 |
| Mean (ch2) | -0.2561 | -0.2498 | **0.006** |
| Max abs diff | — | — | **1.84** |
| Mean abs diff | — | — | **0.106** |

**Key mismatches**:
1. **Different face detector bbox**: MediaPipe at inference vs `face_alignment.py` at preprocessing (same code but different frames/detection)
2. **Crop distortion**: Inference forces square resize after crop; training crops are already square 224×224
3. **No center crop in training**: `Resize` preserves aspect; inference crop+resize changes content

---

## 4. Why "98.61% Accuracy" is False

The evaluation in `evaluate_checkpoint.py` runs on `test_mapping.csv` which has **72 samples, all label=1 (FAKE)**.

| Metric | Value |
|--------|-------|
| Accuracy | 77.78% (56/72 correct) |
| Precision | 100% (0 FP) |
| Recall | 77.78% (16 FN) |
| Confusion Matrix | TN=0, FP=0, FN=16, TP=56 |

The model predicts FAKE for 56 samples (correct) and REAL for 16 (wrong). Since ALL 72 are FAKE, accuracy = 56/72 = 77.78%, not 98.61%.

**The 98.61% claim appears to be from a different, non-existent balanced test set.**

---

## 5. Selfie Test: Visual Logit Analysis

For a webcam selfie (real face):
- MediaPipe detects face → crops → resizes → normalizes
- Visual branch features: mean≈0.01, std≈0.5
- Fusion logit: ≈0.0 → Prob(FAKE) ≈ 0.5
- **With missing audio/bio (INCONCLUSIVE penalty): confidence drops, but visual branch still outputs ~0.5**

The "100% FAKE" in the app comes from the old fake simulation code (`app.py` lines 141-147), not the real model.

---

## 6. Required Fixes (Pending Approval)

### A. Preprocessing Alignment (Fix inference to match training exactly)
- Use training's `transforms.Resize` (aspect-preserving) not face crop + square resize
- OR: Re-run `face_alignment.py` on all raw videos (DFDC REAL+FAKE, UBFC) to generate matching face_crops

### B. Model Retraining (Required for Real Functionality)
- **Cannot fix without REAL training data**: Model must be retrained on balanced REAL/FAKE dataset
- Current checkpoint is useless for inference (trained on FAKE-only)

### C. Inference Logic Fixes (Can Do Without Retraining)
- ✅ Return INCONCLUSIVE when < MIN_VALID_MODALITIES available
- ✅ Show unavailable branches as "N/A" not 0%
- ✅ Print raw visual logit for debugging

---

## Recommendation

**Do not attempt to fix inference preprocessing alone.** The model is fundamentally broken because it was trained on FAKE-only data. Any preprocessing fix will just make a broken model slightly more consistently broken.

**Required path forward:**
1. Process REAL videos from DFDC (77) and UBFC (3) through `face_alignment.py`
2. Create balanced train/test mappings with REAL labels
3. Retrain model from scratch on balanced data
4. Then align inference preprocessing to match training exactly

---

## Files to Modify (After Approval)

| File | Change |
|------|--------|
| `inference.py` | Fix verdict logic: INCONCLUSIVE when < MIN_VALID_MODALITIES, show N/A for unavailable |
| `app.py` | Show "N/A" for unavailable branches, print raw logit |
| `dataset_loader.py` | (Optional) Add center crop to validation transform to match inference square crop |

**Awaiting approval before making changes.**