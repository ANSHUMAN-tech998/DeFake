# CPU Training Results (Backbone Frozen)

## Configuration
- Model: efficientnet_b0 (frozen pretrained backbone)
- Head: LOGREG
- Frames per video: 16
- Class weight: balanced
- Threshold selection: balanced_accuracy
- Seed: 42

**Note: The backbone was NOT fine-tuned in this run. Only the head was trained on frozen embeddings.**

## Validation Results (Threshold Selection)
- Best threshold: 0.9000
- Validation balanced_accuracy: 0.8462

## Test Results (Video-level, threshold=0.9000)
| Metric | Value | 95% CI |
|--------|-------|--------|
| Accuracy | 0.7736 | [0.6604, 0.8684] |
| Balanced Accuracy | 0.8236 | [0.6957, 0.9186] |
| ROC-AUC | 0.9459 | [0.8701, 0.9953] |

## Per-class Performance
| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| REAL | 0.4762 | 0.9091 | 0.6250 | 11 |
| FAKE | 0.9688 | 0.7381 | 0.8378 | 42 |

## Confusion Matrix
```
[[10  1]
 [11 31]]
```

## Baseline Comparison (Always FAKE)
- Accuracy: 0.7925
- Balanced Accuracy: 0.5000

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
