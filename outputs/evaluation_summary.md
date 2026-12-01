# Fire & Smoke Detection System — Evaluation Summary

- **Test Samples**: 45

## Classification Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro ROC-AUC | Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| rf_baseline | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.90 |
| cnn | 0.8667 | 0.8820 | 0.8667 | 0.8643 | 0.9763 | 13.60 |
| hybrid | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10.99 |

## Bounding-Box Localization (Best Detector)

- **Checkpoint**: `hybrid_best.pt`
- **mAP@0.5**: 0.4039
- **Mean Matched IoU**: 0.7109
