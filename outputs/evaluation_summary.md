# Fire & Smoke Detection System — Evaluation Summary

- **Test Samples**: 165

## Classification Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Macro ROC-AUC | Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| rf_baseline | 0.9515 | 0.9426 | 0.9703 | 0.9545 | 0.9940 | 0.20 |
| cnn | 0.9697 | 0.9727 | 0.9671 | 0.9698 | 0.9903 | 28.20 |
| hybrid | 0.9515 | 0.9451 | 0.9643 | 0.9538 | 0.9924 | 27.59 |

## Bounding-Box Localization (Best Detector)

- **Checkpoint**: `cnn_best.pt`
- **mAP@0.5**: 0.0000
- **Mean Matched IoU**: 0.0000
