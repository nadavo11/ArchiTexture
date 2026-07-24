# Bundle reconstruction — three-generation faithfulness table

Historical = surviving metrics JSONs. ConvNeXt = matched-count reconstruction (timm 1.0.22).
Swin-B = matched-count reconstruction, historical encoder generation (timm 0.6.13, 512-D, 224px).
Matched counts v3=900/v4=270/v6=1800/v8=160; seed 1337; all downstream code fixed.

## v3  (orig samples=900)
| metric | historical | ConvNeXt | Swin-B |
|---|---|---|---|
| threshold (pair_threshold) | 0.44 | 0.46 | 0.49 |
| auc (pair_val_auc) | 0.9965 | 0.9975 | 0.9974 |
| f1 (pair_val_f1_best) | 0.9796 | 0.981 | 0.9791 |
| mae (score_val_mae) | 0.1121 | 0.1122 | 0.1121 |

## v4  (orig samples=270)
| metric | historical | ConvNeXt | Swin-B |
|---|---|---|---|
| threshold (selector_threshold) | 0.3 | 0.3 | 0.3 |
| auc (val_auc) | 0.9992 | 0.9987 | 0.9957 |
| f1 (val_f1_best) | 0.9889 | 0.9897 | 0.9647 |

## v6  (orig samples=1800)
| metric | historical | ConvNeXt | Swin-B |
|---|---|---|---|
| threshold (selector_threshold) | 0.35 | 0.65 | 0.62 |
| auc (val_auc_cls) | 0.9974 | 0.9994 | 0.9992 |
| f1 (val_f1_cls_best) | 0.9839 | 0.9909 | 0.9928 |
| val_iou (val_mean_selected_iou) | 0.9566 | 0.9699 | 0.97 |
| mae (val_mae_reg) | 0.0565 | 0.049 | 0.0469 |

## v8  (orig samples=160)
| metric | historical | ConvNeXt | Swin-B |
|---|---|---|---|
| threshold (selector_threshold) | 0.41 | 0.3 | 0.3 |
| auc (val_auc_cls) | 0.9884 | 0.9948 | 1.0 |
| f1 (val_f1_cls_best) | 0.9529 | 0.9948 | 1.0 |
| val_iou (val_mean_selected_iou) | 0.8397 | 0.9966 | 1.0 |
| mae (val_mae_reg) | 0.1266 | 0.0018 | 0.0015 |
