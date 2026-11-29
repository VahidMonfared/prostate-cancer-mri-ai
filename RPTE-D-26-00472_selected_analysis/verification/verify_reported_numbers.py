"""Recompute the headline numbers of the reported run from the archived exports.

Usage: python verify_reported_numbers.py <path to 01_selected_ensemble_V7/results>
Requires numpy, pandas, scikit-learn.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")

def thr_metrics(y, p, t):
    yhat = (p >= t).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum()); fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum()); fp = int(((yhat == 1) & (y == 0)).sum())
    return dict(TP=tp, FN=fn, TN=tn, FP=fp, sens=round(tp / (tp + fn), 3), spec=round(tn / (tn + fp), 3),
                acc=round((tp + tn) / len(y), 3))

oof = pd.read_csv(R / "institutional_group_oof_predictions_calibrated.csv")
y, p = oof["label"].values, oof["calibrated_probability"].values
print(f"Institutional: n_groups={len(oof)} (cancer {int(y.sum())}, non-cancer {int((1-y).sum())})")
print(f"  OOF ROC-AUC={roc_auc_score(y, p):.3f}  AP={average_precision_score(y, p):.3f}")
for c in ["deep_convnext", "deep_swin", "dino_self_supervised", "texture_radiomics", "metadata_probability"]:
    print(f"  branch {c}: AUC={roc_auc_score(y, oof[c]):.3f}")

lock = json.loads((R / "FINAL_LOCK.json").read_text())
thr = {k: v for k, v in lock.items() if "threshold" in k.lower()}
print("  thresholds in FINAL_LOCK.json:", thr)

ext = pd.read_csv(R / "prostate158_zero_shot_final_predictions.csv")
ye, pe = ext["label"].values, ext["calibrated_probability"].values
print(f"Prostate158: n={len(ext)} (positive {int(ye.sum())}, negative {int((1-ye).sum())})")
print(f"  ROC-AUC={roc_auc_score(ye, pe):.3f}  AP={average_precision_score(ye, pe):.3f}")
print("  locked Youden prediction column:", thr_metrics(ye, ext["pred_locked_youden"].values, 0.5))
print("  locked high-sensitivity column:", thr_metrics(ye, ext["pred_locked_high_sensitivity"].values, 0.5))
