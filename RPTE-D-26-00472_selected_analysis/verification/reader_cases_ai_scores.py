"""Attach the selected ensemble's out-of-fold predictions to the reader-study images.

Usage:
  python reader_cases_ai_scores.py <reader_case_overlap.csv> <V7 results folder>
Uses institutional_dedup_manifest.csv (file -> duplicate family) and
institutional_group_oof_predictions_calibrated.csv (family-level out-of-fold
prediction). The locked Youden threshold is read from FINAL_LOCK.json.
Writes reader_cases_with_ai.csv and prints AI metrics on the reader images.
"""
import json, sys
from pathlib import Path
import pandas as pd

ov = pd.read_csv(sys.argv[1]); R = Path(sys.argv[2])
man = pd.read_csv(R / "institutional_dedup_manifest.csv")
oof = pd.read_csv(R / "institutional_group_oof_predictions_calibrated.csv")
lock = json.loads((R / "FINAL_LOCK.json").read_text())
t = lock["locked_youden_threshold"]
ov = ov[ov.status == "exact"].copy()
ov["filename"] = ov.nearest_file.str.split("/").str[-1]
m = ov.merge(man[["filename", "label", "cluster_id", "canonical"]], on="filename", how="left")
m["group"] = "cluster_" + m.cluster_id.astype(int).astype(str)
m = m.merge(oof[["group", "label", "outer_fold", "calibrated_probability"]].rename(columns={"label": "family_label"}), on="group", how="left")
m["ai_pred_youden"] = (m.calibrated_probability >= t).astype(int)
cols = ["reader_case", "nearest_file", "label", "cluster_id", "canonical", "family_label", "outer_fold", "calibrated_probability", "ai_pred_youden"]
m[cols].to_csv("reader_cases_with_ai.csv", index=False)
print(m[cols].to_string(index=False))

def metr(d, name):
    y, p = d.label, d.ai_pred_youden
    tp = int(((p == 1) & (y == 1)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    print(f"{name}: n={len(d)} pos={int(y.sum())} neg={int((1-y).sum())} TP={tp} FN={fn} TN={tn} FP={fp} "
          f"sens={tp/(tp+fn):.3f} spec={tn/(tn+fp):.3f} acc={(tp+tn)/len(d):.3f}")
    try:
        from sklearn.metrics import roc_auc_score
        print(f"   ROC-AUC (descriptive) = {roc_auc_score(y, d.calibrated_probability):.3f}")
    except Exception as e:
        print("   AUC not computed:", e)

print(f"\nlocked Youden threshold = {t:.4f}")
metr(m, "AI on the 22 reader images as presented")
metr(m.drop_duplicates("cluster_id"), "AI on the unique duplicate families")
print("unique families:", m.cluster_id.nunique(), " files:", m.nearest_file.nunique())

# Clopper-Pearson 95% CIs for the reader-image results
from scipy.stats import beta
def cp(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return round(lo, 3), round(hi, 3)
y, p = m.label, m.ai_pred_youden
print("\nClopper-Pearson 95% CI sensitivity:", cp(int(((p == 1) & (y == 1)).sum()), int(y.sum())),
      " specificity:", cp(int(((p == 0) & (y == 0)).sum()), int((1 - y).sum())))
pos_r = m[m.label == 1].calibrated_probability; neg_r = m[m.label == 0].calibrated_probability
print(f"margin: lowest cancer probability {pos_r.min():.3f}, highest non-cancer probability {neg_r.max():.3f}, threshold {t:.4f}")

# How often would a random subset of the same size and class mix be completely separated?
import numpy as np
u = m.drop_duplicates("cluster_id")
k1, k0 = int(u.label.sum()), int((1 - u.label).sum())
pos = oof[oof.label == 1].calibrated_probability.values; neg = oof[oof.label == 0].calibrated_probability.values
rng = np.random.default_rng(1); n = 200000; sep = 0
for _ in range(n):
    if rng.choice(pos, k1, replace=False).min() > rng.choice(neg, k0, replace=False).max():
        sep += 1
print(f"random {k1} cancer / {k0} non-cancer family subsets completely separated: {sep/n:.4f} ({n} draws, seed 1)")
