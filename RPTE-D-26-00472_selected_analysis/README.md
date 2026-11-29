# RPTE-D-26-00472: code and results of the reported analysis

This folder accompanies the manuscript "Cross-domain evaluation of T2-weighted MRI-only prostate cancer classification under data scarcity" (Radiological Physics and Technology, RPTE-D-26-00472). It contains the notebooks, the non-image result exports and the verification scripts for the analyses reported in the revised manuscript.

Other folders of this repository hold earlier project versions. Their cohorts and results are not the analysis reported in this manuscript.

## Contents

| Folder | Content |
|---|---|
| `01_selected_ensemble_V7/` | `selected_ensemble_V7_Colab.ipynb`, the notebook of the reported pipeline, and `results/`, the family-level and external exports of the reported run. |
| `02_resnet18_internal_sensitivity/` | `resnet18_internal_Colab.ipynb`, the separate internal-only ResNet18 sensitivity analysis, and its summary exports. |
| `verification/` | Scripts that recompute the reported values without a GPU, and `VERIFICATION_LOG.txt`, the output of the scripts that need no institutional files. |
| `version_history/VERSION_COMPARISON.csv` | Internal and Prostate158 results of the five most recent pipeline versions and the ResNet18 analysis. |

The notebooks and result files are unmodified copies of those from the reported run. Wording in them that the manuscript has since corrected is listed below.

## Institutional data

The institutional T2WI images and the case-level files are not included: images, file-level manifests, frozen folds, image-level predictions, and the ResNet18 manifest and Grad-CAM panel. Access is subject to institutional approval and data-use terms, as stated in the manuscript.

The family-level out-of-fold predictions (`institutional_group_oof_predictions_calibrated.csv`) are included. They identify duplicate families only by cluster number.

## Where the reported numbers come from (`01_selected_ensemble_V7/results/`)

| Manuscript value | File |
|---|---|
| 85 duplicate families (50 cancer / 35 non-cancer) | `institutional_grouping_summary.json` |
| Internal out-of-fold ROC-AUC 0.811 (95% CI 0.716–0.898), AP 0.883 | `institutional_oof_metrics.csv`, `institutional_group_oof_predictions_calibrated.csv` |
| Branch AUCs and ensemble weights (Swin-S 0.4, DINOv2 0.3, texture 0.3, ConvNeXt-Tiny 0) | `institutional_branch_oof_auc.csv`, `final_stack_spec.json`, `cross_fitted_stacking_audit.csv` |
| Platt calibration; thresholds 0.5885 (Youden) and 0.4776 (sensitivity) | `calibration_spec.json`, `FINAL_LOCK.json` |
| Metadata-only negative control ROC-AUC 0.870 | `metadata_only_negative_control_oof.csv`, `FINAL_LOCK.json` |
| Prostate158 ROC-AUC 0.728 (95% CI 0.635–0.805), AP 0.803, sensitivity 0.794, specificity 0.571 | `prostate158_zero_shot_metrics.csv`, `prostate158_zero_shot_final_predictions.csv` |
| Lock before download; predictions saved before labels were read | `FINAL_LOCK.json`, `external_access_audit.csv`, `prostate158_zero_shot_predictions_before_labels.csv` |

ResNet18 values (ROC-AUC 0.836, 95% CI 0.725–0.927) are in `02_resnet18_internal_sensitivity/results/tables/internal_oof.csv`.

## Verification

Requires Python 3 with numpy, pandas, scikit-learn and scipy. The image scripts also need pillow and scikit-image.

```
python verification/verify_reported_numbers.py 01_selected_ensemble_V7/results
python verification/reader_denominator_check.py
```

These two scripts were run before release and reproduced every value above (see `VERIFICATION_LOG.txt`).

Three scripts need the institutional files, which are held by the authors:
- `dedup_check.py` reproduces the 85 families.
- `reader_case_overlap_check.py` confirms that the 22 reader images are byte-identical copies of institutional exports (20 distinct families).
- `reader_cases_ai_scores.py` attaches family-level out-of-fold predictions to the reader images.

These three scripts were also run before release, and all three results were reproduced.

## How the reported pipeline was developed

The reported model is the result of many development runs. Over these runs we changed and combined preprocessing, feature sets, branches and ensemble settings. This folder contains the notebook of the final, selected pipeline (V7) and the outputs of that run. Code of earlier intermediate runs is not included here; the internal and Prostate158 results of the five most recent versions are listed in `version_history/VERSION_COMPARISON.csv`, and older experiments are in other folders of this repository.

**The final prediction is an average (ensemble), not the output of one network.** Averaging is applied at three levels in `selected_ensemble_V7_Colab.ipynb`:

1. **Test-time averaging inside each deep branch.** Each image is scored at three centre-crop scales (0.76, 0.88, 1.0) with horizontal-flip augmentation, and the probabilities are averaged (`eval_scales`, `tta_flip` in `config.json`).
2. **Weighted average across branches.** The logits of the four branches (ConvNeXt-Tiny, Swin-S, DINOv2 features, texture/radiomics features) are standardised and combined with convex weights. The final weights are Swin-S 0.4, DINOv2 0.3, texture 0.3 and ConvNeXt-Tiny 0 (`final_stack_spec.json`).
3. **Cross-fitted weights.** For every outer fold, the weights were chosen on the other folds only (`cross_fitted_stacking_audit.csv`), so each out-of-fold prediction comes from weights that did not see that fold. The combined score was then Platt-calibrated (`calibration_spec.json`).

The ResNet18 sensitivity analysis is also an ensemble: within each fold it averages several models trained with different seeds (with flip averaging) and soft-votes them with a logistic-regression model on pretrained embeddings (`resnet18_internal_Colab.ipynb`).

**Reruns.** The run used seed 20260809 with deterministic cuDNN settings, but it ran on a Colab GPU with mixed precision. A rerun on other hardware, driver or library versions can therefore give slightly different values. The values in the manuscript are those of the archived outputs in `01_selected_ensemble_V7/results/`, and they can be recomputed from these files without a GPU (see Verification). The archived outputs were not edited after the run.

## Limitations

- **No trained weights.** They were not retained. Reproduction requires GPU retraining with PI-CAI. Results can differ slightly with other library versions or hardware, because the run used a single recorded seed (20260809).
- **Prostate158 was seen in earlier versions.** It had been used to evaluate earlier project versions. The reported pipeline was chosen among the five most recent versions after their Prostate158 results were known (`version_history/VERSION_COMPARISON.csv`). Within the reported run, the lock preceded the download and predictions preceded label reading. The external result is still exploratory and subject to selection optimism.
- **Not patient-level.** Internal estimates are image-family-level, because patient identity was unavailable.
- **Thresholds are optimistic internally.** Thresholds were chosen on the same out-of-fold predictions, so internal threshold-dependent metrics are optimistic. The stacking is cross-fitted, not a fully nested evaluation of the whole pipeline.
- **ResNet18 reuses its folds.** Checkpoint selection, temperature scaling and the high-sensitivity threshold of the ResNet18 analysis reused the evaluation folds, so its metrics are likely optimistic.
- **Explainability figures come from another model.** Grad-CAM and UMAP figures come from an auxiliary Swin model of a later run, not from the selected ensemble.
- **Reader comparison is descriptive only.** Per-case reader ratings were not kept, so no paired reader–AI comparison was performed.
- **Unreported secondary analysis.** `prostate158_secondary_target_domain_cv_*` is a secondary within-Prostate158 cross-validation. It is not external validation and is not reported in the manuscript.

## Wording in archived files that the manuscript corrects

These files were written during the run and are kept unchanged. Where they differ from the manuscript, the manuscript is correct:
- **"Prespecified" pipeline.** `AUTOMATIC_METHODS_DRAFT.md` and the V7 notebook introduction call the pipeline "prespecified". The pipeline version was chosen after earlier Prostate158 results were known.
- **Reader cases described as different.** `radiologist_and_literature_comparison.csv`, `V7_GOAL_AUDIT.json`, `manuscript_claim_audit.csv`, `AUTOMATIC_RESULTS_DRAFT.md` and the last cell of the V7 notebook describe the reader and AI cases as non-overlapping or different. The 22 reader images are a subset of the institutional set.
- **ResNet18 notebook framing.** The notebook describes the analysis as "patient-level", calls its threshold "never tuned on test", and frames it as beating radiologist sensitivity. Patient identity was unavailable, the threshold reused the evaluation folds, and no reader-superiority claim is made.

## External data

PI-CAI: https://pi-cai.grand-challenge.org/. Prostate158: https://doi.org/10.5281/zenodo.6481141 (training) and https://doi.org/10.5281/zenodo.6592345 (test).

The code is released under the MIT License (see `LICENSE` in the repository root). The license covers the code only. It does not cover the institutional images or any third-party dataset or model, which keep their own access conditions.
