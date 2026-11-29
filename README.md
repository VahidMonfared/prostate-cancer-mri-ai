# T2-weighted MRI-only prostate cancer classification under data scarcity

Code, result exports and an image sample for the manuscript **"Cross-domain evaluation of T2-weighted MRI-only prostate cancer classification under data scarcity"** (Radiological Physics and Technology, manuscript RPTE-D-26-00472).

Vahid Monfared, Mohammad Hadi Gharib, Ali Sabri, Maryam Shahali, Farid Rashidi, Amit Mehta, Reza Rawassizadeh

![License: MIT (code)](https://img.shields.io/badge/code%20license-MIT-blue) ![Python 3](https://img.shields.io/badge/python-3-blue) ![Research use only](https://img.shields.io/badge/use-research%20only-lightgrey)

> [!IMPORTANT]
> **The images in [`data_sample/`](./data_sample/) are a RANDOM SAMPLE, not the full dataset.** They are 81 of the 162 institutional images (51 cancer, 30 non-cancer), drawn at random for illustration. The reported results cannot be reproduced from this sample alone. **The complete dataset is available from the authors on request**, subject to institutional approval and data-use terms.

## Overview

We evaluated whether a classifier that uses only T2-weighted imaging (T2WI) keeps its discrimination under severe data scarcity and under a shift from local two-dimensional exports to external volumetric MRI.

- **Institutional data:** 162 T2WI exports. Exact and perceptual deduplication produced 85 image families (50 cancer, 35 non-cancer).
- **Public representation learning:** 1,105 PI-CAI cases from 1,097 patients.
- **Model:** a cross-fitted ensemble that averages four branches (Swin-S, DINOv2 features, texture/radiomics features and ConvNeXt-Tiny), followed by Platt calibration.
- **External evaluation:** 158 Prostate158 examinations, without any Prostate158 training or calibration, and without DWI, ADC or lesion masks.

![Study workflow](./figures/fig1_workflow.png)

## Key results

| Evaluation | n | ROC-AUC (95% CI) | Average precision |
|---|---|---|---|
| Institutional, family-grouped out-of-fold | 85 families | 0.811 (0.716–0.898) | 0.883 |
| Prostate158, exploratory external | 158 examinations | 0.728 (0.635–0.805) | 0.803 |
| ResNet18, internal-only sensitivity analysis | 69 images | 0.836 (0.725–0.927) | – |

At the locked threshold, Prostate158 sensitivity was 0.794 and specificity was 0.571. A metadata-only negative control reached an institutional ROC-AUC of 0.870, which shows that acquisition and export characteristics were strongly associated with class. See the manuscript for the full interpretation.

![ROC and precision-recall curves](./figures/fig2_roc_pr.png)

![Confusion matrices at the locked threshold](./figures/fig3_confusion_matrices.png)

## How the model was built

The final pipeline was developed over many runs. Across those runs we changed and combined preprocessing, feature sets, branches and ensemble settings. **The final prediction is an average (ensemble) of several models, not the output of one network.** This repository contains the final pipeline and the archived outputs of the reported run. Earlier intermediate runs are not included. The results of the five most recent versions are listed in [`version_history/VERSION_COMPARISON.csv`](./RPTE-D-26-00472_selected_analysis/version_history/VERSION_COMPARISON.csv).

The details, including the three levels of averaging and the ensemble weights, are in the [analysis README](./RPTE-D-26-00472_selected_analysis/README.md#how-the-reported-pipeline-was-developed).

## Repository structure

| Path | Content |
|---|---|
| [`RPTE-D-26-00472_selected_analysis/`](./RPTE-D-26-00472_selected_analysis/) | Notebooks, result exports and verification scripts of the reported analysis |
| [`data_sample/`](./data_sample/) | **Random sample** of 81 of the 162 institutional images, with manifest and sampling script |
| [`figures/`](./figures/) | Figures 1–3 of the manuscript |
| `LICENSE` | MIT License for the code |
| Other files in the root | Earlier project versions (see below) |

## Quick start: verify the reported numbers

No GPU or images are needed. The scripts recompute the reported values from the archived outputs.

```bash
git clone https://github.com/VahidMonfared/prostate-cancer-mri-ai
cd prostate-cancer-mri-ai/RPTE-D-26-00472_selected_analysis
pip install numpy pandas scikit-learn scipy
python verification/verify_reported_numbers.py 01_selected_ensemble_V7/results
python verification/reader_denominator_check.py
```

To rerun the full pipeline, open `01_selected_ensemble_V7/selected_ensemble_V7_Colab.ipynb` in Google Colab with a GPU runtime. It needs PI-CAI, Prostate158 and the complete institutional image set. Trained weights were not retained. A rerun on different hardware or library versions can give slightly different values. The values in the manuscript are those of the archived outputs.

## Data

- **Institutional images:** [`data_sample/`](./data_sample/) contains a **random 50% sample per class** (81 of 162 images, seed 20261129). It is **not the full dataset** and is intended for illustration and for trying the code. The complete set is available on request, subject to institutional approval and data-use terms.
- **PI-CAI:** https://pi-cai.grand-challenge.org/
- **Prostate158:** https://doi.org/10.5281/zenodo.6481141 (training) and https://doi.org/10.5281/zenodo.6592345 (test)

The study was approved by the Ethics Committee of Golestan University of Medical Sciences (IR.GOUMS.REC.1401.431).

## Limitations

- Internal estimates are at the level of image families, not patients, because patient identity was unavailable.
- The external evaluation is exploratory. Earlier project versions had been evaluated on Prostate158 before this version was selected.
- Thresholds were selected on internal out-of-fold predictions, so internal threshold-dependent metrics are optimistic.
- The reader comparison is descriptive only.
- This is research code. It is not a medical device and is not intended for clinical use.

## Earlier versions in this repository

The following files belong to earlier versions of the project. Their cohorts, models and results are **not** the analysis reported in RPTE-D-26-00472.

| File | Content |
|---|---|
| `final_resnet18.py`, `final_swin_model.py`, `final_transformer_vit.py` | Earlier ResNet18, Swin and ViT experiments |
| `svm_lr_external_resting_results.py` | Earlier classical-model and external-evaluation code |
| `stable_diff_genai_images_prostate.py` | Earlier synthetic-image experiment |
| `ProstateAgent_Recovered_Colab_Code.zip` | Later ProstateAgent workflows |
| `T2_prostate_code_repository_notebooks.zip` | Additional archived notebooks |
| `README(20260920-175629).md` | Earlier README describing these files |

Earlier study on arXiv: https://arxiv.org/abs/2603.18460. Related demonstration: https://huggingface.co/spaces/VahidMonfared/ProstateCancerAgent.

## Citation

If you use this code or the image sample, please cite the manuscript. A full reference will be added here after publication.

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code only. It does not cover the institutional images, including `data_sample/`, or any third-party dataset or model, which keep their own access conditions.

## Contact

Vahid Monfared (vahidm@bu.edu) and Reza Rawassizadeh (rezar@bu.edu), Boston University Metropolitan College.
