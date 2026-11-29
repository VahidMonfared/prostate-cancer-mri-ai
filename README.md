# Prostate MRI AI

Research code for T2-weighted prostate MRI classification and external evaluation.

**Research use only.** Clinical utility has not been established.

## Radiological Physics and Technology manuscript (RPTE-D-26-00472)

The code, non-image result exports and verification scripts of the analysis reported in the manuscript "Cross-domain evaluation of T2-weighted MRI-only prostate cancer classification under data scarcity" are in [`RPTE-D-26-00472_selected_analysis/`](./RPTE-D-26-00472_selected_analysis/). Start with its [README](./RPTE-D-26-00472_selected_analysis/README.md), which explains:

- where each reported number comes from (internal out-of-fold ROC-AUC 0.811 on 85 image families; Prostate158 ROC-AUC 0.728 on 158 examinations);
- how the pipeline was developed over many runs, and how the final prediction averages several branches (ensemble);
- how to recompute the reported values without a GPU;
- the limitations of the analysis.

## Earlier versions in this repository

All other files in the repository root belong to earlier versions of the project. Their cohorts, models and results are **not** the analysis reported in RPTE-D-26-00472 and should not be compared with it or combined with it.

| File | Content |
|---|---|
| `final_resnet18.py`, `final_swin_model.py`, `final_transformer_vit.py` | Earlier ResNet18, Swin and ViT experiments |
| `svm_lr_external_resting_results.py` | Earlier classical-model and external-evaluation code |
| `stable_diff_genai_images_prostate.py` | Earlier synthetic-image experiment |
| `ProstateAgent_Recovered_Colab_Code.zip` | Later ProstateAgent workflows; see the README inside the archive |
| `T2_prostate_code_repository_notebooks.zip` | Additional archived notebooks |
| `README(20260920-175629).md` | Earlier README describing these files |

The earlier study is available on arXiv: https://arxiv.org/abs/2603.18460. Related demonstration: https://huggingface.co/spaces/VahidMonfared/ProstateCancerAgent.

## Data availability

Public datasets: PI-CAI (https://pi-cai.grand-challenge.org/) and Prostate158 (https://doi.org/10.5281/zenodo.6481141, https://doi.org/10.5281/zenodo.6592345). They must be obtained under their own access conditions.

A random sample of 81 of the 162 institutional T2-weighted images (51 cancer, 30 non-cancer) is in [`data_sample/`](./data_sample/) for illustration. It is not the full dataset, and the reported results cannot be reproduced from it alone. Requests for the complete institutional dataset are subject to institutional approval and data-use terms.

## License

The code is released under the MIT License (see `LICENSE` in the repository root). The license covers the code only. It does not cover the institutional images (including `data_sample/`) or any third-party dataset or model, which keep their own access conditions.
