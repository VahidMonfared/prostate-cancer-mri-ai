# Internal-only results (auto-generated)

Repeated patient-level CV | ResNet18 multi-seed ensemble + soft-vote | temperature scaling
High-sensitivity operating point tuned on validation only (target Sens>=0.90).

Files: tables/internal_oof.csv, tables/within_source_512.csv, tables/compare_pdf_vs_ours.csv,
figures/roc_internal.png, figures/umap.png, gradcam/gradcam_panel.png

Note: AUC will be below the PDF's 0.905 because harmonization removes the resolution/intensity
shortcut. The high-sensitivity point is the honest, defensible way to beat radiologist sensitivity.