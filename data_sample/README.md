# Random sample of institutional T2-weighted images

> [!IMPORTANT]
> **These images are a RANDOM SAMPLE (81 of 162), not the full dataset. The complete dataset is available from the authors on request.**

This folder contains a **random, incomplete sample** of the institutional T2-weighted prostate MRI images used in the analysis reported in RPTE-D-26-00472. It is provided for illustration and so that the code can be tried on real inputs.

- 81 of the 162 exported images: 51 of 102 cancer images and 30 of 60 non-cancer images (50% of each class).
- Drawn at random with a fixed seed (20261129) by `sample_images.py`. `SAMPLE_MANIFEST.csv` lists each file with its label, source archive and SHA-256 checksum.
- Files are unmodified copies of the exported images.
- Labels come from the folder names (cancer / non-cancer).

**This is not the full dataset.** The 162 images form 85 near-duplicate image families, and the sample was drawn per file, not per family. The reported results cannot be reproduced from this sample alone. The complete institutional dataset is available on request, subject to institutional approval and data-use terms, as stated in the manuscript.

The study was approved by the Ethics Committee of Golestan University of Medical Sciences (IR.GOUMS.REC.1401.431). If you use these images, please cite the manuscript.

The images are not covered by the MIT License of the code.
