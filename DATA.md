# Data provenance

This reconstruction uses the BraTS 2018 labeled training release. The cohort has 210 HGG and 75 LGG cases. Each contributes four registered 240 × 240 × 155 MRI volumes and one annotation volume. The whole-tumor reference uses all nonzero BraTS labels. All 44,175 axial slices are scored.

[BraTS 2018 data description](https://www.med.upenn.edu/cbica/brats2018/data.html) · [Request the dataset through CBICA](https://www.med.upenn.edu/cbica/brats2018/registration.html)

The original workspace includes `data/brats2018/` and `data/MICCAI_BraTS_2018_Data_Training.zip`. The acquisition archive is 2,325,982,089 bytes and its SHA-256 is `0b4ef5571a46df078dcf6d54e74bcdae8cf8e39dbc266a91ba98279087316e44`. `cohort/data-manifest.json` lists the case inventory. `cohort/folds.json` records actual fit, validation and test membership. The same case assignments are available in the [public split manifest](benchmarks/folds/assignments.json).

The raw MRI and labels remain available from the BraTS provider and the original local workspace. The authored binary predictions and MRI-derived replay inputs describe the selected model. The detailed local atlas includes reference-based error review. The web atlas displays model output silhouettes and aggregate measurements for the chosen examples.
