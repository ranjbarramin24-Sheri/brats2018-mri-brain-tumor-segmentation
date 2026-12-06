# Held-out test masks and MRI examples

Each plate shows one registered axial slice from the selected MRI-only model. It includes T1, T1ce, T2 and FLAIR inputs, the ROI, enhanced FLAIR, Z-score votes, the fused candidates, CNN rebuild mask, protected source, final mask and binary whole-tumor reference. Green indicates overlapping tumor, orange indicates extra foreground, and cyan shows the reference outline or missed tumor. The plate gives pixel and grouped-object counts for that slice.

[Per-fold test scores](five-fold.csv) · [All 285 patient test counts](per-patient.csv) · [Pixel confusion](pixel-confusion.csv) · [Object hits and misses](object-confusion.csv) · [All native predicted masks](../docs/downloads/native-predictions.zip) · [CNN implementation](../MODEL.md)

Twenty high-Dice and twenty low-Dice patients were selected for inspection. Each of the five outer folds contributes four patients in each group. The examples are a review sample. The test table uses every patient and all 155 native slices per patient.

## Four review examples

### case-01 · High Dice · fold 1

Patient Dice 97.32%. Axial slice 58 Dice 98.75%. Pixel counts TP 3913, FP 71, FN 28.

![Four MRI channels, preprocessing, candidate, CNN, final and reference panels](images/case-01.jpg)

### case-05 · Low Dice · fold 1

Patient Dice 65.11%. Axial slice 62 Dice 26.40%. Pixel counts TP 151, FP 98, FN 744.

![Four MRI channels, preprocessing, candidate, CNN, final and reference panels](images/case-05.jpg)

### case-17 · High Dice · fold 3

Patient Dice 97.75%. Axial slice 84 Dice 99.22%. Pixel counts TP 3352, FP 17, FN 36.

![Four MRI channels, preprocessing, candidate, CNN, final and reference panels](images/case-17.jpg)

### case-21 · Low Dice · fold 3

Patient Dice 68.84%. Axial slice 48 Dice 57.03%. Pixel counts TP 842, FP 1268, FN 1.

![Four MRI channels, preprocessing, candidate, CNN, final and reference panels](images/case-21.jpg)

## All 40 plates

| Fold | Group | Native slice | Patient Dice | Slice Dice | Image |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | High Dice | 58 | 97.32% | 98.75% | [case-01](images/case-01.jpg) |
| 1 | High Dice | 99 | 97.08% | 99.25% | [case-02](images/case-02.jpg) |
| 1 | High Dice | 90 | 96.97% | 98.79% | [case-03](images/case-03.jpg) |
| 1 | High Dice | 88 | 96.40% | 98.34% | [case-04](images/case-04.jpg) |
| 1 | Low Dice | 62 | 65.11% | 26.40% | [case-05](images/case-05.jpg) |
| 1 | Low Dice | 65 | 71.64% | 4.88% | [case-06](images/case-06.jpg) |
| 1 | Low Dice | 107 | 73.14% | 79.00% | [case-07](images/case-07.jpg) |
| 1 | Low Dice | 93 | 75.16% | 72.38% | [case-08](images/case-08.jpg) |
| 2 | High Dice | 88 | 96.33% | 98.78% | [case-09](images/case-09.jpg) |
| 2 | High Dice | 101 | 96.19% | 98.44% | [case-10](images/case-10.jpg) |
| 2 | High Dice | 88 | 96.12% | 98.14% | [case-11](images/case-11.jpg) |
| 2 | High Dice | 59 | 95.74% | 98.59% | [case-12](images/case-12.jpg) |
| 2 | Low Dice | 66 | 17.69% | 0.00% | [case-13](images/case-13.jpg) |
| 2 | Low Dice | 53 | 24.07% | 0.00% | [case-14](images/case-14.jpg) |
| 2 | Low Dice | 55 | 54.83% | 27.59% | [case-15](images/case-15.jpg) |
| 2 | Low Dice | 65 | 73.51% | 54.55% | [case-16](images/case-16.jpg) |
| 3 | High Dice | 84 | 97.75% | 99.22% | [case-17](images/case-17.jpg) |
| 3 | High Dice | 73 | 96.90% | 98.50% | [case-18](images/case-18.jpg) |
| 3 | High Dice | 76 | 96.83% | 98.69% | [case-19](images/case-19.jpg) |
| 3 | High Dice | 47 | 96.48% | 98.30% | [case-20](images/case-20.jpg) |
| 3 | Low Dice | 48 | 68.84% | 57.03% | [case-21](images/case-21.jpg) |
| 3 | Low Dice | 94 | 69.58% | 0.00% | [case-22](images/case-22.jpg) |
| 3 | Low Dice | 77 | 73.86% | 66.89% | [case-23](images/case-23.jpg) |
| 3 | Low Dice | 58 | 74.54% | 37.21% | [case-24](images/case-24.jpg) |
| 4 | High Dice | 64 | 97.36% | 98.52% | [case-25](images/case-25.jpg) |
| 4 | High Dice | 68 | 97.10% | 98.35% | [case-26](images/case-26.jpg) |
| 4 | High Dice | 90 | 97.03% | 98.84% | [case-27](images/case-27.jpg) |
| 4 | High Dice | 102 | 96.78% | 98.36% | [case-28](images/case-28.jpg) |
| 4 | Low Dice | 60 | 0.00% | 0.00% | [case-29](images/case-29.jpg) |
| 4 | Low Dice | 47 | 64.87% | 47.16% | [case-30](images/case-30.jpg) |
| 4 | Low Dice | 112 | 70.08% | 0.00% | [case-31](images/case-31.jpg) |
| 4 | Low Dice | 53 | 72.70% | 71.80% | [case-32](images/case-32.jpg) |
| 5 | High Dice | 91 | 97.65% | 98.72% | [case-33](images/case-33.jpg) |
| 5 | High Dice | 101 | 97.54% | 99.02% | [case-34](images/case-34.jpg) |
| 5 | High Dice | 90 | 96.84% | 98.29% | [case-35](images/case-35.jpg) |
| 5 | High Dice | 91 | 96.80% | 98.68% | [case-36](images/case-36.jpg) |
| 5 | Low Dice | 58 | 0.00% | 0.00% | [case-37](images/case-37.jpg) |
| 5 | Low Dice | 60 | 67.06% | 19.77% | [case-38](images/case-38.jpg) |
| 5 | Low Dice | 57 | 67.27% | 0.00% | [case-39](images/case-39.jpg) |
| 5 | Low Dice | 46 | 68.60% | 18.93% | [case-40](images/case-40.jpg) |

MRI and references are from the BraTS 2018 dataset. [CBICA data documentation](https://www.med.upenn.edu/cbica/brats2018/data.html) · [Menze et al.](https://doi.org/10.1109/TMI.2014.2377694) · [Bakas et al.](https://doi.org/10.1038/sdata.2017.117)
