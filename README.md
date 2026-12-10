# BraTS 2018 MRI-only whole-tumor segmentation

[Test image gallery](test-results/README.md) · [CNN source](figure7_cnn.py) · [Model and feature provenance](MODEL.md)

An evaluated reconstruction of the two-branch Figure 7 CNN with eight object features. The selected model adds MRI-only contour and object filtering, multi-slice shape recovery, and closed axial hole filling.

## Five-fold comparison

Each method was evaluated on the same 285 BraTS 2018 patients and five held-out folds. Every patient appears in one test fold. The metrics are unweighted means of the five fold values. The comparator implementations follow the information available in their cited articles.

| Method and paper | Pixel Dice (%) | Pixel precision (%) | Pixel recall (%) | Object precision (%) | Object recall (%) | Training total | MRI-to-mask test total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ranjbarzadeh et al. (2024)](https://doi.org/10.1016/j.compbiomed.2023.107723) · Two-branch Figure 7 CNN reconstruction | 90.9591 | 91.1671 | 90.7651 | 89.1057 | 51.7973 | 49.0 s | 1 h 22 min 34 s |
| [Li et al. (2019)](https://doi.org/10.1016/j.compbiomed.2019.03.014) · Independent improved FCN cascade | 88.9421 | 91.2717 | 86.8213 | 79.4367 | 45.4009 | 53 min 51 s | 2 min 25 s |
| [Alqazzaz et al. (2019)](https://doi.org/10.1007/s41095-019-0139-y) · SegNet + decision tree | 70.6154 | 92.9371 | 56.9729 | 60.7319 | 38.8236 | ≈40 h 28 min | 30 min 54 s |
| [Wang et al. (2019)](https://doi.org/10.3389/fncom.2019.00056) · WNet / TNet / ENet cascade | 91.2194 | 91.7457 | 90.7532 | 78.7585 | 52.8479 | ≈17 h 58 min | 35 min 58 s |
| [Hu and Razmjooy (2021)](https://doi.org/10.1002/ima.22495) · FLAIR mask stage | 25.4241 | 14.9071 | 87.3148 | 21.9839 | 75.2000 | No training | 1 min 13.7 s (CPU) |

Full test time covers loading the original BraTS images, method-specific preprocessing, inference, postprocessing, and writing the final mask. Metric computation was timed separately. The Hu row covers the FLAIR mask stage. The saved model training time covers the CNN on eight prepared features.

[Method implementations and run instructions](benchmarks/README.md#implementations) · [Confusion matrices for all five methods](benchmarks/results/confusion-matrices.md) · [Fold-by-fold results](benchmarks/folds/README.md) · [Download summary CSV](benchmarks/results/summary.csv)

## Fixed feature subset and CNN settings

The reconstruction fixes the eight inputs **1, 2, 4, 11, 14, 15, 16, and 17** from the best-performing subset reported in Table 4, row 10. The two-branch Figure 7 CNN uses the tuned configuration with Adam, learning rate 0.001, batch size 1,000, and dropout 0.20. The archived fold checkpoints were trained for 40 epochs. The IChOA and SVM feature-selection experiment and its results are outside this benchmark's scope. [Model configuration](MODEL.md)

The evaluation covers 285 BraTS 2018 patients and 44,175 native axial slices. The fold metrics use the final binary whole-tumor masks. See the [report source](docs/index.html), the [reproduction help](docs/help.html), [per-fold counts](docs/assets/five-fold.csv), and [training logs](docs/assets/cnn-training-epochs.csv).

`evaluate.py` checks the native masks and recomputes the metrics from the official reference. `replay.py` rebuilds the exact final masks from the released MRI-only evidence. The original acquisition and reference images are provided by the official dataset. [Request BraTS 2018](https://www.med.upenn.edu/cbica/brats2018/registration.html)

The published experiment and this reconstructed variant have different provenance. The cohort was reused while selecting the reconstructed variant. For sources and formal citations, see the results page. [Original paper](https://doi.org/10.1016/j.compbiomed.2023.107723)
