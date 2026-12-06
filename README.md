# BraTS 2018 MRI-only whole-tumor segmentation

An evaluated reconstruction of the two-branch Figure 7 CNN with eight object features. The selected model adds MRI-only contour and object filtering, multi-slice shape recovery, and closed axial hole filling.

| Metric | Mean across five held-out folds |
| --- | ---: |
| Pixel Dice | 90.9591% |
| Pixel precision | 91.1671% |
| Pixel recall | 90.7651% |
| Object precision | 89.1057% |
| Object recall | 51.7973% |

The evaluation covers 285 BraTS 2018 patients and 44,175 native axial slices. The fold metrics use the final binary whole-tumor masks. See the [report source](docs/index.html), the [reproduction help](docs/help.html), [per-fold counts](docs/assets/five-fold.csv), and [training logs](docs/assets/cnn-training-epochs.csv).

`evaluate.py` checks the native masks and recomputes the metrics from the official reference. `replay.py` rebuilds the exact final masks from the released MRI-only evidence. The original acquisition and reference images are provided by the official dataset. [Request BraTS 2018](https://www.med.upenn.edu/cbica/brats2018/registration.html)

The published experiment and this reconstructed variant have different provenance. The cohort was reused while selecting the reconstructed variant. For sources and formal citations, see the results page. [Original paper](https://doi.org/10.1016/j.compbiomed.2023.107723)


## Downloads

- [Research code and help](docs/downloads/source-and-help.zip)
- [All 285 final binary predictions](docs/downloads/native-predictions.zip)
- [MRI-only inputs for exact mask replay](docs/downloads/mri-only-frozen-replay.zip)

## Inspect the implementation and test outputs

[Figure 7 CNN source](figure7_cnn.py) · [Layer structure and checkpoint parity](MODEL.md) · [Held-out test atlas and 40 image plates](test-results/README.md)
