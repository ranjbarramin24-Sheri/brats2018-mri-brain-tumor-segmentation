# BraTS 2018 comparison

The five methods use the same patient-level split of the 285 labeled BraTS 2018 cases. Each fold fits on 200 cases, reserves 28 for validation, and tests on 57. Each case appears in the test set once. The comparison uses the unweighted mean of the five fold metrics and evaluates all 155 native axial slices per patient.

- [Summary table](../README.md#five-fold-comparison)
- [Individual fold tables and patient assignments](folds/README.md)
- [Five-fold summary CSV](results/summary.csv)
- [Per-fold metrics, confusion counts, and timings](results/per-fold.csv)
- [Pixel confusion matrices and object hit and miss counts](results/confusion-matrices.md) · [Download counts CSV](results/confusion-counts.csv)
- [Comparator training-stage receipts](results/training-stages.csv) and [Figure 7 training log](../docs/assets/cnn-training-epochs.csv)

## Implementations

The comparator methods are independent implementations based on the information available in their cited articles. The Wang implementation also uses the authors' available source for the network topology. The scores and times come from runs on the stated BraTS 2018 cohort.

| Method | Configuration measured | Source |
| --- | --- | --- |
| Ranjbarzadeh et al. (2024) | MRI-only reconstruction with the tuned Figure 7 CNN, eight fixed inputs from Table 4 row 10, and MRI-guided final mask refinement | [Model details](../MODEL.md) · [CNN](../figure7_cnn.py) · [Mask composition](../replay.py) |
| Li et al. (2019) | Independent slice-wise Inception and up-skip FCN cascade with three stages, each trained for 20 epochs. Layer widths and the probability-map handoff are declared reconstruction choices. | [Li cascade](code/li_cascade.py) |
| Alqazzaz et al. (2019) | Four modality-specific SegNets trained for 80 epochs each, N4 correction, slice-wise normalization, classwise probability maxima, and a depth-15 decision tree | [SegNet Max DT](code/segnet.py) |
| Wang et al. (2019) | Three-view WNet, TNet and ENet cascade with 30,000 updates per stage and view, BF16 CUDA inference, and 20 test-time augmentation votes per stage. The optional uncertainty CRF is outside this configuration. | [Wang cascade](code/wang_cascade.py) · [Upstream attribution and license](code/THIRD_PARTY.md) |
| Hu and Razmjooy (2021) | Documented FLAIR mask stage with median filtering, Kapur thresholding, and morphology. The paper's downstream feature selection and diagnostic classifier are outside this segmentation endpoint. | [FLAIR mask stage](code/hu_segmentation.py) |

## Evaluation and timing

- Binary whole-tumor references are the union of BraTS labels 1, 2 and 4. Pixel metrics use the full binary mask on each slice. Object precision and recall use the final predicted and reference components in each axial plane, with enclosed islands grouped under their outer component. One shared pixel counts as a hit. See the [common scorer](../evaluate.py).
- Test time covers MRI input reads, method-specific preprocessing, the configured model and postprocessing, and writing the final native mask. Times are wall-clock totals across five folds. Ground truth is opened during separate scoring after prediction.
- The saved model and the three CUDA comparators ran on the same RTX 4090 Laptop system, with four patient workers. The Li, SegNet and Wang runs used one GPU inference queue. The Hu mask stage ran on CPU using FLAIR input.
- The raw MRI timing runs reproduced the saved masks and fold counts for the saved model, Li, SegNet and Wang. The timings and per-fold counts are available in [per-fold.csv](results/per-fold.csv). The Hu scoring time is recorded as a five-fold total.
- Training totals come from the original training runs. The saved model's time covers the CNN at 40 epochs per fold using prepared features. SegNet's training total includes the decision tree. The saved pipeline was selected during earlier experiments on this cohort, so the results describe a retrospective comparison on that cohort.

## Run the comparator code

Install Python 3.10 or later and CUDA-capable PyTorch 2.5.1 for Li, SegNet and Wang. The measured runs used PyTorch 2.5.1 with CUDA 11.8. Install the remaining dependencies from the repository root.

```bash
python -m pip install -r benchmarks/code/requirements.txt
```

Place the official labeled cases in `data/brats2018/HGG` and `data/brats2018/LGG`, or set `BRATS2018_DATA` to the parent of the HGG and LGG directories. The scripts use the published [patient assignments](folds/assignments.json) and write run artifacts under `benchmark-runtime/` by default. Each command accepts `--root` to select a different artifact directory. Keep the same root for all stages of a run.

SegNet training expects `vgg16-397923af.pth` under `benchmark-runtime/sources/`. The script checks the initialization file's hash. [ImageNet VGG16 weights](https://download.pytorch.org/models/vgg16-397923af.pth)

```bash
python benchmarks/code/cohort.py wang
python benchmarks/code/cohort.py segnet

python benchmarks/code/li_cascade.py fit
python benchmarks/code/li_cascade.py predict
python benchmarks/code/li_cascade.py assess

python benchmarks/code/segnet.py fit --profile paper-schedule
python benchmarks/code/segnet.py predict --profile paper-schedule
python benchmarks/code/segnet.py assess --profile paper-schedule

python benchmarks/code/wang_cascade.py fit --profile paper-schedule --endpoint cascade
python benchmarks/code/wang_cascade.py predict --profile paper-schedule --endpoint cascade
python benchmarks/code/wang_cascade.py assess --profile paper-schedule --endpoint cascade

python benchmarks/code/hu_segmentation.py predict --modality flair
python benchmarks/code/hu_segmentation.py assess --modality flair
```

The fit, predict and assess commands accept `--fold 1` for a single-fold run and default to all five. Prediction exports binary masks in the native grid. Assessment verifies the prediction seal and then computes the metrics using the corresponding ground truths.

With trained checkpoints, sealed masks and fold metrics in place, run the raw-input test timer for Li, SegNet and Wang. It regenerates the preprocessed volumes from the original NIfTI files before inference and verifies the new masks against the sealed run. The Hu prediction command records CPU MRI-to-mask time in each fold's `thresholds.json`.

```bash
python benchmarks/code/raw_test_timing.py --workers 4 --output benchmark-runtime/raw-mri-timing
```

The published CSVs record the original benchmark. The [common scorer](../evaluate.py) computes pixel and object counts from the final masks and references. Run `python benchmarks/code/export_confusion.py` to regenerate the confusion tables from the verified per-fold CSV. For the saved model's Figure 7 checkpoints and scoring or replay instructions, see the [root model guide](../MODEL.md) and [reproduction help](../HELP.md).

## Papers

- Ranjbarzadeh et al. (2024). [Brain tumor segmentation based on optimized convolutional neural network and improved chimp optimization algorithm](https://doi.org/10.1016/j.compbiomed.2023.107723).
- Li, Li, and Wang (2019). [A novel end-to-end brain tumor segmentation method using improved fully convolutional networks](https://doi.org/10.1016/j.compbiomed.2019.03.014).
- Alqazzaz et al. (2019). [Automated brain tumor segmentation on multi-modal MR image using SegNet](https://doi.org/10.1007/s41095-019-0139-y).
- Wang et al. (2019). [Automatic Brain Tumor Segmentation Based on Cascaded Convolutional Neural Networks With Uncertainty Estimation](https://doi.org/10.3389/fncom.2019.00056).
- Hu and Razmjooy (2021). [Brain tumor diagnosis based on metaheuristics and deep learning](https://doi.org/10.1002/ima.22495).
