# Reproduction help

## Load the cohort and inspect masks

Extract the complete archive to a drive with sufficient free space. Obtain the BraTS 2018 labeled training release and keep the original HGG and LGG case directories under a common data root. A case contains T1, contrast-enhanced T1, T2, FLAIR and its `_seg.nii.gz` reference. The prediction name is given in `masks/native-mask-export.json`. Load the corresponding MRI and `_whole_tumor.nii.gz` file together in a NIfTI viewer. Each prediction is binary on the original 240 × 240 × 155 grid.

[Dataset notes and request link](DATA.md) · [Official BraTS data description](https://www.med.upenn.edu/cbica/brats2018/data.html)

Run the published evaluator with Python 3.10 or later. NumPy, SciPy and nibabel are sufficient for checking and replaying the masks. PyTorch is required for CNN execution. Install the matching CUDA build separately if working with the training sources.

```bash
python -m pip install -r requirements.txt
python evaluate.py --masks masks
python evaluate.py --masks masks --data /path/to/BraTS2018 --output verified-results
python replay.py --recipe replay --output replayed-masks
python evaluate.py --masks replayed-masks --data /path/to/BraTS2018 --output replayed-results
```

`evaluate.py --masks masks` checks file hashes for all patients. The `--data` run checks affine, pixel signatures and cohort membership, then re-counts all pixels and both object denominators. When `results/five-fold.csv` is available, all five recomputed confusion records must match it exactly. The replay starts with the sealed protected CNN-derived masks and the selected MRI-derived additions and removals. It recomputes closed-hole filling and checks the result against the native binary signature for every patient. Re-encoding a NIfTI can change the compressed file hash across library versions. The binary signature and affine are the reconstruction checks.

## Model and training

The localized ROI uses FLAIR, T2, T1ce and axial continuity. The four registered MRI sequences continue to preprocessing. Folds 1, 4 and 5 use robust axial intensity harmonization. Folds 2 and 3 use a masked median blend for T1ce and FLAIR. Within the ROI, Z-score each channel and threshold at 0.90. A seed needs at least two channels above threshold. One adjacent pixel layer can be included with one channel's support. Candidate regions use in-plane 8-connectivity and a four-pixel minimum for this stage. Feature IDs in order are 1 dissimilarity, 2 homogeneity, 4 variance, 11 eccentricity, 14 area, 15 FLAIR–T1 overlap, 16 FLAIR–T1ce overlap and 17 FLAIR–T2 overlap.

The two Figure 7 branches each have four 1-D convolutions and pool after the third convolution. Their output has 80 channels of length five. It flattens to 400 values, uses 0.20 dropout in training and a linear layer with two logits. One feature row represents one candidate. The selected protected reconstruction carries more than one fold-specific checkpoint lineage of this architecture. The retrained lineage has 40 measured CUDA epochs per fold, with Adam at 0.001, a 1.25 loss weight for positive regions up to 128 pixels, and hard negatives. Raw per-epoch loss, CUDA time, step counts, model settings and weight hashes accompany the checkpoints.

At post-processing, the selected method applies the frozen pixel additions and trims from cross-fitted MRI boundary calibration and the axial multi-slice recovery. It also trims independently identified false regions and carries forward the protected witness points. It then fills closed axial holes. Test references were opened only for separate metrics and the example/error review. Details of the authored implementation and cached evidence are in `source/`, evidence manifests, and `inventory.json`. The historical scripts in `source/` use the original workspace layout and its prepared candidate, training and calibration caches. Running the final composer from raw MRI alone on a new patient is outside the verified replay. The portable commands above reproduce the archived masks from their sealed MRI evidence and score them from BraTS labels.

## Read the confusion counts

For pixels, compare the union of predicted foreground pixels to the union of reference foreground on each original 2D slice and sum the counts within a fold. A complete four-cell confusion table uses rows for the reference and columns for the prediction. Dice is `2TP/(2TP+FP+FN)`, precision is `TP/(TP+FP)` and recall is `TP/(TP+FN)`.

For objects, first group in-plane 8-connected parts. If an island is entirely enclosed by another region on the same slice, count it with the outer region on its own side. Separate external objects count independently. Even one shared foreground pixel makes a hit. For object precision count predicted objects with any reference overlap and divide by all predicted objects. For object recall count reference objects with any prediction overlap and divide by all reference objects. One prediction can hit multiple reference objects, so the two hit counts can differ. The fold table provides both denominators and separate misses. It uses no true-negative object count because there is no corresponding finite list of background objects.

## Inspect examples

Patient Dice determines which cases are selected for the high and low groups. A high-case plate shows a relatively large reference-bearing slice with high Dice. A low-case plate shows the slice with the most false-positive plus false-negative pixels. The figures indicate which operation is shown and include the actual counts for that plane. The individual selection is for visual audit only. All patients and slices remain in the reported metrics. The `examples/masks/case-XX.npz` array names match the panels. The `enhanced_flair` field is an intensity image and `z_vote_count` is the number of modalities above the threshold at each pixel.

## Comparator code and raw MRI timings

The comparator guide includes the five-fold metrics and times, the case assignments, and commands for the independent article-based implementations. [Open the guide](benchmarks/README.md)
