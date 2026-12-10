# Figure 7 CNN

The saved MRI-only model uses a two-branch 1-D CNN. A sample is one candidate object with eight ordered features from Table 4 row 10. Standardize the feature row with the training fold's archived center and scale before inference.

[Read the complete CNN class](figure7_cnn.py) · [See the tensor shapes and pooling positions](docs/assets/figure7-cnn-architecture.png) · [Verify the five checkpoint parity checks](figure7-parity.json)

| Stage | Upper branch | Lower branch |
| --- | --- | --- |
| Input channels × feature length | 1 × 8 | 1 × 8 |
| Conv 1 + ReLU | 8 × 8 | 8 × 8 |
| Conv 2 + ReLU | 8 × 8 | 16 × 8 |
| Conv 3 + ReLU | 16 × 8 | 32 × 8 |
| Max pooling, kernel 4 and stride 1 | 16 × 5 | 32 × 5 |
| Conv 4 + ReLU | 16 × 5 | 64 × 5 |

The channel-axis concatenation produces 80 × 5. Flatten to 400, apply dropout 0.20 during training, and use a linear layer with two outputs for normal and tumor. Every convolution uses kernel 3, padding 1 and stride 1. The released class produced bitwise identical CPU logits to the archived implementation on 64 deterministic probe rows for each of the five original retrained checkpoints.

The eight input IDs are 1 dissimilarity, 2 homogeneity, 4 variance, 11 eccentricity, 14 area, 15 FLAIR/T1 overlap, 16 FLAIR/T1ce overlap and 17 FLAIR/T2 overlap. The original workspace implementation is `full40_cnn.py`, class `Figure7CNN`, which inherits the channel layout from `object_cnn.py`. This class is the CNN component of the MRI-only pipeline. The selected final masks also use the MRI contour, region filter and axial recovery stages.

The original fold checkpoint files are linked in this repository. [Fold checkpoints](checkpoints) [40-epoch training logs](docs/assets/cnn-training-epochs.csv) · [Full method and review cohort](README.md)

The public source includes the CNN, final mask replay, and evaluation. The complete raw MRI timing run also uses fold-specific ROI models, candidate and calibration artifacts, and the final refinement configuration retained in the research workspace. [Saved model confusion counts](benchmarks/results/confusion-matrices.md#saved-mri-only-model) · [Replay instructions](HELP.md)

## Feature selection and tuned CNN settings

The published IChOA feature search used an SVM to evaluate candidate subsets. This reconstruction assumes that the best-performing subset reported in Table 4, row 10, provides the eight fixed inputs **1, 2, 4, 11, 14, 15, 16, and 17**. The benchmark starts from this subset. The search, SVM evaluation, and their feature-selection results are outside its scope. [Original study](https://doi.org/10.1016/j.compbiomed.2023.107723)

The two-branch CNN uses the tuned configuration with Adam, a learning rate of 0.001, a batch size of 1,000, and dropout of 0.20. Each released checkpoint was retrained for 40 GPU epochs on its fitting fold. Table 3 of the original study lists 50 epochs. [Benchmark and timing details](benchmarks/README.md)
