# Held-out fold results

Each fold contains 57 test patients. Each score is computed from all 8,835 native axial planes in that fold.

[Patient assignments](assignments.json) · [Per-fold counts and timings](../results/per-fold.csv) · [Confusion matrices](../results/confusion-matrices.md) · [Five-fold means](../../README.md#five-fold-comparison)

## Fold 1

| Method | Pixel Dice (%) | Pixel precision (%) | Pixel recall (%) | Object precision (%) | Object recall (%) | MRI-to-mask time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ranjbarzadeh et al. (2024)](https://doi.org/10.1016/j.compbiomed.2023.107723) · Two-branch Figure 7 CNN reconstruction | 91.3981 | 92.5703 | 90.2552 | 90.6840 | 48.7385 | 13 min 43 s |
| [Li et al. (2019)](https://doi.org/10.1016/j.compbiomed.2019.03.014) · Independent improved FCN cascade | 89.4348 | 93.7665 | 85.4856 | 86.6045 | 41.6083 | 29.15 s |
| [Alqazzaz et al. (2019)](https://doi.org/10.1007/s41095-019-0139-y) · SegNet + decision tree | 71.1618 | 93.6203 | 57.3937 | 66.1380 | 36.8239 | 6 min 10 s |
| [Wang et al. (2019)](https://doi.org/10.3389/fncom.2019.00056) · WNet / TNet / ENet cascade | 91.3013 | 94.2871 | 88.4989 | 81.2712 | 50.5696 | 7 min 8 s |
| [Hu and Razmjooy (2021)](https://doi.org/10.1002/ima.22495) · FLAIR mask stage | 30.3907 | 18.3234 | 89.0117 | 23.9539 | 76.5167 | 13.86 s |

## Fold 2

| Method | Pixel Dice (%) | Pixel precision (%) | Pixel recall (%) | Object precision (%) | Object recall (%) | MRI-to-mask time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ranjbarzadeh et al. (2024)](https://doi.org/10.1016/j.compbiomed.2023.107723) · Two-branch Figure 7 CNN reconstruction | 90.0483 | 88.9524 | 91.1716 | 80.7646 | 55.9230 | 13 min 38 s |
| [Li et al. (2019)](https://doi.org/10.1016/j.compbiomed.2019.03.014) · Independent improved FCN cascade | 89.0965 | 89.4500 | 88.7457 | 63.6788 | 49.5262 | 28.68 s |
| [Alqazzaz et al. (2019)](https://doi.org/10.1007/s41095-019-0139-y) · SegNet + decision tree | 68.3705 | 92.8944 | 54.0907 | 59.2197 | 38.6794 | 6 min 2 s |
| [Wang et al. (2019)](https://doi.org/10.3389/fncom.2019.00056) · WNet / TNet / ENet cascade | 91.7165 | 92.7934 | 90.6643 | 82.2296 | 50.7623 | 6 min 54 s |
| [Hu and Razmjooy (2021)](https://doi.org/10.1002/ima.22495) · FLAIR mask stage | 22.7687 | 13.0915 | 87.3024 | 21.6329 | 74.6910 | 14.34 s |

## Fold 3

| Method | Pixel Dice (%) | Pixel precision (%) | Pixel recall (%) | Object precision (%) | Object recall (%) | MRI-to-mask time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ranjbarzadeh et al. (2024)](https://doi.org/10.1016/j.compbiomed.2023.107723) · Two-branch Figure 7 CNN reconstruction | 90.9028 | 90.9000 | 90.9057 | 86.9409 | 53.0692 | 16 min 48 s |
| [Li et al. (2019)](https://doi.org/10.1016/j.compbiomed.2019.03.014) · Independent improved FCN cascade | 87.4019 | 89.7477 | 85.1755 | 86.4828 | 44.4168 | 28.91 s |
| [Alqazzaz et al. (2019)](https://doi.org/10.1007/s41095-019-0139-y) · SegNet + decision tree | 71.6751 | 92.7738 | 58.3948 | 61.0676 | 37.3457 | 6 min 20 s |
| [Wang et al. (2019)](https://doi.org/10.3389/fncom.2019.00056) · WNet / TNet / ENet cascade | 91.4648 | 92.4037 | 90.5447 | 84.4685 | 51.1859 | 7 min 8 s |
| [Hu and Razmjooy (2021)](https://doi.org/10.1002/ima.22495) · FLAIR mask stage | 25.2907 | 14.7907 | 87.1811 | 22.1934 | 76.2192 | 15.18 s |

## Fold 4

| Method | Pixel Dice (%) | Pixel precision (%) | Pixel recall (%) | Object precision (%) | Object recall (%) | MRI-to-mask time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ranjbarzadeh et al. (2024)](https://doi.org/10.1016/j.compbiomed.2023.107723) · Two-branch Figure 7 CNN reconstruction | 91.5262 | 91.7426 | 91.3109 | 93.6970 | 52.6772 | 24 min 46 s |
| [Li et al. (2019)](https://doi.org/10.1016/j.compbiomed.2019.03.014) · Independent improved FCN cascade | 90.2058 | 89.6903 | 90.7272 | 74.1493 | 50.2116 | 28.96 s |
| [Alqazzaz et al. (2019)](https://doi.org/10.1007/s41095-019-0139-y) · SegNet + decision tree | 72.4011 | 92.0209 | 59.6773 | 56.4550 | 43.8307 | 6 min 14 s |
| [Wang et al. (2019)](https://doi.org/10.3389/fncom.2019.00056) · WNet / TNet / ENet cascade | 91.6494 | 90.9019 | 92.4094 | 76.2438 | 57.3545 | 7 min 29 s |
| [Hu and Razmjooy (2021)](https://doi.org/10.1002/ima.22495) · FLAIR mask stage | 25.7056 | 15.0773 | 87.1151 | 20.5650 | 74.7407 | 14.65 s |

## Fold 5

| Method | Pixel Dice (%) | Pixel precision (%) | Pixel recall (%) | Object precision (%) | Object recall (%) | MRI-to-mask time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ranjbarzadeh et al. (2024)](https://doi.org/10.1016/j.compbiomed.2023.107723) · Two-branch Figure 7 CNN reconstruction | 90.9199 | 91.6699 | 90.1821 | 93.4422 | 48.5784 | 13 min 40 s |
| [Li et al. (2019)](https://doi.org/10.1016/j.compbiomed.2019.03.014) · Independent improved FCN cascade | 88.5716 | 93.7039 | 83.9723 | 86.2680 | 41.2417 | 28.90 s |
| [Alqazzaz et al. (2019)](https://doi.org/10.1007/s41095-019-0139-y) · SegNet + decision tree | 69.4688 | 93.3759 | 55.3081 | 60.7790 | 37.4382 | 6 min 9 s |
| [Wang et al. (2019)](https://doi.org/10.3389/fncom.2019.00056) · WNet / TNet / ENet cascade | 89.9651 | 88.3423 | 91.6487 | 69.5792 | 54.3675 | 7 min 19 s |
| [Hu and Razmjooy (2021)](https://doi.org/10.1002/ima.22495) · FLAIR mask stage | 22.9650 | 13.2527 | 85.9636 | 21.5746 | 73.8324 | 15.62 s |
