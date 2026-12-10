# Confusion matrices and object counts

The five test folds contain 57 patients each. Every case is scored on its 155 native axial slices against the binary union of BraTS labels 1, 2 and 4. The pooled matrices sum the five folds. The comparison table gives each fold equal weight when it averages the metrics.

- [Common scoring implementation](../../evaluate.py)
- [Download confusion counts for each fold and the pooled cohort](confusion-counts.csv)
- [Original fold scores and timings](per-fold.csv)

In each pixel matrix, rows are the reference and columns are the final prediction. Pixel Dice uses `2TP / (2TP + FP + FN)`. Pixel precision uses `TP / (TP + FP)` and pixel recall uses `TP / (TP + FN)`.

The object tables use connected components from the final masks on each axial slice. Enclosed islands count with their outer component. A component on either side qualifies as a hit if it shares at least one pixel with the other mask. Object precision divides predicted hits by all predicted objects. Object recall divides reference hits by all reference objects. A prediction can hit more than one reference object, so the two hit counts have separate denominators.

## Saved MRI-only model

[Figure 7 CNN](../../figure7_cnn.py) · [Mask replay](../../replay.py)

### Pooled pixel confusion matrix

| Reference | Predicted tumor | Predicted background |
| --- | ---: | ---: |
| Tumor | 25,902,065 | 2,639,245 |
| Background | 2,494,797 | 2,513,443,893 |

### Pixel counts by test fold

| Fold | True positive | False negative | False positive | True negative |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 5,836,081 | 630,116 | 468,402 | 501,961,401 |
| Fold 2 | 4,703,328 | 455,436 | 584,137 | 503,153,099 |
| Fold 3 | 5,485,708 | 548,799 | 549,172 | 502,312,321 |
| Fold 4 | 5,134,812 | 488,628 | 462,165 | 502,810,395 |
| Fold 5 | 4,742,136 | 516,266 | 430,921 | 503,206,677 |

### Object overlap counts

| Fold | Predicted hits | False-positive predictions | All predictions | Reference hits | Missed reference objects | All reference objects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 4,614 | 474 | 5,088 | 5,776 | 6,075 | 11,851 |
| Fold 2 | 4,014 | 956 | 4,970 | 5,429 | 4,279 | 9,708 |
| Fold 3 | 4,587 | 689 | 5,276 | 5,974 | 5,283 | 11,257 |
| Fold 4 | 3,865 | 260 | 4,125 | 4,978 | 4,472 | 9,450 |
| Fold 5 | 3,947 | 277 | 4,224 | 5,211 | 5,516 | 10,727 |
| Pooled | 21,027 | 2,656 | 23,683 | 27,368 | 25,625 | 52,993 |

## Li

[Improved FCN cascade](../code/li_cascade.py)

### Pooled pixel confusion matrix

| Reference | Predicted tumor | Predicted background |
| --- | ---: | ---: |
| Tumor | 24,763,364 | 3,777,946 |
| Background | 2,377,740 | 2,513,560,950 |

### Pixel counts by test fold

| Fold | True positive | False negative | False positive | True negative |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 5,527,669 | 938,528 | 367,471 | 502,062,332 |
| Fold 2 | 4,578,182 | 580,582 | 539,964 | 503,197,272 |
| Fold 3 | 5,139,923 | 894,584 | 587,155 | 502,274,338 |
| Fold 4 | 5,101,991 | 521,449 | 586,460 | 502,686,100 |
| Fold 5 | 4,415,599 | 842,803 | 296,690 | 503,340,908 |

### Object overlap counts

| Fold | Predicted hits | False-positive predictions | All predictions | Reference hits | Missed reference objects | All reference objects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 4,642 | 718 | 5,360 | 4,931 | 6,920 | 11,851 |
| Fold 2 | 4,092 | 2,334 | 6,426 | 4,808 | 4,900 | 9,708 |
| Fold 3 | 3,762 | 588 | 4,350 | 5,000 | 6,257 | 11,257 |
| Fold 4 | 3,835 | 1,337 | 5,172 | 4,745 | 4,705 | 9,450 |
| Fold 5 | 4,184 | 666 | 4,850 | 4,424 | 6,303 | 10,727 |
| Pooled | 20,515 | 5,643 | 26,158 | 23,908 | 29,085 | 52,993 |

## SegNet

[SegNet and decision tree](../code/segnet.py)

### Pooled pixel confusion matrix

| Reference | Predicted tumor | Predicted background |
| --- | ---: | ---: |
| Tumor | 16,289,680 | 12,251,630 |
| Background | 1,238,118 | 2,514,700,572 |

### Pixel counts by test fold

| Fold | True positive | False negative | False positive | True negative |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 3,711,189 | 2,755,008 | 252,898 | 502,176,905 |
| Fold 2 | 2,790,411 | 2,368,353 | 213,442 | 503,523,794 |
| Fold 3 | 3,523,841 | 2,510,666 | 274,473 | 502,587,020 |
| Fold 4 | 3,355,915 | 2,267,525 | 290,989 | 502,981,571 |
| Fold 5 | 2,908,324 | 2,350,078 | 206,316 | 503,431,282 |

### Object overlap counts

| Fold | Predicted hits | False-positive predictions | All predictions | Reference hits | Missed reference objects | All reference objects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 39,032 | 19,984 | 59,016 | 4,364 | 7,487 | 11,851 |
| Fold 2 | 36,336 | 25,022 | 61,358 | 3,755 | 5,953 | 9,708 |
| Fold 3 | 38,403 | 24,483 | 62,886 | 4,204 | 7,053 | 11,257 |
| Fold 4 | 43,310 | 33,406 | 76,716 | 4,142 | 5,308 | 9,450 |
| Fold 5 | 33,330 | 21,508 | 54,838 | 4,016 | 6,711 | 10,727 |
| Pooled | 190,411 | 124,403 | 314,814 | 20,481 | 32,512 | 52,993 |

## Wang

[WNet, TNet and ENet cascade](../code/wang_cascade.py)

### Pooled pixel confusion matrix

| Reference | Predicted tumor | Predicted background |
| --- | ---: | ---: |
| Tumor | 25,879,436 | 2,661,874 |
| Background | 2,315,210 | 2,513,623,480 |

### Pixel counts by test fold

| Fold | True positive | False negative | False positive | True negative |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 5,722,511 | 743,686 | 346,729 | 502,083,074 |
| Fold 2 | 4,677,155 | 481,609 | 363,239 | 503,373,997 |
| Fold 3 | 5,463,927 | 570,580 | 449,174 | 502,412,319 |
| Fold 4 | 5,196,585 | 426,855 | 520,113 | 502,752,447 |
| Fold 5 | 4,819,258 | 439,144 | 635,955 | 503,001,643 |

### Object overlap counts

| Fold | Predicted hits | False-positive predictions | All predictions | Reference hits | Missed reference objects | All reference objects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 5,741 | 1,323 | 7,064 | 5,993 | 5,858 | 11,851 |
| Fold 2 | 4,470 | 966 | 5,436 | 4,928 | 4,780 | 9,708 |
| Fold 3 | 4,911 | 903 | 5,814 | 5,762 | 5,495 | 11,257 |
| Fold 4 | 4,628 | 1,442 | 6,070 | 5,420 | 4,030 | 9,450 |
| Fold 5 | 4,762 | 2,082 | 6,844 | 5,832 | 4,895 | 10,727 |
| Pooled | 24,512 | 6,716 | 31,228 | 27,935 | 25,058 | 52,993 |

## Hu

[FLAIR mask stage](../code/hu_segmentation.py)

### Pooled pixel confusion matrix

| Reference | Predicted tumor | Predicted background |
| --- | ---: | ---: |
| Tumor | 24,939,531 | 3,601,779 |
| Background | 143,043,708 | 2,372,894,982 |

### Pixel counts by test fold

| Fold | True positive | False negative | False positive | True negative |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 5,755,674 | 710,523 | 25,656,006 | 476,773,797 |
| Fold 2 | 4,503,726 | 655,038 | 29,898,255 | 473,838,981 |
| Fold 3 | 5,260,952 | 773,555 | 30,308,378 | 472,553,115 |
| Fold 4 | 4,898,865 | 724,575 | 27,592,862 | 475,679,698 |
| Fold 5 | 4,520,314 | 738,088 | 29,588,207 | 474,049,391 |

### Object overlap counts

| Fold | Predicted hits | False-positive predictions | All predictions | Reference hits | Missed reference objects | All reference objects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 4,900 | 15,556 | 20,456 | 9,068 | 2,783 | 11,851 |
| Fold 2 | 4,319 | 15,646 | 19,965 | 7,251 | 2,457 | 9,708 |
| Fold 3 | 4,529 | 15,878 | 20,407 | 8,580 | 2,677 | 11,257 |
| Fold 4 | 4,346 | 16,787 | 21,133 | 7,063 | 2,387 | 9,450 |
| Fold 5 | 4,475 | 16,267 | 20,742 | 7,920 | 2,807 | 10,727 |
| Pooled | 22,569 | 80,134 | 102,703 | 39,882 | 13,111 | 52,993 |
