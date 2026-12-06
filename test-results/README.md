# Held-out test images

Each JPEG shows four MRI modalities, the binary whole-tumor reference and the final prediction on the same axial slice.

[20 higher-Dice examples](high-dice.md) · [20 lower-Dice examples](low-dice.md)

[![Higher-Dice example](images/case-01.jpg)](high-dice.md)

[![Lower-Dice example](images/case-05.jpg)](low-dice.md)

Each fold contributes four cases to each gallery. The test metrics use all 285 patients and all 155 axial slices per patient. [Fold metrics](five-fold.csv) · [Per-patient metrics](per-patient.csv) · [Pixel counts](pixel-confusion.csv) · [Object counts](object-confusion.csv) · [Model details](../MODEL.md)

[BraTS 2018 dataset](https://www.med.upenn.edu/cbica/brats2018/data.html)
