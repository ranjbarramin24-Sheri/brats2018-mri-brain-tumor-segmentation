"""Verify or re-score the archived MRI-only whole-tumor model on BraTS 2018."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi


SHAPE = (240, 240, 155)
AXIAL = np.ones((3, 3), dtype=bool)
METRICS = ('dice', 'pixel_precision', 'pixel_recall', 'object_precision', 'object_recall')
COUNTS = ('pixel_tp', 'pixel_fp', 'pixel_fn', 'pixel_tn', 'prediction_hits',
          'prediction_objects', 'reference_hits', 'reference_objects')
ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped(plane):
    """Use axial 8-connectivity and count enclosed foreground with its outer region."""
    labels, count = ndi.label(plane, AXIAL)
    owners = np.arange(count + 1, dtype=np.int32)
    if count < 2:
        return labels, owners, count
    boxes = ndi.find_objects(labels)
    bounds = np.array([[(axis.start, axis.stop) for axis in box] for box in boxes])
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    order = np.argsort(np.prod(bounds[..., 1] - bounds[..., 0], axis=1), kind='stable')
    for owner in order:
        outer_box = bounds[owner]
        possible = np.flatnonzero(((bounds[..., 0] > outer_box[:, 0]) &
                                   (bounds[..., 1] < outer_box[:, 1])).all(axis=1)) + 1
        if not len(possible):
            continue
        tile = labels[boxes[owner]]
        outer = tile == owner + 1
        enclosed = ndi.binary_fill_holes(outer) & ~outer
        covered = np.bincount(tile[enclosed], minlength=count + 1)
        owners[possible[covered[possible] == areas[possible]]] = owner + 1
    while not np.array_equal(owners[owners], owners):
        owners = owners[owners]
    return labels, owners, int(np.unique(owners[1:]).size)


def confusion(truth, predicted):
    overlap = truth & predicted
    tp = np.count_nonzero(overlap)
    fp = np.count_nonzero(predicted) - tp
    fn = np.count_nonzero(truth) - tp
    result = np.array((tp, fp, fn, truth.size - tp - fp - fn, 0, 0, 0, 0), dtype=np.int64)
    for z in np.flatnonzero((truth | predicted).any(axis=(0, 1))):
        ref_labels, ref_owners, n_ref = grouped(truth[..., z])
        pred_labels, pred_owners, n_pred = grouped(predicted[..., z])
        match = overlap[..., z]
        result[4:] += (np.unique(pred_owners[pred_labels[match]]).size, n_pred,
                       np.unique(ref_owners[ref_labels[match]]).size, n_ref)
    return result


def rates(counts):
    tp, fp, fn, _, ph, pn, rh, rn = map(int, counts)
    values = (2 * tp / max(1, 2 * tp + fp + fn), tp / max(1, tp + fp), tp / max(1, tp + fn),
              ph / max(1, pn), rh / max(1, rn))
    return dict(zip(METRICS, values, strict=True))


def verify_registry(manifest):
    rows = manifest['files']
    count = Counter(row['fold'] for row in rows)
    if (count != {i: 57 for i in range(1, 6)} or len({row['case'] for row in rows}) != 285 or
            manifest['native_slices'] != 44175 or not manifest['no_test_labels_opened']):
        raise ValueError('The export must cover all 285 distinct held-out patients and 44,175 axial slices.')
    return sorted(rows, key=lambda row: (row['fold'], row['case']))


def mask_file(root, row):
    path = root / row['filepath']
    if not row['exact_readback'] or sha(path) != row['sha256']:
        raise ValueError(f'Native mask checksum mismatch for {row["case"]}.')
    return path


def score_case(row, masks, data):
    prediction = nib.load(mask_file(masks, row))
    reference = nib.load(data[row['case']])
    if prediction.shape != SHAPE or reference.shape != SHAPE or not np.allclose(prediction.affine, reference.affine, atol=1e-4):
        raise ValueError(f'Mismatched native coordinate systems for {row["case"]}.')
    raw = np.asarray(prediction.dataobj)
    labels = np.asarray(reference.dataobj)
    if not np.isin(raw, (0, 1)).all() or not np.isin(labels, (0, 1, 2, 4)).all():
        raise ValueError(f'Invalid binary prediction or BraTS label for {row["case"]}.')
    truth = labels > 0
    predicted = raw > 0
    signature = hashlib.sha256(np.packbits(predicted.ravel(), bitorder='little')).hexdigest()
    if signature != row['native_binary_sha256']:
        raise ValueError(f'Binary readback mismatch for {row["case"]}.')
    return confusion(truth, predicted)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--masks', required=True, type=Path, help='Directory with native-mask-export.json and five mask folders')
    parser.add_argument('--data', type=Path, help='Extracted BraTS 2018 root. Omit to verify file checksums only.')
    parser.add_argument('--output', type=Path, default=Path('recount'))
    parser.add_argument('--expected', type=Path, default=ROOT / 'results' / 'five-fold.csv')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    rows = verify_registry(load(args.masks / 'native-mask-export.json'))
    if args.data is None:
        for row in rows:
            mask_file(args.masks, row)
        print('SHA-256 verified for all 285 native masks.')
        return
    data = {}
    for path in (*args.data.rglob('*_seg.nii'), *args.data.rglob('*_seg.nii.gz')):
        case = path.name.split('_seg.nii', maxsplit=1)[0]
        if case in data:
            raise ValueError(f'Duplicate reference for {case}.')
        data[case] = path
    missing = {row['case'] for row in rows} - data.keys()
    if missing:
        raise ValueError(f'{len(missing)} held-out cases are missing BraTS labels.')
    args.output.mkdir(parents=True, exist_ok=True)
    folds = []
    patients = []
    expected = {}
    if args.expected.is_file():
        with args.expected.open(encoding='utf-8', newline='') as stream:
            expected = {int(row['fold']): row for row in csv.DictReader(stream)}
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for fold in range(1, 6):
            group = [row for row in rows if row['fold'] == fold]
            values = list(workers.map(lambda row: score_case(row, args.masks, data), group))
            counts = np.sum(values, axis=0)
            if expected and tuple(map(int, counts)) != tuple(int(expected[fold][key]) for key in COUNTS):
                raise ValueError(f'Independent recount differs from the signed result for fold {fold}.')
            report = dict(zip(COUNTS, map(int, counts), strict=True))
            folds.append(dict(fold=fold, patients=57, native_slices=8835, **report, **rates(counts)))
            for row, counts in zip(group, values, strict=True):
                report = dict(zip(COUNTS, map(int, counts), strict=True))
                patients.append(dict(case=row['case'], fold=fold, **report, **rates(counts)))
            print(f'Fold {fold}: exact native confusion totals for all 57 patients', flush=True)
    write_csv(args.output / 'five-fold.csv', folds)
    write_csv(args.output / 'per-patient.csv', patients)
    average = {key: 100 * mean(row[key] for row in folds) for key in METRICS}
    (args.output / 'five-fold-mean-percent.json').write_text(json.dumps(average, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(average), flush=True)


if __name__ == '__main__':
    main()
