"""Render the verified fold counts as reviewer-facing Markdown and CSV."""

from collections import defaultdict
from csv import DictReader, DictWriter
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / 'results'
METHODS = {
    'saved': ('Saved MRI-only model', '[Figure 7 CNN](../../figure7_cnn.py) · [Mask replay](../../replay.py)'),
    'li': ('Li', '[Improved FCN cascade](../code/li_cascade.py)'),
    'segnet': ('SegNet', '[SegNet and decision tree](../code/segnet.py)'),
    'wang': ('Wang', '[WNet, TNet and ENet cascade](../code/wang_cascade.py)'),
    'hu': ('Hu', '[FLAIR mask stage](../code/hu_segmentation.py)'),
}
PIXELS = ('pixel_tp', 'pixel_fn', 'pixel_fp', 'pixel_tn')
OBJECTS = ('prediction_hits', 'prediction_objects', 'reference_hits', 'reference_objects')
COUNTS = ('patients', 'native_slices', *PIXELS, *OBJECTS)


def load_folds():
    folds = defaultdict(dict)
    with (RESULTS / 'per-fold.csv').open(encoding='utf-8', newline='') as stream:
        for row in DictReader(stream):
            method, fold = row['method'], int(row['fold'])
            values = {key: int(row[key]) for key in COUNTS}
            if (method not in METHODS or fold in folds[method] or
                    (values['patients'], values['native_slices']) != (57, 57 * 155) or
                    sum(values[key] for key in PIXELS) != 240 * 240 * values['native_slices'] or
                    min(values.values()) < 0 or values['prediction_hits'] > values['prediction_objects'] or
                    values['reference_hits'] > values['reference_objects']):
                raise ValueError(f'Invalid confusion counts for {method}, fold {fold}.')
            folds[method][fold] = values
    if any(set(folds[method]) != set(range(1, 6)) for method in METHODS):
        raise ValueError('Each method requires five distinct held-out test folds.')
    return folds


def object_cells(row):
    ph, pn, rh, rn = (row[key] for key in OBJECTS)
    return ph, pn - ph, pn, rh, rn - rh, rn


def table(head, rows):
    def line(cells):
        return '| ' + ' | '.join(f'{cell:,}' if isinstance(cell, int) else cell for cell in cells) + ' |'

    return '\n'.join([line(head), line(['---'] + ['---:'] * (len(head) - 1)), *(line(row) for row in rows)])


def export():
    folds = load_folds()
    sections = ['''# Confusion matrices and object counts

The five test folds contain 57 patients each. Every case is scored on its 155 native axial slices against the binary union of BraTS labels 1, 2 and 4. The pooled matrices sum the five folds. The comparison table gives each fold equal weight when it averages the metrics.

- [Common scoring implementation](../../evaluate.py)
- [Download confusion counts for each fold and the pooled cohort](confusion-counts.csv)
- [Original fold scores and timings](per-fold.csv)

In each pixel matrix, rows are the reference and columns are the final prediction. Pixel Dice uses `2TP / (2TP + FP + FN)`. Pixel precision uses `TP / (TP + FP)` and pixel recall uses `TP / (TP + FN)`.

The object tables use connected components from the final masks on each axial slice. Enclosed islands count with their outer component. A component on either side qualifies as a hit if it shares at least one pixel with the other mask. Object precision divides predicted hits by all predicted objects. Object recall divides reference hits by all reference objects. A prediction can hit more than one reference object, so the two hit counts have separate denominators.''']
    output = []
    for method, (title, source) in METHODS.items():
        entries = [(f'Fold {fold}', row) for fold, row in sorted(folds[method].items())]
        pooled = {key: sum(row[key] for _, row in entries) for key in COUNTS}
        tp, fn, fp, tn = (pooled[key] for key in PIXELS)
        sections.extend([
            f'## {title}', source, '### Pooled pixel confusion matrix',
            table(('Reference', 'Predicted tumor', 'Predicted background'),
                  [('Tumor', tp, fn), ('Background', fp, tn)]),
            '### Pixel counts by test fold',
            table(('Fold', 'True positive', 'False negative', 'False positive', 'True negative'),
                  [(label, *(row[key] for key in PIXELS)) for label, row in entries]),
            '### Object overlap counts',
            table(('Fold', 'Predicted hits', 'False-positive predictions', 'All predictions',
                   'Reference hits', 'Missed reference objects', 'All reference objects'),
                  [(label, *object_cells(row)) for label, row in [*entries, ('Pooled', pooled)]]),
        ])
        for label, row in [*entries, ('Pooled', pooled)]:
            ph, fp, pn, rh, fn, rn = object_cells(row)
            output.append(dict(method=method, fold=label.removeprefix('Fold '), patients=row['patients'],
                               native_slices=row['native_slices'], **{key: row[key] for key in PIXELS},
                               prediction_hits=ph, prediction_false_positives=fp, prediction_objects=pn,
                               reference_hits=rh, reference_false_negatives=fn, reference_objects=rn))

    (RESULTS / 'confusion-matrices.md').write_text('\n\n'.join(sections) + '\n', encoding='utf-8', newline='\n')
    with (RESULTS / 'confusion-counts.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = DictWriter(stream, fieldnames=list(output[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)


if __name__ == '__main__':
    export()
