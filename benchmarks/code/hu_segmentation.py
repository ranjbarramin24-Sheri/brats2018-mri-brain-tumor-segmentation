"""Reconstruct the binary segmentation stage in Hu and Razmjooy, Section 2."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi

from cohort import MODALITIES, RUNTIME, cohort, image_data, sha, write
from protocol import assess_run, forbid_reference_access, plan, save_mask, verify_seal, write_prediction_seal


SOURCE = 'https://doi.org/10.1002/ima.22495'
MODES = ('flair', 't1', 't2')
DECISIONS = 'Median 3×3; 256 linearly spaced levels per plane; brightest entropy class; 3×3 identity footprint'
FOOTPRINT = np.eye(3, dtype=bool)
FOOTPRINTS = {'identity': FOOTPRINT, 'square': np.ones((3, 3), dtype=bool)}
BINS = 256


def kapur_threshold(histogram):
    """Maximize both normalized class entropies over valid two-class splits."""
    probabilities = histogram.astype(np.float64) / histogram.sum()
    nonzero = probabilities > 0
    terms = np.zeros_like(probabilities)
    terms[nonzero] = probabilities[nonzero] * np.log(probabilities[nonzero])
    left = np.cumsum(probabilities)[:-1]
    right = np.cumsum(probabilities[::-1])[::-1][1:]
    ha = np.cumsum(terms)[:-1]
    hb = np.cumsum(terms[::-1])[::-1][1:]
    valid = (left > 0) & (right > 0)
    if not valid.any():
        return None
    values = np.full(left.shape, -np.inf)
    values[valid] = np.log(left[valid]) - ha[valid] / left[valid] + np.log(right[valid]) - hb[valid] / right[valid]
    return int(np.argmax(values))


def segment_plane(image, footprint=FOOTPRINT):
    median = ndi.median_filter(image, size=3, mode='reflect')
    low, high = float(median.min()), float(median.max())
    if high == low:
        return np.zeros_like(image, dtype=bool), None
    levels = np.rint((median - low) * ((BINS - 1) / (high - low))).astype(np.uint8)
    cutoff = kapur_threshold(np.bincount(levels.ravel(), minlength=BINS))
    filled = ndi.binary_fill_holes(levels > cutoff, structure=footprint)
    opened = ndi.binary_opening(filled, structure=footprint)
    return ndi.binary_closing(opened, structure=footprint), cutoff


def predict(fold, cases, destination, modality, signature, workers, footprint):
    folder = destination / f'fold-{fold["fold"]}'
    if (folder / 'predictions.json').is_file():
        verify_seal(folder, fold, signature)
        return
    patients = [cases[case] for case in fold['assessment']]
    forbid_reference_access(patients)
    start = perf_counter()

    def one(person):
        raw, affine = image_data(person.images[MODALITIES.index(modality)])
        frames = np.moveaxis(raw, -1, 0).copy()
        final = np.zeros(frames.shape, dtype=bool)
        thresholds = [None] * len(frames)
        for z in np.flatnonzero(frames.any(axis=(1, 2))):
            final[z], thresholds[z] = segment_plane(frames[z], footprint)
        meta = {'extent': [(0, length) for length in raw.shape], 'affine': affine.tolist()}
        row = save_mask(folder, person.id, final, meta)
        return row, {'case': person.id, 'threshold_by_axial_index': thresholds, 'pixels': int(final.sum())}

    predictions, traces = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, trace in pool.map(one, patients):
            predictions.append(row)
            traces.append(trace)
            if len(predictions) % 10 == 0 or len(predictions) == len(patients):
                print(f'Hu {modality} fold {fold["fold"]}: {len(predictions)}/57 native predictions', flush=True)
    write_prediction_seal(folder, fold, signature, {'segmentation_source': sha(Path(__file__))}, predictions)
    write(folder / 'thresholds.json', {'seconds': perf_counter() - start, 'modality': modality, 'patients': traces})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'assess'))
    parser.add_argument('--modality', choices=MODES, required=True)
    parser.add_argument('--footprint', choices=FOOTPRINTS, default='identity')
    parser.add_argument('--root', type=Path, default=RUNTIME)
    parser.add_argument('--fold', type=int, nargs='+', choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    folds, cases = cohort()
    suffix = '' if args.footprint == 'identity' else f'-{args.footprint}'
    destination = args.root / 'runs' / f'hu-kapur-{args.modality}{suffix}'
    settings = {'modality': args.modality, 'source_sections': '2.1–2.3; Figure 4', 'decision': DECISIONS,
                'source_pdf_sha256': '03c4d530af41cc8214a548dc9de57d8e623670aa7d17d70d17b9f4b9d787f922',
                'full_native_plane_histogram': True, 'fitting': 'None; independent per-slice histogram',
                'output_stage': 'Morphology after Kapur; Figure 4 precedes ISOA feature selection and DBN classification'}
    if suffix:
        settings['decision'] = DECISIONS.replace('identity footprint', 'square footprint')
        settings['purpose'] = 'Sensitivity to the morphology footprint; square interpretation of local 3×3 support.'
    signature = plan(destination, 'Hu and Razmjooy Kapur segmentation', SOURCE, settings, folds)
    if args.stage == 'assess':
        assess_run(destination, folds, cases, args.fold)
    else:
        for index in args.fold:
            predict(folds[index-1], cases, destination, args.modality, signature, args.workers, FOOTPRINTS[args.footprint])


if __name__ == '__main__':
    main()
