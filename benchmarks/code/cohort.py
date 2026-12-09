"""Frozen BraTS 2018 cohort and reusable image caches for Table 5 reproductions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep

import nibabel as nib
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('BRATS2018_DATA', PROJECT / 'data' / 'brats2018'))
SPLIT = Path(os.environ.get('BRATS2018_SPLIT', PROJECT / 'benchmarks' / 'folds' / 'assignments.json'))
RUNTIME = PROJECT / 'benchmark-runtime'
NATIVE = (240, 240, 155)
MODALITIES = ('flair', 't1', 't1ce', 't2')
LABELS = (0, 1, 2, 4)
CACHE_VERSION = 1
SEGNET_WINDOW = ((24, 216), (24, 216), (0, 155))


@dataclass(frozen=True)
class Patient:
    id: str
    images: tuple[Path, ...]
    reference: Path


def load(path):
    return json.loads(Path(path).read_bytes())


def replace_file(staged, destination):
    deadline = monotonic() + 5.0
    while True:
        try:
            staged.replace(destination)
            return
        except OSError as error:
            # Windows readers can briefly hold the target without sharing delete access.
            if getattr(error, 'winerror', None) not in (5, 32, 33) or monotonic() >= deadline:
                raise
            sleep(0.1)


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    replace_file(temporary, path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else file_hash(stream)


def file_hash(stream):
    digest = hashlib.sha256()
    for data in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(data)
    return digest.hexdigest()


def cohort(split=SPLIT, data=DATA):
    folds = load(split)['folds']
    if [f['fold'] for f in folds] != list(range(1, 6)):
        raise ValueError('The selected model defines five numbered folds.')
    assessed = Counter(patient for f in folds for patient in f['assessment'])
    cases = {}
    for folder in sorted(data.glob('*/*')):
        if not folder.is_dir() or not folder.name.startswith('Brats18_'):
            continue
        def image(name):
            base = folder / f'{folder.name}_{name}.nii'
            return base if base.is_file() else Path(str(base) + '.gz')
        case = Patient(folder.name, tuple(image(modality) for modality in MODALITIES), image('seg'))
        if case.id in cases or not all(p.is_file() for p in (*case.images, case.reference)):
            raise ValueError(f'Invalid BraTS 2018 case {case.id}.')
        cases[case.id] = case
    if len(cases) != 285 or set(cases) != set(assessed) or max(assessed.values()) != 1:
        raise ValueError('The archived assessment folds must cover all 285 unique BraTS patients.')
    for spec in folds:
        parts = [set(spec[k]) for k in ('training', 'validation', 'assessment')]
        if [len(p) for p in parts] != [200, 28, 57] or set.union(*parts) != set(cases):
            raise ValueError(f'Fold {spec["fold"]} is not patient-disjoint or has a changed size.')
    return folds, cases


def image_data(path):
    volume = nib.load(path)
    if volume.shape != NATIVE:
        raise ValueError(f'Invalid NIfTI grid for {path.name}.')
    return volume.get_fdata(dtype=np.float32), volume.affine


def normalize_volume(image):
    mask = image != 0
    values = image[mask]
    if not values.size:
        raise ValueError('A BraTS channel contains no observed MRI intensities.')
    return np.where(mask, (image - values.mean()) / max(float(values.std()), 1e-6), 0)


def normalize_slices(image, mask):
    result = np.zeros_like(image)
    for z in range(image.shape[-1]):
        observed = mask[..., z]
        intensities = image[..., z][observed]
        if intensities.size < 2:
            continue
        low, high = np.percentile(intensities, (1, 99))
        clipped = np.clip(intensities, low, high)
        result[..., z][observed] = (clipped - clipped.mean()) / max(float(clipped.std()), 1e-6)
    return result


def bias_correct(image, dependencies, affine):
    sys.path.insert(0, str(dependencies)) if str(dependencies) not in sys.path else None
    import SimpleITK as sitk

    raw = sitk.GetImageFromArray(image.transpose(2, 1, 0).copy())
    raw.SetSpacing(tuple(float(x) for x in np.linalg.norm(affine[:3, :3], axis=0)))
    mask = sitk.Cast(raw > 0, sitk.sitkUInt8)
    shrink = [4, 4, 4]
    solver = sitk.N4BiasFieldCorrectionImageFilter()
    solver.SetNumberOfThreads(1)
    solver.SetNumberOfWorkUnits(1)
    solver.SetMaximumNumberOfIterations([50, 50, 30, 20])
    solver.Execute(sitk.Shrink(raw, shrink), sitk.Shrink(mask, shrink))
    corrected = raw / sitk.Exp(solver.GetLogBiasFieldAsImage(raw))
    return sitk.GetArrayFromImage(corrected).transpose(2, 1, 0)


def bounds(mask, margin):
    edges = [np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis))) for axis in range(3)]
    if not all(len(positions) for positions in edges):
        return tuple((0, value) for value in mask.shape)
    return tuple((max(0, int(p[0]) - margin), min(size, int(p[-1]) + margin + 1))
                 for p, size in zip(edges, mask.shape, strict=True))


def window(extents):
    return tuple(slice(begin, end) for begin, end in extents)


def save_array(path, data):
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.save(stream, data, allow_pickle=False)
    replace_file(temp, path)


def load_modalities(patient):
    volumes = []
    affine = None
    for path in patient.images:
        volume, actual = image_data(path)
        if affine is None:
            affine = actual
        elif not np.allclose(affine, actual, atol=1e-4):
            raise ValueError(f'Differing modality grids for {patient.id}.')
        volumes.append(volume)
    return volumes, affine


def preprocess_modalities(volumes, affine, method, dependencies):
    extent = SEGNET_WINDOW if method == 'segnet' else bounds(np.any(volumes, axis=0), 5)
    roi = window(extent)
    prepared = []
    for volume in volumes:
        if method == 'segnet':
            normalized = normalize_slices(bias_correct(volume, dependencies, affine)[roi], volume[roi] != 0)
        else:
            normalized = normalize_volume(volume[roi])
        prepared.append(np.moveaxis(normalized.astype(np.float16), -1, 0))
    return np.stack(prepared), extent


def prepare_images(patient, method, root):
    folder = root / 'images' / method / patient.id
    marker = folder / 'image.json'
    if marker.is_file():
        doc = load(marker)
        if doc['version'] != CACHE_VERSION or not (folder / 'volumes.npy').is_file():
            raise ValueError(f'Wrong image cache version for {patient.id}.')
        return patient.id
    folder.mkdir(parents=True, exist_ok=True)
    volumes, affine = load_modalities(patient)
    prepared, extent = preprocess_modalities(volumes, affine, method, root / 'deps')
    save_array(folder / 'volumes.npy', prepared)
    write(marker, {'id': patient.id, 'version': CACHE_VERSION, 'extent': extent,
                   'affine': affine.tolist(), 'preprocessing': method, 'reference_opened': False})
    return patient.id


def load_images(root, method, patient):
    folder = root / 'images' / method / patient
    meta = load(folder / 'image.json')
    if meta['id'] != patient or meta['reference_opened'] or meta['version'] != CACHE_VERSION:
        raise ValueError(f'Unverified NIfTI image preparation for {patient}.')
    return np.load(folder / 'volumes.npy', mmap_mode='r'), meta


def reference(patient, meta=None):
    volume = nib.load(patient.reference)
    array = np.asarray(volume.dataobj)
    if volume.shape != NATIVE or not np.isin(array, LABELS).all():
        raise ValueError(f'Invalid reference segmentation for {patient.id}.')
    if meta is not None:
        if not np.allclose(meta['affine'], volume.affine, atol=1e-4):
            raise ValueError(f'Misaligned label for {patient.id}.')
        return np.ascontiguousarray(np.moveaxis(array[window(meta['extent'])], -1, 0), dtype=np.uint8)
    return array, volume.affine


def example_set(stage, case_ids, cases):
    if stage not in ('training', 'validation'):
        raise ValueError('Reference labels may only be loaded by fit and validation here.')
    return [cases[patient] for patient in case_ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('segnet', 'wang'))
    parser.add_argument('--root', type=Path, default=RUNTIME)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    _, cases = cohort()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        work = [executor.submit(prepare_images, patient, args.method, args.root) for patient in cases.values()]
        for i, job in enumerate(as_completed(work), 1):
            job.result()
            if i % 20 == 0 or i == len(work):
                print(f'{args.method}: MRI-only image preparation {i}/{len(work)}', flush=True)


if __name__ == '__main__':
    main()
