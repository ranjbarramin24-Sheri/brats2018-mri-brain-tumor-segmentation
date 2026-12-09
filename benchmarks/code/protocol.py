"""Save test predictions before opening references and score them with the archived evaluator."""

from __future__ import annotations

import csv
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import nibabel as nib
import numpy as np
import torch

from cohort import NATIVE, PROJECT, SPLIT, load, reference, replace_file, sha, window, write


sys.path.insert(0, str(PROJECT))
import evaluate as archived


def freeze(path, value):
    if path.is_file():
        if load(path) != value:
            raise ValueError(f'The frozen protocol changed at {path}. Choose a new run directory.')
    else:
        write(path, value)


def device():
    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires the local CUDA GPU.')
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    return torch.device('cuda:0')


def plan(target, family, source, settings, folds):
    value = {'method': family, 'source': source, 'settings': settings, 'cohort_sha256': sha(SPLIT),
             'folds': folds, 'patients': 285, 'native_slices': 44175,
             'evaluation': 'Original 2D axial planes. Whole tumor = BraTS labels 1, 2, 4. '
                           'Same nested 8-connected grouping and separate one-pixel hit counts as saved model.'}
    freeze(target / 'plan.json', value)
    return sha(target / 'plan.json')


def atomic_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix('.tmp')
    torch.save(payload, staged)
    replace_file(staged, path)


def keep_checkpoint(path, model, proof):
    atomic_checkpoint(path, {'model': model.state_dict(), 'proof': proof})


def save_progress(path, model, optimizer, signature, progress):
    atomic_checkpoint(path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                             'plan_sha256': signature, 'progress': progress,
                             'cpu_rng': torch.random.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()})


def resume_progress(path, model, optimizer, signature):
    if not path.is_file():
        return None
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['plan_sha256'] != signature:
        raise ValueError(f'The partial checkpoint belongs to a different training plan: {path}.')
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    torch.random.set_rng_state(checkpoint['cpu_rng'])
    torch.cuda.set_rng_state(checkpoint['cuda_rng'])
    return checkpoint['progress']


def load_checkpoint(path, model, plan_sha, expected_train):
    record = torch.load(path, map_location='cpu', weights_only=True)
    proof = record['proof']
    if proof['plan_sha256'] != plan_sha or proof['training_patients'] != expected_train or proof['device'] != 'cuda':
        raise ValueError(f'Checkpoint protocol or patient assignment mismatch at {path}.')
    model.load_state_dict(record['model'])
    return proof


def forbid_reference_access(test_patients):
    paths = {str(patient.reference.resolve()).lower() for patient in test_patients}

    def deny(event, args):
        if event != 'open' or not isinstance(args[0], (bytes, str, os.PathLike)):
            return
        name = os.fsdecode(args[0])
        if name.lower().endswith(('_seg.nii', '_seg.nii.gz')) and str(Path(name).resolve()).lower() in paths:
            raise PermissionError(f'Test segmentation cannot be opened before predictions are sealed: {Path(name).name}')

    sys.addaudithook(deny)


def save_mask(fold_path, case_id, cropped, meta):
    prediction = np.zeros(NATIVE, dtype=np.uint8)
    prediction[window(meta['extent'])] = np.moveaxis(cropped != 0, 0, -1)
    path = fold_path / 'masks' / f'{case_id}_whole_tumor.nii.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name.removesuffix('.nii.gz') + '.writing.nii.gz')
    affine = np.asarray(meta['affine'])
    nib.save(nib.Nifti1Image(prediction, affine), temp)
    reread = nib.load(temp)
    if not np.allclose(affine, reread.affine, rtol=0, atol=1e-5) or not np.array_equal(prediction, np.asarray(reread.dataobj)):
        raise ValueError(f'Native mask did not survive NIfTI round trip for {case_id}.')
    replace_file(temp, path)
    return {'case': case_id, 'mask': str(path.relative_to(fold_path)), 'sha256': sha(path)}


def write_prediction_seal(fold_path, spec, plan_sha, models, predictions):
    if [row['case'] for row in predictions] != spec['assessment']:
        raise ValueError('The test seal requires every one of the held-out patients exactly once.')
    freeze(fold_path / 'predictions.json', {'fold': spec['fold'], 'plan_sha256': plan_sha,
                                           'pretest': True, 'test_labels_opened': False,
                                           'model_hashes': models, 'predictions': predictions})


def load_prediction_progress(fold_path, spec, plan_sha, models):
    marker = fold_path / 'prediction-progress.json'
    if not marker.is_file():
        return []
    snapshot = load(marker)
    predictions = snapshot['predictions']
    if (snapshot['plan_sha256'] != plan_sha or snapshot['model_hashes'] != models
            or [item['case'] for item in predictions] != spec['assessment'][:len(predictions)]):
        raise ValueError(f'The partial predictions do not match the current fold at {marker}.')
    for row in predictions:
        if sha(fold_path / row['mask']) != row['sha256']:
            raise ValueError(f'Partial prediction changed for {row["case"]}.')
    return predictions


def save_prediction_progress(fold_path, plan_sha, models, predictions):
    write(fold_path / 'prediction-progress.json', {'plan_sha256': plan_sha, 'model_hashes': models,
                                                   'predictions': predictions})


def verify_seal(fold_path, spec, plan_sha):
    receipt = load(fold_path / 'predictions.json')
    if not (receipt['fold'] == spec['fold'] and receipt['plan_sha256'] == plan_sha and receipt['pretest']
            and not receipt['test_labels_opened'] and [p['case'] for p in receipt['predictions']] == spec['assessment']):
        raise ValueError('The predictions must be registered before reading test labels.')
    for row in receipt['predictions']:
        if sha(fold_path / row['mask']) != row['sha256']:
            raise ValueError(f'Prediction changed for {row["case"]}.')
    return receipt


def assess_run(root, folds, cases, assess_folds=None):
    plan_sha = sha(root / 'plan.json')
    assess_folds = set(range(1, 6)) if assess_folds is None else set(assess_folds)
    for spec in (f for f in folds if f['fold'] in assess_folds):
        fold = spec['fold']
        path = root / f'fold-{fold}'
        seal = verify_seal(path, spec, plan_sha)

        def score(item):
            case = item['case']
            image = nib.load(path / item['mask'])
            predicted = np.asarray(image.dataobj)
            truth, affine = reference(cases[case])
            if (predicted.shape != NATIVE or not np.isin(predicted, (0, 1)).all()
                    or not np.allclose(image.affine, affine, atol=1e-4)):
                raise ValueError(f'The prediction is not a native whole-tumor mask for {case}.')
            return case, archived.confusion(truth > 0, predicted > 0)

        with ThreadPoolExecutor(max_workers=4) as executor:
            scored = list(executor.map(score, seal['predictions']))
        patients = []
        for case, values in scored:
            counts = dict(zip(archived.COUNTS, map(int, values), strict=True))
            patients.append(dict(case=case, fold=fold, **counts, **archived.rates(values)))
        archived.write_csv(path / 'per-patient.csv', patients)
        total = np.sum([values for _, values in scored], axis=0)
        counts = dict(zip(archived.COUNTS, map(int, total), strict=True))
        if sum(total[:4]) != 57 * np.prod(NATIVE):
            raise ValueError('Evaluation must cover all 155 native slices per patient.')
        write(path / 'metrics.json', dict(fold=fold, patients=57, native_slices=8835, **counts,
                                          **archived.rates(total), prediction_seal_sha256=sha(path / 'predictions.json')))
        print(f'{root.name}, fold {fold}: 57 scored test volumes, Dice {archived.rates(total)["dice"]:.4%}', flush=True)
    rows = [load(p) for fold in range(1, 6) if (p := root / f'fold-{fold}' / 'metrics.json').is_file()]
    if rows:
        archived.write_csv(root / 'fold-metrics.csv', rows)
    if len(rows) == 5:
        summary = {k: 100 * mean(r[k] for r in rows) for k in archived.METRICS}
        write(root / 'mean-percent.json', {'patients': 285, 'folds': 5, 'mean': summary, 'plan_sha256': plan_sha})
    return rows


def fit_summary(root):
    rows = []
    for path in sorted(root.glob('fold-*/training-*.json')):
        receipt = load(path)
        rows.append({'fold': path.parent.name, 'model': path.stem, 'updates': receipt['updates'],
                     'seconds': receipt['wall_seconds'], 'cases': len(receipt['training_patients'])})
    return rows
