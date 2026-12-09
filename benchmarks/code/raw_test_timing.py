"""Measure the frozen Li, SegNet and Wang models from the original BraTS images."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from pathlib import Path
from statistics import mean
from threading import Lock
from time import perf_counter

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import nibabel as nib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import li_cascade
import segnet
import wang_cascade
from cohort import (NATIVE, RUNTIME, SPLIT, cohort, load, load_modalities,
                    preprocess_modalities, sha, window, write)
from protocol import archived, device, freeze, save_mask


METHODS = {'li': 'li-independent-cascade', 'segnet': 'segnet-paper-schedule',
           'wang': 'wang-paper-schedule-cascade'}
PREDICTING = ContextVar('raw MRI prediction in progress', default=False)


def input_audit(event, args):
    if not PREDICTING.get() or event != 'open' or not isinstance(args[0], (bytes, str, os.PathLike)):
        return
    name = Path(os.fsdecode(args[0])).name.casefold()
    if name.endswith(('_seg.nii', '_seg.nii.gz', '.npy', '.npz')):
        raise PermissionError(f'The raw MRI benchmark cannot read labels or prepared arrays: {name}')


@contextmanager
def exclusive_run(path):
    with path.open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


@contextmanager
def keep_awake():
    execution_state = ctypes.windll.kernel32.SetThreadExecutionState if os.name == 'nt' else None
    if execution_state is not None and not execution_state(0x80000001):
        raise OSError('Windows did not grant the temporary system wake request.')
    try:
        yield
    finally:
        if execution_state is not None:
            execution_state(0x80000000)


def load_pipeline(method, spec, source, settings, signature, gpu):
    if method == 'li':
        models, hashes = li_cascade.load_models(spec, source, signature, gpu)

        def predict(prepared, meta, raw, position):
            return li_cascade.native_prediction(models, prepared, meta, gpu) > 0

    elif method == 'segnet':
        models, classifier, hashes = segnet.load_predictor(spec, source, signature, gpu)

        def predict(prepared, meta, raw, position):
            return segnet.native_prediction(models, classifier, prepared, raw, gpu, settings)

    else:
        models, hashes = wang_cascade.load_ensembles(spec, settings['available_stages'], source,
                                                   settings, signature, gpu)

        def predict(prepared, meta, raw, position):
            mask, _ = wang_cascade.native_prediction(models, prepared, gpu, settings, spec['fold'], position)
            return mask

    torch.cuda.synchronize()
    return predict, hashes


def predict_patient(job, method, predict, queue, dependencies, target):
    position, patient = job
    token = PREDICTING.set(True)
    try:
        start = perf_counter()
        volumes, affine = load_modalities(patient)
        loaded = perf_counter()
        prepared, extent = preprocess_modalities(volumes, affine, method, dependencies)
        raw = None
        if method == 'segnet':
            roi = window(extent)
            raw = np.stack([np.moveaxis(volume[roi], -1, 0) for volume in volumes])
        del volumes
        meta = {'extent': extent, 'affine': affine}
        preprocessed = perf_counter()
        with queue:
            inference_start = perf_counter()
            mask = predict(prepared, meta, raw, position)
            torch.cuda.synchronize()
            inference_end = perf_counter()
        row = save_mask(target, patient.id, mask, meta)
        end = perf_counter()
        return {**row, 'position': position, 'mri_read_seconds': loaded - start,
                'preprocessing_seconds': preprocessed - loaded, 'gpu_queue_seconds': inference_start - preprocessed,
                'inference_seconds': inference_end - inference_start, 'output_seconds': end - inference_end,
                'total_case_seconds': end - start}
    finally:
        PREDICTING.reset(token)


def generate_fold(method, spec, selected, source, target, settings, signature, sealed, gpu,
                  workers, dependencies, device_seconds):
    (target / 'masks').mkdir(parents=True, exist_ok=True)
    timings = []
    start = perf_counter()
    predict, hashes = load_pipeline(method, spec, source, settings, signature, gpu)
    if hashes != sealed['model_hashes']:
        raise ValueError(f'{method} fold {spec["fold"]} checkpoint hashes differ from the original predictions.')
    setup_seconds = perf_counter() - start
    queue = Lock()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(predict_patient, job, method, predict, queue, dependencies, target)
                for job in enumerate(selected, 1)]
        for i, done in enumerate(as_completed(jobs), 1):
            timings.append(done.result())
            if i == 1 or i % 10 == 0 or i == len(selected):
                print(f'{method} fold {spec["fold"]}: {i}/{len(selected)} masks, {perf_counter() - start:.2f} s',
                      flush=True)
    wall = perf_counter() - start
    timings.sort(key=lambda row: row['position'])
    receipt = {'method': method, 'fold': spec['fold'], 'patients': len(selected),
               'model_hashes': hashes, 'setup_seconds': setup_seconds, 'device_startup_seconds': device_seconds,
               'raw_to_mask_seconds': device_seconds + wall, 'patient_timings': timings}
    write(target / 'timings.json', receipt)
    return receipt


def verify_masks(target, source, new, previous):
    results = []
    for row, original in zip(new, previous, strict=True):
        regenerated = target / row['mask']
        if row['case'] != original['case'] or row['sha256'] != sha(regenerated):
            raise ValueError(f'Raw prediction was assigned or stored incorrectly at {regenerated}.')
        differences = 0
        if row['sha256'] != original['sha256']:
            old_path = source / original['mask']
            if sha(old_path) != original['sha256']:
                raise ValueError(f'The reference run no longer matches its saved mask hashes at {old_path}.')
            old, fresh = nib.load(old_path), nib.load(regenerated)
            if old.shape != fresh.shape or not np.allclose(old.affine, fresh.affine, atol=1e-5, rtol=0):
                raise ValueError(f'The native mask grids do not match at {regenerated}.')
            differences = int(np.count_nonzero(np.asarray(old.dataobj) != np.asarray(fresh.dataobj)))
        results.append({'case': row['case'], 'different_pixels': differences})
    return results


def score_mask(path, patient):
    prediction = nib.load(path)
    reference = nib.load(patient.reference)
    if (prediction.shape != NATIVE or reference.shape != NATIVE
            or not np.allclose(prediction.affine, reference.affine, atol=1e-4, rtol=0)):
        raise ValueError(f'The mask does not match the native grid at {path}.')
    predicted, truth = np.asarray(prediction.dataobj), np.asarray(reference.dataobj)
    if not np.all((predicted == 0) | (predicted == 1)):
        raise ValueError(f'The mask is not binary at {path}.')
    return archived.confusion(truth > 0, predicted > 0)


def check_fold(target, source, cases, receipt, previous, workers):
    new = receipt['patient_timings']
    results = verify_masks(target, source, new, previous)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = list(pool.map(score_mask, (target / row['mask'] for row in new),
                               (cases[row['case']] for row in new)))
    elapsed = perf_counter() - start
    totals = np.sum(scores, axis=0)
    if sum(totals[:4]) != len(new) * np.prod(NATIVE):
        raise ValueError('Scoring must cover all 155 native slices per patient.')
    counts = dict(zip(archived.COUNTS, map(int, totals), strict=True))
    old_counts = load(source / 'metrics.json')
    same = None if len(new) != 57 else all(counts[key] == old_counts[key] for key in counts)
    result = {'exact_masks': sum(row['different_pixels'] == 0 for row in results),
              'scoring_seconds': elapsed, 'same_counts': same, 'counts': counts,
              'rates': archived.rates(totals), 'mask_comparison': results}
    write(target / 'verification.json', result)
    return result


def record_summary(output, results, hardware, workers):
    methods = {}
    for method, folds in results.items():
        count = sum(row['patients'] for row in folds)
        methods[method] = {
            'patients': count, 'native_axial_slices': count * NATIVE[-1],
            'exact_masks': sum(row['exact_masks'] for row in folds),
            'raw_to_mask_seconds': sum(row['raw_to_mask_seconds'] for row in folds),
            'scoring_seconds': sum(row['scoring_seconds'] for row in folds),
            'verified_complete': count == 285 and all(row['same_counts'] for row in folds),
            'mean_of_test_folds': {metric: mean(row['rates'][metric] for row in folds) for metric in archived.METRICS},
            'folds': folds,
        }
    write(output / 'comparison-verified.json', {'device': hardware, 'patient_workers': workers,
                                               'concurrent_gpu_inferences': 1, 'methods': methods})


def run(output, runtime, methods, fold_numbers, workers, limit):
    folds, cases = cohort()
    dependencies = runtime / 'deps'
    signature = sha(SPLIT)
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / 'run-plan.json', {'cohort_sha256': signature, 'methods': methods, 'folds': fold_numbers,
                                     'patients_per_fold': limit, 'workers': workers, 'runtime': str(runtime.resolve())})
    sys.addaudithook(input_audit)
    results = {}
    for method in methods:
        original = runtime / 'runs' / METHODS[method]
        plan = load(original / 'plan.json')
        if plan['cohort_sha256'] != signature or plan['folds'] != folds:
            raise ValueError(f'{method} was trained on different folds.')
        plan_sha = sha(original / 'plan.json')
        start = perf_counter()
        gpu = device()
        if method == 'segnet':
            sys.path.insert(0, str(dependencies))
            import_module('SimpleITK')
        torch.cuda.synchronize()
        setup = perf_counter() - start
        hardware = torch.cuda.get_device_name(gpu)
        results[method] = []
        for fold in fold_numbers:
            spec = folds[fold - 1]
            selected = [cases[case] for case in spec['assessment'][:limit]]
            source = original / f'fold-{fold}'
            target = output / method / f'fold-{fold}'
            sealed = load(source / 'predictions.json')
            if (not sealed['pretest'] or sealed['test_labels_opened'] or sealed['fold'] != fold
                    or sealed['plan_sha256'] != plan_sha
                    or [r['case'] for r in sealed['predictions']] != spec['assessment']):
                raise ValueError(f'{method} fold {fold} predictions differ from the frozen cohort.')
            timing_file = target / 'timings.json'
            if timing_file.is_file():
                receipt = load(timing_file)
                if receipt['model_hashes'] != sealed['model_hashes']:
                    raise ValueError(f'{method} fold {fold} checkpoint hashes changed between runs.')
            else:
                receipt = generate_fold(method, spec, selected, source, target, plan['settings'], plan_sha,
                                        sealed, gpu, workers, dependencies, setup if fold == fold_numbers[0] else 0.0)
            verification = check_fold(target, source, cases, receipt, sealed['predictions'][:limit], workers)
            summary = {k: v for k, v in receipt.items() if k != 'patient_timings'}
            summary.update({k: v for k, v in verification.items() if k != 'mask_comparison'})
            results[method].append(summary)
            record_summary(output, results, hardware, workers)
            print(f'{method} fold {fold} verified: {summary["exact_masks"]}/{limit} exact, '
                  f'{summary["raw_to_mask_seconds"]:.2f} s raw to mask, {summary["scoring_seconds"]:.2f} s scoring',
                  flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, default=RUNTIME)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--folds', type=int, nargs='+', choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument('--limit', type=int, default=57, help='Patients per requested fold')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.limit <= 57 or args.workers < 1:
        parser.error('Choose 1 to 57 patients per fold and at least one patient worker.')
    if len(set(args.folds)) != len(args.folds) or len(set(args.methods)) != len(args.methods):
        parser.error('Use unique folds and methods.')
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_run(args.output / 'worker.lock'), keep_awake(), threadpool_limits(limits=1):
        run(args.output, args.runtime, args.methods, args.folds, args.workers, args.limit)
