"""Independent 2-D implementation of the published Li, Li, and Wang cascade description."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cohort import NATIVE, RUNTIME, cohort, example_set, load_images, reference, sha, write
from protocol import (assess_run, device, forbid_reference_access, keep_checkpoint, load_checkpoint,
                      load_prediction_progress, plan, resume_progress, save_mask, save_prediction_progress,
                      save_progress, verify_seal, write_prediction_seal)


SOURCE = 'https://doi.org/10.1016/j.compbiomed.2019.03.014'
DESCRIPTION = 'https://doi.org/10.3389/fncom.2019.00044'
STROKE_REVIEW = 'https://doi.org/10.3390/s21248507'
STAGES = {'whole': (1, 2, 4), 'core': (1, 4), 'enhancing': (4,)}
WIDTHS = (16, 32, 64, 96, 128)
EPOCHS = 20
SLICES_PER_PATIENT = 10
BATCH = 16


def conv(a, b, kernel=1, groups=1):
    return nn.Sequential(nn.Conv2d(a, b, kernel, padding=kernel // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class Inception(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        branch = width // 4
        self.mix = conv(channels, width)
        self.spatial = nn.ModuleList(conv(branch, branch, kernel, groups=branch) for kernel in (3, 5, 7))
        self.merge = conv(width, width)

    def forward(self, image):
        root = self.mix(image)
        levels = root.chunk(4, dim=1)
        branches = [levels[0], *(layer(level) for layer, level in zip(self.spatial, levels[1:], strict=True))]
        return root + self.merge(torch.cat(branches, dim=1))


def upsample(features, reference_map):
    return F.interpolate(features, size=reference_map.shape[-2:], mode='bilinear', align_corners=False)


class ImprovedFCN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.ModuleList(Inception(source, dest) for source, dest in zip((channels, *WIDTHS[:-1]), WIDTHS))
        next_widths = tuple(reversed(WIDTHS[1:]))
        decoded_widths = tuple(reversed(WIDTHS[:-1]))
        self.up_paths = nn.ModuleList(conv(deep, current) for deep, current in zip(next_widths, decoded_widths))
        self.decoder = nn.ModuleList(Inception(deep + 2 * current, current) for deep, current in zip(next_widths, decoded_widths))
        self.mask = nn.Conv2d(WIDTHS[0], 1, 1)

    def forward(self, image):
        encoded = [self.encoder[0](image)]
        for layer in self.encoder[1:]:
            encoded.append(layer(F.max_pool2d(encoded[-1], 2)))
        decoded = encoded[-1]
        for index, (up, decode) in enumerate(zip(self.up_paths, self.decoder, strict=True), 2):
            lateral = encoded[-index]
            lifted = upsample(up(encoded[-index + 1]), lateral)
            decoded = decode(torch.cat((upsample(decoded, lateral), lateral, lifted), dim=1))
        return self.mask(decoded)[:, 0]


def samples(root, train_cases, stage):
    result = []
    for patient in train_cases:
        mri, meta = load_images(root, 'wang', patient.id)
        target = np.isin(reference(patient, meta), STAGES[stage])
        active = np.flatnonzero(np.any(mri != 0, axis=(0, 2, 3)))
        positive = active[np.any(target[active], axis=(1, 2))]
        negative = np.setdiff1d(active, positive, assume_unique=True)
        result.append((mri, target, meta['extent'], positive if len(positive) else active,
                       negative if len(negative) else active))
    return result


def study_slices(dataset, rng):
    work = []
    for index, (_, _, _, positive, negative) in enumerate(dataset):
        for available, count in ((positive, 7), (negative, SLICES_PER_PATIENT - 7)):
            work.extend((index, z) for z in rng.choice(available, count, replace=len(available) < count))
    rng.shuffle(work)
    return work


def slices_batch(dataset, group):
    x = np.zeros((len(group), 4, *NATIVE[:2]), dtype=np.float16)
    y = np.zeros((len(group), *NATIVE[:2]), dtype=np.float32)
    for k, (patient, z) in enumerate(group):
        mri, target, extent, _, _ = dataset[patient]
        a, b = extent[:2]
        grid = (slice(*a), slice(*b))
        x[(k, slice(None), *grid)] = mri[:, z]
        y[(k, *grid)] = target[z]
    return x, y


@torch.no_grad()
def cascade_context(image, predecessors):
    if not predecessors:
        return image
    probability = None
    for net in predecessors:
        features = image if probability is None else torch.cat((image, probability[:, None]), dim=1)
        probability = net(features.contiguous(memory_format=torch.channels_last)).float().sigmoid().to(image.dtype)
    return torch.cat((image, probability[:, None]), dim=1).contiguous(memory_format=torch.channels_last)


def objective(logits, truth):
    prob = logits.float().sigmoid()
    overlap = (prob * truth).sum(dim=(-1, -2))
    area = (prob + truth).sum(dim=(-1, -2))
    return F.binary_cross_entropy_with_logits(logits.float(), truth) + 1 - ((2 * overlap + 1) / (area + 1)).mean()


def fit_stage(spec, stage, index, predecessors, train_cases, root, folder, signature, gpu):
    weight_path = folder / f'{stage}.pt'
    receipt = folder / f'training-{stage}.json'
    seed = 62031 + 100 * spec['fold'] + index
    torch.manual_seed(seed)
    model = ImprovedFCN(4 if not index else 5).to(device=gpu, memory_format=torch.channels_last)
    if weight_path.is_file():
        proof = load_checkpoint(weight_path, model, signature, spec['training'])
        if not receipt.is_file():
            write(receipt, proof)
        return model.eval()

    dataset = samples(root, train_cases, stage)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)
    partial = weight_path.with_suffix('.resume.pt')
    progress = resume_progress(partial, model, optimizer, signature) or {'epochs': [], 'updates': 0, 'wall_seconds': 0.0}
    if len(progress['epochs']) > EPOCHS:
        raise ValueError(f'The training checkpoint has more epochs than the plan for {stage}.')
    model.train()
    for epoch in range(len(progress['epochs']) + 1, EPOCHS + 1):
        started = perf_counter()
        work = study_slices(dataset, np.random.default_rng(seed + epoch))
        total_loss = torch.zeros((), device=gpu)
        for offset in range(0, len(work), BATCH):
            group = work[offset:offset + BATCH]
            x, y = slices_batch(dataset, group)
            image = torch.from_numpy(x).to(device=gpu, dtype=torch.bfloat16, memory_format=torch.channels_last)
            truth = torch.from_numpy(y).to(device=gpu)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16):
                loss = objective(model(cascade_context(image, predecessors)), truth)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(group)
            progress['updates'] += 1
        average = float(total_loss.item() / len(work))
        if not math.isfinite(average):
            raise ValueError(f'Non-finite training loss for {stage}, fold {spec["fold"]}, epoch {epoch}.')
        seconds = perf_counter() - started
        progress['epochs'].append(dict(epoch=epoch, loss=average, training_slices=len(work), seconds=seconds))
        progress['wall_seconds'] += seconds
        save_progress(partial, model, optimizer, signature, progress)
        print(f'Li fold {spec["fold"]} {stage} epoch {epoch}/{EPOCHS}, loss={average:.5f}, {seconds:.1f} s', flush=True)

    proof = dict(plan_sha256=signature, training_patients=spec['training'], device='cuda', gpu=torch.cuda.get_device_name(gpu),
                 fold=spec['fold'], stage=stage, **progress)
    keep_checkpoint(weight_path, model, proof)
    write(receipt, proof)
    return model.eval()


def fit(spec, root, target, cases, signature, gpu):
    train_cases = example_set('training', spec['training'], cases)
    folder = target / f'fold-{spec["fold"]}'
    frozen = []
    for index, stage in enumerate(STAGES):
        frozen.append(fit_stage(spec, stage, index, frozen, train_cases, root, folder, signature, gpu))


@torch.inference_mode()
def native_prediction(models, mri, meta, gpu):
    # Each input is a complete native axial image. The cache stores only the nonblank MRI support.
    a, b = meta['extent'][:2]
    region = (slice(*a), slice(*b))
    label = np.zeros(mri.shape[1:], dtype=np.uint8)
    for offset in range(0, mri.shape[1], BATCH):
        indices = slice(offset, offset + BATCH)
        tile = mri[:, indices]
        x = np.zeros((tile.shape[1], 4, *NATIVE[:2]), np.float16)
        x[(slice(None), slice(None), *region)] = np.moveaxis(tile, 1, 0)
        image = torch.from_numpy(x).to(device=gpu, dtype=torch.bfloat16, memory_format=torch.channels_last)
        with torch.autocast('cuda', torch.bfloat16):
            p_whole = models[0](image).float().sigmoid()
            p_core = models[1](torch.cat((image, p_whole[:, None].to(image.dtype)), dim=1).contiguous(memory_format=torch.channels_last)).float().sigmoid()
            p_enhancing = models[2](torch.cat((image, p_core[:, None].to(image.dtype)), dim=1).contiguous(memory_format=torch.channels_last))
        whole = (p_whole[(slice(None), *region)] >= .5).cpu().numpy() & np.any(tile != 0, axis=0)
        core = (p_core[(slice(None), *region)] >= .5).cpu().numpy() & whole
        enhancing = (p_enhancing[(slice(None), *region)] >= 0).cpu().numpy() & core
        label[indices] = np.where(enhancing, 4, np.where(core, 1, np.where(whole, 2, 0)))
    return label


def load_models(spec, folder, signature, gpu):
    models, hashes = [], {}
    for index, stage in enumerate(STAGES):
        model = ImprovedFCN(4 if not index else 5)
        checkpoint = folder / f'{stage}.pt'
        load_checkpoint(checkpoint, model, signature, spec['training'])
        models.append(model.to(device=gpu, memory_format=torch.channels_last).eval())
        hashes[stage] = sha(checkpoint)
    return models, hashes


def predict(spec, root, target, cases, signature, gpu):
    folder = target / f'fold-{spec["fold"]}'
    if (folder / 'predictions.json').is_file():
        verify_seal(folder, spec, signature)
        return
    models, hashes = load_models(spec, folder, signature, gpu)
    patients = [cases[patient] for patient in spec['assessment']]
    forbid_reference_access(patients)
    predictions = load_prediction_progress(folder, spec, signature, hashes)
    for patient in patients[len(predictions):]:
        mri, meta = load_images(root, 'wang', patient.id)
        labels = native_prediction(models, mri, meta, gpu)
        row = save_mask(folder, patient.id, labels > 0, meta)
        row['stage_counts'] = dict(case=patient.id, whole=int((labels > 0).sum()), core=int(np.isin(labels, (1, 4)).sum()),
                                   enhancing=int((labels == 4).sum()))
        predictions.append(row)
        save_prediction_progress(folder, signature, hashes, predictions)
        print(f'Li fold {spec["fold"]}: {len(predictions)}/57 native cascade predictions', flush=True)
    write(folder / 'cascade-counts.json', [row['stage_counts'] for row in predictions])
    write_prediction_seal(folder, spec, signature, hashes, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'predict', 'assess'))
    parser.add_argument('--root', type=Path, default=RUNTIME)
    parser.add_argument('--fold', type=int, nargs='+', default=list(range(1, 6)), choices=range(1, 6))
    args = parser.parse_args()
    folds, cases = cohort()
    target = args.root / 'runs' / 'li-independent-cascade'
    settings = {'design': 'Independent implementation from the abstract and a contemporary description',
                'corroborating_stages': DESCRIPTION, 'seven_pixel_branch_report': STROKE_REVIEW,
                'inputs': 'Four whole native axial MRI planes, volume Z normalization', 'widths': list(WIDTHS),
                'branches': [1, 3, 5, 7], 'up_skip': 'Projected deeper encoder map lifted one scale into each decoder block',
                'cascade': 'WT probability conditions TC; TC probability conditions ET. Hard nesting of final masks.',
                'epochs_per_stage': EPOCHS, 'train_slices_per_patient_epoch': SLICES_PER_PATIENT, 'batch': BATCH,
                'loss': 'Binary cross entropy plus soft Dice', 'optimizer': 'AdamW lr=.001, weight_decay=.0001',
                'source_schedule': 'Original training schedule not available; declared reconstruction parameters',
                'checkpoint_interval': 'Every epoch'}
    signature = plan(target, 'Li improved FCN independent reconstruction', SOURCE, settings, folds)
    if args.stage == 'assess':
        assess_run(target, folds, cases, args.fold)
        return
    gpu = device()
    for index in args.fold:
        operation = fit if args.stage == 'fit' else predict
        operation(folds[index - 1], args.root, target, cases, signature, gpu)


if __name__ == '__main__':
    main()
