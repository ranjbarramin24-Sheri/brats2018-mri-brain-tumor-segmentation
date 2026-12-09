"""Alqazzaz et al. SegNet Max DT, with four independently trained modality models."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.tree import DecisionTreeClassifier
from torch import nn
from torch.nn import functional as F

from cohort import (MODALITIES, RUNTIME, cohort, example_set, image_data, load, load_images, reference,
                    replace_file, sha, window, write)
from protocol import (assess_run, device, forbid_reference_access, keep_checkpoint, load_checkpoint,
                      load_prediction_progress, plan, resume_progress, save_mask, save_prediction_progress,
                      save_progress, verify_seal, write_prediction_seal)


SOURCE = 'https://doi.org/10.1007/s41095-019-0139-y'
DEPTHS = (2, 2, 3, 3, 3)
WIDTHS = (64, 128, 256, 512, 512)
N_CLASSES = 4
LABEL_TO_CLASS = np.array([0, 1, 2, 0, 3], np.uint8)
INITIAL = '397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0'


def block(channels, last_logits=False):
    layers = []
    pairs = list(zip(channels, channels[1:]))
    for i, (a, b) in enumerate(pairs):
        layers.append(nn.Conv2d(a, b, 3, padding=1))
        if not (last_logits and i == len(pairs) - 1):
            layers.extend((nn.BatchNorm2d(b), nn.ReLU(inplace=True)))
    return nn.Sequential(*layers)


class SegNet(nn.Module):
    def __init__(self):
        super().__init__()
        inputs = (3, *WIDTHS[:-1])
        self.encoder = nn.ModuleList(block((inc, *([out] * depth))) for inc, out, depth in zip(inputs, WIDTHS, DEPTHS))
        # Each unpool first restores the encoder's channel layout at that level.
        targets = (512, 256, 128, 64, N_CLASSES)
        self.decoder = nn.ModuleList(block((*([inc] * depth), out), last_logits=out == N_CLASSES)
                                     for inc, out, depth in zip(reversed(WIDTHS), targets, reversed(DEPTHS)))

    def forward(self, stack):
        switches = []
        for layer in self.encoder:
            stack = layer(stack)
            shape = stack.shape
            stack, switch = F.max_pool2d(stack, kernel_size=2, stride=2, return_indices=True)
            switches.append((switch, shape))
        for layer, (switch, shape) in zip(self.decoder, reversed(switches)):
            stack = layer(F.max_unpool2d(stack, switch, kernel_size=2, stride=2, output_size=shape))
        return stack

    def initialize_encoder(self, store):
        convs = sorted(int(k.split('.')[1]) for k in store if k.startswith('features.') and k.endswith('.weight'))
        layers = [module for part in self.encoder for module in part if isinstance(module, nn.Conv2d)]
        if len(convs) != 13 or len(layers) != 13:
            raise ValueError('SegNet requires all 13 VGG16 encoder convolutions.')
        with torch.no_grad():
            for idx, layer in zip(convs, layers, strict=True):
                layer.weight.copy_(store[f'features.{idx}.weight'])
                layer.bias.copy_(store[f'features.{idx}.bias'])


def active_slices(images):
    return np.flatnonzero(np.any(images != 0, axis=(0, 2, 3)))


def slice_centers(images, labels, size, rng):
    active = active_slices(images)
    positive = active[np.any(labels[active] != 0, axis=(1, 2))]
    background = np.setdiff1d(active, positive, assume_unique=True)
    if not len(background):
        background = active
    if not len(positive):
        positive = active
    tumor = max(1, round(2 * size / 3))
    pick = lambda values, count: rng.choice(values, count, replace=len(values) < count)
    return np.concatenate((pick(positive, tumor), pick(background, size-tumor)))


def orientations(modality, zs):
    indices = np.clip(np.asarray(zs)[:, None] + np.array((-1, 0, 1)), 0, len(modality)-1)
    return np.ascontiguousarray(modality[indices])


def training_cases(data_root, ids):
    out = []
    for person in ids:
        images, meta = load_images(data_root, 'segnet', person.id)
        tumor_class = LABEL_TO_CLASS[reference(person, meta)]
        active = active_slices(images)
        positive = active[np.any(tumor_class[active] != 0, axis=(1, 2))]
        out.append((images, tumor_class, active, positive))
    return out


def train_full_channel(sp, root, source, samples, initial_state, gpu, settings, signature, until_epoch):
    modality = MODALITIES[source]
    path = root / f'fold-{sp["fold"]}' / f'{modality}.pt'
    receipt = path.with_name(f'training-{modality}.json')
    seed = 18201 + 300 * sp['fold'] + source
    torch.manual_seed(seed)
    model = SegNet()
    if path.is_file():
        proof = load_checkpoint(path, model, signature, sp['training'])
        if len(proof['epochs']) != settings['epochs']:
            raise ValueError(f'The checkpoint at {path} does not contain all training epochs.')
        if not receipt.is_file():
            write(receipt, proof)
        return

    model.initialize_encoder(initial_state)
    model = model.to(device=gpu, memory_format=torch.channels_last).train()
    optim = torch.optim.SGD(model.parameters(), lr=settings['learning_rate'], momentum=.9, foreach=True)
    partial = path.with_suffix('.resume.pt')
    progress = resume_progress(partial, model, optim, signature) or {'epochs': [], 'updates': 0, 'wall_seconds': 0.0}
    completed = len(progress['epochs'])
    target = min(until_epoch or settings['epochs'], settings['epochs'])
    if completed >= target and completed < settings['epochs']:
        return

    image_shape = (len(samples), *samples[0][1].shape)
    images = torch.empty(image_shape, dtype=torch.float16, device=gpu)
    labels = torch.empty(image_shape, dtype=torch.uint8, device=gpu)
    centres = []
    class_pixels = np.zeros(N_CLASSES, dtype=np.int64)
    for i, (stack, reference_mask, active, _) in enumerate(samples):
        images[i].copy_(torch.from_numpy(np.array(stack[source], copy=True)))
        labels[i].copy_(torch.from_numpy(reference_mask))
        centres.extend((i, int(z)) for z in active)
        class_pixels += np.bincount(reference_mask.ravel(), minlength=N_CLASSES)
    centres = torch.tensor(centres, dtype=torch.long, device=gpu)
    offsets = torch.tensor([-1, 0, 1], device=gpu)
    weights = np.sqrt(class_pixels[0] / np.maximum(class_pixels, 1)).clip(1, settings['maximum_class_weight'])
    weights = torch.as_tensor(weights, dtype=torch.float32, device=gpu)

    print(f'SegNet fold {sp["fold"]} {modality}: {len(centres):,} planes per epoch on CUDA, '
          f'batch {settings["batch"]}, starting after epoch {completed}', flush=True)
    for epoch in range(completed + 1, target + 1):
        began = perf_counter()
        order = torch.randperm(len(centres), device=gpu, generator=torch.Generator(device=gpu).manual_seed(seed + epoch))
        running = torch.zeros((), device=gpu)
        for indices in order.split(settings['batch']):
            ids, zs = centres[indices].unbind(1)
            stack_z = (zs[:, None] + offsets).clamp(0, images.shape[1] - 1)
            x = images[ids[:, None], stack_z].to(torch.bfloat16, memory_format=torch.channels_last)
            y = labels[ids, zs].long()
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16):
                loss = F.cross_entropy(model(x), y, weight=weights)
            loss.backward()
            optim.step()
            running += loss.detach() * len(indices)
            progress['updates'] += 1
        average = float(running.item() / len(centres))
        if not math.isfinite(average):
            raise ValueError(f'Non-finite training loss in {modality}, epoch {epoch}.')
        sec = perf_counter() - began
        progress['epochs'].append({'epoch': epoch, 'loss': average, 'seconds': sec, 'training_slices': len(centres)})
        progress['wall_seconds'] += sec
        save_progress(partial, model, optim, signature, progress)
        print(f'SegNet fold {sp["fold"]} {modality} epoch {epoch}/{settings["epochs"]} '
              f'loss {average:.5f}, {sec:.1f} s', flush=True)
    if len(progress['epochs']) == settings['epochs']:
        proof = dict(plan_sha256=signature, training_patients=sp['training'], device='cuda', gpu=torch.cuda.get_device_name(gpu),
                     fold=sp['fold'], modality=modality, training_class_pixels=class_pixels.tolist(),
                     class_weights=weights.tolist(), **progress)
        keep_checkpoint(path, model, proof)
        write(receipt, proof)


def train_channel(sp, root, source, samples, initial_state, gpu, settings, signature):
    path = root / f'fold-{sp["fold"]}' / f'{MODALITIES[source]}.pt'
    model = SegNet()
    if path.is_file():
        load_checkpoint(path, model, signature, sp['training'])
        return
    seed = 18201 + 300 * sp['fold'] + source
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.initialize_encoder(initial_state)
    model = model.to(device=gpu, memory_format=torch.channels_last).train()
    optim = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=.9, foreach=True)
    trace = []
    total_updates = 0
    start = perf_counter()
    for epoch in range(1, settings['epochs'] + 1):
        began = perf_counter()
        work = []
        for case, (images, labels, active, positive) in enumerate(samples):
            if settings['training_slices_per_patient'] is None:
                chosen = active
            else:
                pos = positive if len(positive) else active
                rest = np.setdiff1d(active, pos, assume_unique=True)
                rest = rest if len(rest) else active
                size = settings['training_slices_per_patient']
                tumor = max(1, round(2 * size / 3))
                chosen = np.r_[rng.choice(pos, tumor, replace=len(pos)<tumor), rng.choice(rest, size-tumor, replace=len(rest)<size-tumor)]
            work.extend((case, int(z)) for z in chosen)
        rng.shuffle(work)
        running = torch.zeros((), device=gpu)
        batch = settings['batch']
        for offset in range(0, len(work), batch):
            group = work[offset:offset+batch]
            x = np.concatenate([orientations(samples[c][0][source], [z]) for c, z in group])
            y = np.stack([samples[c][1][z] for c, z in group])
            x = torch.from_numpy(x).to(device=gpu, dtype=torch.float32, memory_format=torch.channels_last)
            y = torch.from_numpy(y).to(device=gpu, dtype=torch.long)
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16):
                output = model(x)
                loss = F.cross_entropy(output, y)
            loss.backward()
            optim.step()
            running += loss.detach() * len(group)
            total_updates += 1
        torch.cuda.synchronize()
        average = float(running.item()/len(work))
        if not math.isfinite(average):
            raise ValueError('Non-finite training loss.')
        trace.append({'epoch':epoch, 'loss':average, 'seconds':perf_counter()-began, 'training_slices':len(work)})
        print(f'SegNet fold {sp["fold"]} {MODALITIES[source]} epoch {epoch}/{settings["epochs"]} '
              f'loss {average:.5f}, {trace[-1]["seconds"]:.1f} s', flush=True)
    proof = dict(plan_sha256=signature, training_patients=sp['training'], device='cuda', gpu=torch.cuda.get_device_name(gpu),
                 fold=sp['fold'], modality=MODALITIES[source], epochs=trace, updates=total_updates,
                 wall_seconds=perf_counter() - start)
    keep_checkpoint(path, model, proof)
    write(path.with_name(f'training-{MODALITIES[source]}.json'), proof)


@torch.inference_mode()
def fused_features(models, prepared, raw, zs, gpu, batch=12, probabilities=False):
    for n in range(0, len(zs), batch):
        selection = np.asarray(zs[n:n + batch])
        maximum = None
        for i, model in enumerate(models):
            stack = orientations(prepared[i], selection)
            x = torch.from_numpy(stack).to(device=gpu, dtype=torch.float32, memory_format=torch.channels_last)
            with torch.autocast('cuda', torch.bfloat16):
                score = model(x).float()
            if probabilities:
                score = score.softmax(dim=1)
            maximum = score if maximum is None else torch.maximum(maximum, score)
        scores = maximum.movedim(1, -1).cpu().numpy()
        intensities = np.moveaxis(raw[:, selection], 0, -1)
        yield selection, np.concatenate((scores, intensities), axis=-1)


def raw_intensities(person, meta):
    crop = window(meta['extent'])
    return np.stack([np.moveaxis(image_data(p)[0][crop], -1, 0) for p in person.images])


def tree_fit(models, train, root, gpu, f, settings):
    features, targets = [], []
    rng = np.random.default_rng(888701+f)
    sampling = settings.get('tree_sampling', 'class-capped')
    pixel_budget = settings.get('tree_pixel_budget', settings['tree_max_samples_per_plane_class'])
    for person in train:
        prep, meta = load_images(root, 'segnet', person.id)
        truth = LABEL_TO_CLASS[reference(person, meta)]
        if sampling == 'all-active-planes':
            zs = active_slices(prep)
        elif sampling == 'uniform-brain':
            active = active_slices(prep)
            zs = rng.choice(active, settings['tree_training_center_planes'], replace=False)
        else:
            zs = slice_centers(prep, truth, settings['tree_training_center_planes'], rng)
        raw = raw_intensities(person, meta)
        for selection, values in fused_features(models, prep, raw, zs, gpu, probabilities=settings.get('use_probabilities', False)):
            for z, matrix in zip(selection, values, strict=True):
                candidates = np.flatnonzero(np.any(raw[:, z] != 0, axis=0))
                labels = truth[z].ravel()
                if not len(candidates):
                    continue
                if sampling != 'class-capped':
                    inds = rng.choice(candidates, min(len(candidates), pixel_budget), replace=False)
                else:
                    chosen = []
                    for code in range(N_CLASSES):
                        available = candidates[labels[candidates] == code]
                        if len(available):
                            chosen.append(rng.choice(available, min(len(available), pixel_budget), replace=False))
                    inds = np.concatenate(chosen)
                features.append(matrix.reshape(-1, 8)[inds])
                targets.append(labels[inds])
    tree = DecisionTreeClassifier(max_depth=15, random_state=4149+f)
    tree.fit(np.concatenate(features), np.concatenate(targets))
    print(f'SegNet fold {f}: decision tree fitted from {sum(map(len, targets)):,} training pixels', flush=True)
    return tree


def load_models(spec, path, signature, gpu):
    models, hashes = [], {}
    for channel in MODALITIES:
        model = SegNet()
        path_for_channel = path / f'{channel}.pt'
        load_checkpoint(path_for_channel, model, signature, spec['training'])
        models.append(model.to(device=gpu, memory_format=torch.channels_last).eval())
        hashes[channel] = sha(path_for_channel)
    return models, hashes


def fit(spec, workspace, target, cases, settings, gpu, signature, modality=None, until_epoch=None):
    path = target / f'fold-{spec["fold"]}'
    path.mkdir(parents=True, exist_ok=True)
    weight_path = workspace / 'sources' / 'vgg16-397923af.pth'
    if sha(weight_path) != INITIAL:
        raise ValueError('The public VGG16 ImageNet initialization does not match the recorded file.')
    train_cases = example_set('training', spec['training'], cases)
    wanted = tuple(range(len(MODALITIES))) if modality is None else (MODALITIES.index(modality),)
    if any(not (path / f'{MODALITIES[i]}.pt').is_file() for i in wanted):
        weights = torch.load(weight_path, map_location='cpu', weights_only=True)
        weights = {k:v for k,v in weights.items() if k.startswith('features.')}
        samples = training_cases(workspace, train_cases)
        for i in wanted:
            if settings['training_slices_per_patient'] is None:
                train_full_channel(spec, target, i, samples, weights, gpu, settings, signature, until_epoch)
            else:
                train_channel(spec, target, i, samples, weights, gpu, settings, signature)
    if not all((path / f'{c}.pt').is_file() for c in MODALITIES):
        return
    marker = path / 'tree-fit.json'
    models, hashes = load_models(spec, path, signature, gpu)
    if not marker.is_file():
        classifier = tree_fit(models, train_cases, workspace, gpu, spec['fold'], settings)
        path_tree = path / 'max-dt.joblib'
        staging = path_tree.with_suffix('.tmp')
        joblib.dump(classifier, staging, compress=3)
        replace_file(staging, path_tree)
        write(marker, {'plan_sha256':signature, 'training_patients':spec['training'], 'inputs':hashes,
                       'depth':15, 'tree_sha256':sha(path_tree)})


def load_predictor(spec, path, signature, gpu):
    path_tree = path / 'max-dt.joblib'
    models, hashes = load_models(spec, path, signature, gpu)
    tree_info = load(path / 'tree-fit.json')
    if (tree_info['inputs'] != hashes or tree_info['training_patients'] != spec['training'] or
            tree_info['plan_sha256'] != signature or tree_info['tree_sha256'] != sha(path_tree)):
        raise ValueError('Decision tree training evidence does not match the frozen fold.')
    classifier = joblib.load(path_tree)
    hashes['tree'] = tree_info['tree_sha256']
    return models, classifier, hashes


def native_prediction(models, classifier, prepared, raw, gpu, settings):
    final = np.zeros(prepared.shape[1:], dtype=bool)
    for zs, values in fused_features(models, prepared, raw, active_slices(prepared), gpu,
                                    probabilities=settings.get('use_probabilities', False)):
        final[zs] = classifier.predict(values.reshape(-1, 8)).reshape(values.shape[:-1]) > 0
        final[zs] &= np.any(raw[:, zs] != 0, axis=0)
    return final


def predict(spec, workspace, target, cases, signature, gpu, settings):
    path = target / f'fold-{spec["fold"]}'
    if (path / 'predictions.json').is_file():
        verify_seal(path, spec, signature)
        return
    models, classifier, hashes = load_predictor(spec, path, signature, gpu)
    selected = [cases[p] for p in spec['assessment']]
    forbid_reference_access(selected)
    predictions = load_prediction_progress(path, spec, signature, hashes)
    for i, person in enumerate(selected[len(predictions):], len(predictions) + 1):
        prep, meta = load_images(workspace, 'segnet', person.id)
        raw = raw_intensities(person, meta)
        final = native_prediction(models, classifier, prep, raw, gpu, settings)
        predictions.append(save_mask(path, person.id, final, meta))
        save_prediction_progress(path, signature, hashes, predictions)
        if i % 10 == 0 or i == len(selected):
            print(f'SegNet fold {spec["fold"]}: {i}/{len(selected)} native test predictions', flush=True)
    write_prediction_seal(path, spec, signature, hashes, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'predict','assess'))
    parser.add_argument('--root', type=Path, default=RUNTIME)
    parser.add_argument('--profile', choices=('paper-schedule','case-sampled','short-training'), default='paper-schedule')
    parser.add_argument('--fold', type=int, nargs='+', default=list(range(1, 6)))
    parser.add_argument('--modality', choices=MODALITIES, help='Train only the named modality in this command')
    parser.add_argument('--until-epoch', type=int, help='Save and pause training at this epoch without sealing a final model')
    args = parser.parse_args()
    folds, cases = cohort()
    target = args.root / 'runs' / f'segnet-{args.profile}'
    short = args.profile == 'short-training'
    sampled = args.profile == 'case-sampled'
    full = args.profile == 'paper-schedule'
    if ((args.modality is not None or args.until_epoch is not None) and (not full or args.stage != 'fit')
            or args.until_epoch is not None and (not 1 <= args.until_epoch <= 80 or args.modality is None)):
        parser.error('Pausing at a selected epoch requires a paper-schedule fit and a selected modality.')
    settings = {'profile':args.profile, 'epochs':(2 if short else 6 if sampled else 80),
                'training_slices_per_patient':(4 if short else 8 if sampled else None),
                'batch':12, 'n4_shrink':4, 'n4_iterations':[50,50,30,20], 'central_crop':[192,192],
                'optimizer':'SGD with 0.9 momentum', 'learning_rate':1e-4, 'weight_initialization':'VGG16 ImageNet encoder weights and fresh decoder',
                'decision_tree_depth':15, 'tree_training_center_planes':5, 'tree_max_samples_per_plane_class':384,
                'modalities':list(MODALITIES), 'fusion':'Classwise maximum of logits plus raw MRI intensities',
                'numeric_precision':'BF16 CUDA convolution; float32 objective'}
    # Keep the already sealed diagnostic configuration byte-for-byte identical.
    if sampled:
        settings.update(tree_sampling='uniform-brain', tree_training_center_planes=8, tree_pixel_budget=1536)
    if full:
        settings.update(batch=24, tree_sampling='all-active-planes', tree_training_center_planes=None,
                        tree_pixel_budget=128, use_probabilities=True, maximum_class_weight=8.0,
                        loss='Cross entropy with fit-fold inverse-square-root class frequency weights capped at 8',
                        fusion='Classwise maximum of modality softmax probabilities plus four raw MRI intensities',
                        checkpoint_interval='Every epoch')
    signature = plan(target, 'Alqazzaz SegNet Max DT', SOURCE, settings, folds)
    if args.stage == 'assess':
        assess_run(target, folds, cases, args.fold)
        return
    gpu = device()
    for f in args.fold:
        if args.stage == 'fit':
            fit(folds[f-1], args.root, target, cases, settings, gpu, signature, args.modality, args.until_epoch)
        else:
            predict(folds[f-1], args.root, target, cases, signature, gpu, settings)


if __name__ == '__main__':
    main()
