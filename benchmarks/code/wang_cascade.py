"""Anisotropic 2.5-D WNet, TNet and ENet from Wang et al. (2019).

Architecture port based on the public NiftyNet/TensorFlow network by Guotai Wang.
Copyright (c) 2017-2018 University College London. See THIRD_PARTY.md.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

from cohort import RUNTIME, cohort, example_set, load_images, reference, sha, window, write
from protocol import (assess_run, device, forbid_reference_access, keep_checkpoint, load_checkpoint,
                      load_prediction_progress, plan, resume_progress, save_mask, save_prediction_progress,
                      save_progress, verify_seal, write_prediction_seal)


SOURCE = 'https://doi.org/10.3389/fncom.2019.00056'
UPSTREAM = 'https://github.com/taigw/brats17/tree/d44297e37f4cccaf691217554980b65c2bc87990'
VIEWS = {'axial':(0,1,2), 'sagittal':(1,0,2), 'coronal':(2,0,1)}
LABEL_SETS = {'whole':(1,2,4), 'core':(1,4), 'enhancing':(4,)}
SIDES = {'whole':144, 'core':96, 'enhancing':64}
FILTERS = 32


def conv(a, b, kernel=(1,3,3), stride=1, **kwargs):
    return nn.Conv3d(a,b,kernel,stride=stride,bias=False,**kwargs)


class Residual(nn.Module):
    def __init__(self, a, dilation=1, figure2=False):
        super().__init__()
        p = (0, dilation, dilation)
        d = (1, dilation, dilation)
        if figure2:
            self.net = nn.Sequential(conv(a, FILTERS, padding=p, dilation=d), nn.BatchNorm3d(FILTERS, eps=1e-5),
                                     nn.PReLU(FILTERS), conv(FILTERS, FILTERS, padding=p, dilation=d),
                                     nn.BatchNorm3d(FILTERS, eps=1e-5), nn.PReLU(FILTERS))
        else:
            self.net = nn.Sequential(nn.BatchNorm3d(a, eps=1e-5), nn.PReLU(a), conv(a, FILTERS, padding=p, dilation=d),
                                     nn.BatchNorm3d(FILTERS, eps=1e-5), nn.PReLU(FILTERS),
                                     conv(FILTERS, FILTERS, padding=p, dilation=d))

    def forward(self, x):
        channels = x.shape[1]
        result = self.net(x)
        if channels != FILTERS:
            delta = FILTERS - channels
            x = F.pad(x, (0, 0, 0, 0, 0, 0, delta // 2, delta - delta // 2))
        return result + x


def fuse_depth():
    return nn.Sequential(conv(FILTERS, FILTERS, kernel=(3,1,1)), nn.BatchNorm3d(FILTERS, eps=1e-5), nn.PReLU(FILTERS))


class Down(nn.Sequential):
    def __init__(self):
        super().__init__(conv(FILTERS,FILTERS,stride=(1,2,2)),nn.BatchNorm3d(FILTERS,eps=1e-5),nn.PReLU(FILTERS))

    def forward(self, x):
        return super().forward(F.pad(x, (0, 1, 0, 1)))


class Up(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.transposed = nn.ConvTranspose3d(a,b,(1,3,3),stride=(1,2,2),bias=False)
        self.norm = nn.BatchNorm3d(b, eps=1e-5)
        self.activation = nn.PReLU(b)

    def forward(self, x):
        x = self.transposed(x)[..., :-1, :-1]
        return self.activation(self.norm(x))


class AnisotropicCNN(nn.Module):
    def __init__(self, stage, figure2=False):
        super().__init__()
        twice = stage != 'enhancing'
        self.figure2 = figure2
        self.level1 = nn.Sequential(Residual(4, figure2=figure2), Residual(FILTERS, figure2=figure2), fuse_depth(),
                                    Down() if twice else nn.Identity())
        self.level2 = nn.Sequential(Residual(FILTERS, figure2=figure2), Residual(FILTERS, figure2=figure2), fuse_depth())
        self.level3 = nn.Sequential(Down(), *(Residual(FILTERS, r, figure2) for r in (1, 2, 3)), fuse_depth())
        self.level4 = nn.Sequential(*(Residual(FILTERS, r, figure2) for r in (3, 2, 1)), fuse_depth())
        if figure2:
            self.pred1, self.pred2, self.pred3 = (conv(FILTERS, 2, padding=(0, 1, 1)) for _ in range(3))
            self.output = conv(6, 2, padding=(0, 1, 1))
        else:
            self.pred1 = Up(FILTERS, 2) if twice else conv(FILTERS, 2, padding=(0, 1, 1))
            self.pred2 = nn.Sequential(Up(FILTERS, 4), Up(4, 4) if twice else nn.Identity())
            self.pred3 = nn.Sequential(Up(FILTERS, 8), Up(8, 8) if twice else nn.Identity())
            self.output = conv(14, 2, padding=(0, 1, 1))

    def forward(self, data):
        a = self.level2(self.level1(data))
        b = self.level3(a)
        c = self.level4(b)
        scores = (self.pred1(a[:,:,2:-2]), self.pred2(b[:,:,1:-1]), self.pred3(c))
        if self.figure2:
            resolution = (scores[0].shape[2], *data.shape[-2:])
            scores = tuple(F.interpolate(score, size=resolution, mode='trilinear', align_corners=False) for score in scores)
        return self.output(torch.cat(scores, dim=1))


def view_array(array, view):
    axes = VIEWS[view]
    return array.transpose(tuple(array.ndim-3+i for i in axes)) if array.ndim == 3 else array.transpose((0,*(i+1 for i in axes)))


def restore_view(array, view):
    return array.transpose(np.argsort(VIEWS[view]))


def slice_box(array, mask, margin=5):
    loc = np.argwhere(mask)
    if not len(loc):
        return array, tuple(slice(0,d) for d in mask.shape)
    lows = np.maximum(0, loc.min(0)-margin)
    highs = np.minimum(mask.shape, loc.max(0)+margin+1)
    roi = tuple(slice(a,b) for a,b in zip(lows,highs,strict=True))
    return array[(slice(None),*roi)], roi


def crop_patch(array, center, size):
    n = array.ndim - 3
    spatial = array.shape[n:]
    lower = [int(c)-length//2 for c,length in zip(center,size,strict=True)]
    upper = [a+s for a,s in zip(lower,size,strict=True)]
    slices = tuple(slice(max(0,a),min(b,s)) for a,b,s in zip(lower,upper,spatial,strict=True))
    pads = tuple((max(0,-a),max(0,b-s)) for a,b,s in zip(lower,upper,spatial,strict=True))
    return np.pad(array[(slice(None),)*n+slices], ((0,0),)*n+pads)


def extract_examples(root, train_cases, stage):
    dataset = []
    for person in train_cases:
        stack, meta = load_images(root,'wang',person.id)
        raw = reference(person,meta)
        target = np.isin(raw,LABEL_SETS[stage])
        if stage != 'whole':
            prior = raw != 0 if stage == 'core' else np.isin(raw,(1,4))
            stack, roi = slice_box(stack,prior)
            target = target[roi]
        support = np.any(stack!=0,axis=0)[::4,::4,::4]
        positive = np.argwhere(target[::2,::2,::2]).astype(np.int16)*2
        background = np.argwhere(support & ~target[::4,::4,::4]).astype(np.int16)*4
        if len(positive) == 0:
            positive = background
        if len(background) == 0:
            background = positive
        dataset.append((stack,target,positive,background))
    return dataset


def dice_loss(logits, labels):
    prob = logits.float().softmax(1)
    ref = F.one_hot(labels,num_classes=2).movedim(-1,1).float()
    axis = (0,2,3,4)
    # Soft Dice with squared denominator, calculated over the two output labels.
    return 1-((2*(prob*ref).sum(axis)+1.)/(prob.square().sum(axis)+ref.square().sum(axis)+1.)).mean()


def augmentation_matrix(rng):
    scale = rng.uniform(.8, 1.2)
    flips = rng.choice((-1, 1), 3)
    return Rotation.from_euler('xyz', rng.uniform(0, 2*np.pi, 3)).as_matrix() @ np.diag(scale * flips)


def augment_batch(image,target,rng):
    matrices = np.stack([augmentation_matrix(rng) for _ in range(len(image))])
    # Coordinate correction preserves voxel aspect for non-cubic training patches.
    extent = np.asarray(image.shape[2:][::-1],dtype=np.float64)
    matrices = np.diag(1/extent) @ matrices @ np.diag(extent)
    affine = np.pad(matrices,((0,0),(0,0),(0,1)))
    transform = torch.from_numpy(affine).to(device=image.device,dtype=torch.float32)
    grid = F.affine_grid(transform,image.shape,align_corners=False)
    altered = F.grid_sample(image,grid,mode='bilinear',align_corners=False)
    labels = F.grid_sample(target[:,None].float(),grid,mode='nearest',align_corners=False)[:,0]
    return altered + torch.randn_like(altered)*.05, labels.long()


def fit_stage(fold, stage, view, dataset, root, settings, signature, gpu, until_update=None):
    name = f'{stage}-{view}'
    path = root / f'fold-{fold["fold"]}' / f'{name}.pt'
    receipt = path.with_name(f'training-{name}.json')
    full = settings['profile'] == 'paper-schedule'
    seed = 19313 + 210*fold['fold'] + 13*list(LABEL_SETS).index(stage) + list(VIEWS).index(view)
    if full:
        torch.manual_seed(seed)
    model = AnisotropicCNN(stage, settings.get('architecture') == 'journal-figure-2')
    if path.is_file():
        proof = load_checkpoint(path, model, signature, fold['training'])
        if proof['updates'] != settings['updates']:
            raise ValueError(f'The checkpoint at {path} does not contain all training updates.')
        if not receipt.is_file():
            write(receipt, proof)
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.to(device=gpu,memory_format=torch.channels_last_3d).train()
    optim = torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-7,fused=True)
    size = (19,SIDES[stage],SIDES[stage])
    steps = settings['updates']
    batch_size = settings['batch']
    start = perf_counter()
    partial = path.with_suffix('.resume.pt')
    progress = resume_progress(partial, model, optim, signature) if full else None
    completed = 0 if progress is None else progress['update']
    previous_seconds = 0.0 if progress is None else progress['wall_seconds']
    visited = set() if progress is None else set(progress['visited'])
    trace = [] if progress is None else progress['trace']
    patient_order = np.arange(len(dataset)) if progress is None else np.asarray(progress['patient_order'])
    if progress is not None:
        rng.bit_generator.state = progress['data_rng']
    target = min(until_update or steps, steps)
    if completed >= target and completed < steps:
        return
    log_period = 200 if full else 40
    for i in range(completed, target):
        position = i*batch_size % len(dataset)
        if position == 0:
            rng.shuffle(patient_order)
        indices = patient_order[position:position+batch_size]
        images, targets = [], []
        for case in indices:
            stack, target_volume, pos, neg = dataset[case]
            pool = pos if rng.random()<.67 else neg
            xyz = pool[rng.integers(len(pool))][list(VIEWS[view])]
            images.append(crop_patch(view_array(stack,view),xyz,size))
            targets.append(crop_patch(view_array(target_volume,view),xyz,size))
            visited.add(int(case))
        x = torch.from_numpy(np.stack(images)).to(device=gpu,dtype=torch.float32,memory_format=torch.channels_last_3d)
        y = torch.from_numpy(np.stack(targets)).to(device=gpu,dtype=torch.long)
        if settings['training_augmentation']:
            x,y = augment_batch(x,y,rng)
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            scores = model(x)
            loss = dice_loss(scores,y[:,4:-4])
        loss.backward()
        optim.step()
        if (i+1) % log_period == 0 or i+1 == target:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError(f'Non-finite {name} loss.')
            entry = {'update':i+1,'loss':value,'wall_seconds':previous_seconds + perf_counter()-start,
                     'training_patients_seen':len(visited)}
            trace.append(entry)
            print(f'Wang fold {fold["fold"]}, {name} CUDA {i+1}/{steps}, loss {value:.5f}, {entry["wall_seconds"]:.1f} s',flush=True)
            if full and ((i+1) % settings['checkpoint_updates'] == 0 or i+1 == target):
                save_progress(partial, model, optim, signature, dict(update=i+1, trace=trace, visited=sorted(visited),
                              wall_seconds=entry['wall_seconds'], patient_order=patient_order.tolist(),
                              data_rng=rng.bit_generator.state))
    if target < steps:
        return
    if len(visited) != len(dataset):
        raise ValueError('The training budget must visit all 200 designated fit patients.')
    proof = dict(plan_sha256=signature,training_patients=fold['training'],updates=steps,trace=trace,device='cuda',
                 fold=fold['fold'],view=view,stage=stage,gpu=torch.cuda.get_device_name(gpu),
                 wall_seconds=trace[-1]['wall_seconds'])
    keep_checkpoint(path,model,proof)
    write(receipt,proof)


def train(spec, stages, work, destination, cases, settings, signature, gpu, views=VIEWS, until_update=None):
    training = example_set('training',spec['training'],cases)
    for stage in stages:
        folder = destination / f'fold-{spec["fold"]}'
        if all((folder / f'{stage}-{view}.pt').is_file() and (folder / f'training-{stage}-{view}.json').is_file()
               for view in views):
            continue
        dataset = extract_examples(work,training,stage)
        for view in views:
            fit_stage(spec,stage,view,dataset,destination,settings,signature,gpu,until_update)


@torch.inference_mode()
def volume_inference(network, image_view, gpu):
    depth,height,width = image_view.shape[1:]
    pad_inplane = (0, (-width)%4, 0, (-height)%4)
    stack = torch.from_numpy(np.array(image_view,copy=True)).to(device=gpu,dtype=torch.float32).unsqueeze(0)
    padded = F.pad(stack,(*pad_inplane,4,4))
    scores = []
    for start in range(0,depth,11):
        slab = padded[:,:,start:min(start+11,depth)+8].contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast('cuda',torch.bfloat16):
            pred = network(slab)[0,:,:,:height,:width]
        scores.append(pred.float().softmax(0)[1].cpu().numpy())
    return np.concatenate(scores,axis=0)


def views_predict(networks, volume, gpu):
    combined = np.zeros(volume.shape[1:],dtype=np.float32)
    for view,model in networks.items():
        scores = volume_inference(model,view_array(volume,view),gpu)
        combined += restore_view(scores,view)/len(networks)
    return combined


def transformed(array, matrix, order):
    origin = (np.array(array.shape,dtype=float)-1)/2
    return ndi.affine_transform(array,matrix,offset=origin-matrix@origin,order=order,mode='constant',cval=0,prefilter=False)


def votes_for_stage(models, volume, gpu, num, rng):
    if not num:
        return views_predict(models,volume,gpu) > .5
    votes = np.zeros(volume.shape[1:],dtype=np.uint8)
    for _ in range(num):
        forward = augmentation_matrix(rng)
        altered = np.stack([transformed(x.astype(np.float32),forward,1) for x in volume])
        altered += rng.normal(0,.05,altered.shape).astype(np.float32)
        predicted = views_predict(models,altered,gpu) > .5
        votes += transformed(predicted,np.linalg.inv(forward),0)
    return votes > num/2


def transform_cuda(volume, matrix, mode):
    # scipy and the MRI cache index Z/Y/X, while grid_sample maps X/Y/Z.
    extent = np.asarray(volume.shape[-3:][::-1], dtype=np.float64)
    matrix = np.diag(1 / extent) @ matrix[::-1, ::-1] @ np.diag(extent)
    affine = np.pad(matrix, ((0, 0), (0, 1)))
    affine = torch.as_tensor(affine, device=volume.device, dtype=torch.float32).unsqueeze(0)
    grid = F.affine_grid(affine, volume.shape, align_corners=False)
    return F.grid_sample(volume, grid, mode=mode, align_corners=False)


def views_predict_cuda(networks, volume):
    aggregate = torch.zeros(volume.shape[1:], dtype=torch.float32, device=volume.device)
    for view, model in networks.items():
        axes = VIEWS[view]
        image = volume.permute(0, *(axis + 1 for axis in axes))[None]
        depth, height, width = image.shape[-3:]
        padded = F.pad(image, (0, (-width) % 4, 0, (-height) % 4, 4, 4))
        outputs = []
        for start in range(0, depth, 11):
            slab = padded[:, :, start:min(start + 11, depth) + 8].contiguous(memory_format=torch.channels_last_3d)
            with torch.autocast('cuda', torch.bfloat16):
                result = model(slab)[0, :, :, :height, :width]
            outputs.append(result.float().softmax(dim=0)[1])
        prediction = torch.cat(outputs).permute(*np.argsort(axes).tolist())
        aggregate.add_(prediction, alpha=1 / len(networks))
    return aggregate


def votes_for_stage_cuda(networks, volume, gpu, count, rng):
    volume = torch.as_tensor(np.array(volume, copy=True), dtype=torch.float32, device=gpu).unsqueeze(0)
    votes = torch.zeros(volume.shape[-3:], dtype=torch.uint8, device=gpu)
    noise = torch.Generator(device=gpu).manual_seed(int(rng.integers(1, 2**31)))
    for _ in range(count):
        matrix = augmentation_matrix(rng)
        augmented = transform_cuda(volume, matrix, 'bilinear')
        augmented.add_(torch.randn(augmented.shape, device=gpu, generator=noise), alpha=.05)
        predicted = (views_predict_cuda(networks, augmented[0]) > .5).float()[None, None]
        restored = transform_cuda(predicted, np.linalg.inv(matrix), 'nearest')[0, 0]
        votes.add_(restored.to(torch.uint8))
    foreground_mri = (volume[0] != 0).any(dim=0)
    return ((votes > count / 2) & foreground_mri).cpu().numpy()


def load_ensembles(spec, stages, path, settings, signature, gpu):
    ensembles = {}
    hashes = {}
    for stage in stages:
        models = {}
        for view in VIEWS:
            model = AnisotropicCNN(stage, settings.get('architecture') == 'journal-figure-2')
            name = f'{stage}-{view}'
            file = path/f'{name}.pt'
            load_checkpoint(file,model,signature,spec['training'])
            models[view] = model.to(device=gpu,memory_format=torch.channels_last_3d).eval()
            hashes[name] = sha(file)
        ensembles[stage] = models
    return ensembles, hashes


@torch.inference_mode()
def native_prediction(ensembles, volume, gpu, settings, fold, position):
    full = settings['profile'] == 'paper-schedule'
    voting = votes_for_stage_cuda if full else votes_for_stage
    random = np.random.default_rng(81571 + 100 * fold + position)
    rounds = settings['tta_rounds']
    whole = voting(ensembles['whole'], volume, gpu, rounds, random)
    if 'core' not in ensembles:
        return whole, {}
    if not whole.any():
        return whole, {'core_pixels': 0, 'enhancing_pixels': 0}

    next_volume, core_box = slice_box(volume, whole)
    core = voting(ensembles['core'], next_volume, gpu, rounds, random) & whole[core_box]
    native_classes = whole.astype(np.uint8) * 2
    native_classes[core_box][core] = 1
    if core.any():
        enhance_volume, enhance_box = slice_box(next_volume, core)
        enhanced = voting(ensembles['enhancing'], enhance_volume, gpu, rounds, random) & core[enhance_box]
        native_classes[core_box][enhance_box][enhanced] = 4
    if not np.array_equal(whole, native_classes > 0):
        raise ValueError('Nested cascade must preserve its whole-tumor projection.')
    return whole, {'core_pixels': int(core.sum()), 'enhancing_pixels': int(np.count_nonzero(native_classes == 4))}


def predict(spec, stages, work, destination, cases, settings, signature, gpu):
    fold = spec['fold']
    path = destination / f'fold-{fold}'
    if (path / 'predictions.json').is_file():
        verify_seal(path, spec, signature)
        return
    ensembles, hashes = load_ensembles(spec, stages, path, settings, signature, gpu)
    patients = [cases[pid] for pid in spec['assessment']]
    forbid_reference_access(patients)
    full = settings['profile'] == 'paper-schedule'
    predictions = load_prediction_progress(path, spec, signature, hashes)
    for i, patient in enumerate(patients[len(predictions):], len(predictions) + 1):
        volume, meta = load_images(work, 'wang', patient.id)
        mask, nested_counts = native_prediction(ensembles, volume, gpu, settings, fold, i)
        predictions.append({**save_mask(path, patient.id, mask, meta), **nested_counts})
        save_prediction_progress(path, signature, hashes, predictions)
        if full or i % 10 == 0 or i == len(patients):
            print(f'Wang fold {fold}: {i}/{len(patients)} native WT predictions', flush=True)
    write_prediction_seal(path,spec,signature,hashes,predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit','predict','assess'))
    parser.add_argument('--root',type=Path,default=RUNTIME)
    parser.add_argument('--profile', choices=('paper-schedule', 'figure2-sampled', 'short-training'), default='paper-schedule')
    parser.add_argument('--endpoint',choices=('whole','cascade'),default='whole')
    parser.add_argument('--fold',type=int,nargs='+',default=list(range(1,6)))
    parser.add_argument('--train-stage', choices=LABEL_SETS, help='Train only the selected tissue model')
    parser.add_argument('--train-view', choices=VIEWS, help='Train only the selected view')
    parser.add_argument('--until-update', type=int, help='Pause after this update with a resumable state')
    args = parser.parse_args()
    folds,cases = cohort()
    target = args.root/'runs'/f'wang-{args.profile}-{args.endpoint}'
    short = args.profile == 'short-training'
    sampled = args.profile == 'figure2-sampled'
    stages = list(LABEL_SETS) if args.endpoint == 'cascade' else ['whole']
    if ((args.train_stage or args.train_view or args.until_update is not None) and (short or sampled or args.stage != 'fit')
            or args.train_stage and args.train_stage not in stages
            or args.until_update is not None and (not 1 <= args.until_update <= 30000 or not args.train_stage or not args.train_view)):
        parser.error('Pausing training requires a paper-schedule fit and a selected stage and view within the endpoint.')
    settings = {'profile':args.profile,'updates':120 if short else 360 if sampled else 30000,'batch':5,
                'patch_depth':19,'patch_sides':SIDES, 'available_stages':stages,
                'tta_rounds':0 if short or sampled else 20,'training_augmentation':not short,'views':list(VIEWS),
                'threshold':.5,'CRF':False,'upstream_network':UPSTREAM,'mixed_precision':'BF16 CUDA, float32 Dice',
                'endpoint':'Whole-tumor WNet output with anatomical nesting in the optional full cascade'}
    if not short:
        settings.update(architecture='journal-figure-2', branch_channels=[2, 2, 2], upsampling='in-plane linear',
                        author_code_comparison='https://github.com/taigw/brats18/tree/a7d7b15915410b4c4a25ef627effee2fd08be226')
    if not short and not sampled:
        settings.update(checkpoint_updates=600)
    signature = plan(target,'Wang anisotropic cascaded CNN',SOURCE,settings,folds)
    if args.stage == 'assess':
        assess_run(target,folds,cases,args.fold)
        return
    gpu = device()
    for f in args.fold:
        if args.stage == 'fit':
            train(folds[f-1], [args.train_stage] if args.train_stage else stages, args.root, target, cases, settings,
                  signature, gpu, [args.train_view] if args.train_view else VIEWS, args.until_update)
        else:
            predict(folds[f-1],stages,args.root,target,cases,settings,signature,gpu)


if __name__ == '__main__':
    main()
