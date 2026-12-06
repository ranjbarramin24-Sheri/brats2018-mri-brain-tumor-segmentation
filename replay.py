"""Regenerate the archived model's 285 final binary masks from frozen MRI-only edits."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from evaluate import SHAPE, load, sha, verify_registry


def signature(mask):
    return hashlib.sha256(np.packbits(mask.ravel(), bitorder='little')).hexdigest()


def compose(protected, trim, add):
    """Apply sealed contour/object edits then fill closed cavities in each axial plane."""
    before = protected.copy(order='C')
    before.ravel()[trim] = False
    before.ravel()[add] = True
    after = before.copy(order='C')
    for z in np.flatnonzero(before.any(axis=(0, 1))):
        after[..., z] = ndi.binary_fill_holes(before[..., z])
    return before, after


def rebuild(packet):
    with np.load(packet, allow_pickle=False) as rec:
        base = np.unpackbits(rec['protected'], bitorder='little', count=int(np.prod(SHAPE))).reshape(SHAPE).astype(bool)
        trim = rec['trim_steps'].cumsum(dtype=np.int32)
        add = rec['add_steps'].cumsum(dtype=np.int32)
        affine = rec['affine']
        expected_before, expected_after = rec['binary_signatures']
        if signature(base) != rec['protected_binary_sha256'].item():
            raise ValueError(f'Protected input changed in {packet.name}.')
    before, after = compose(base, trim, add)
    if (signature(before), signature(after)) != (expected_before, expected_after):
        raise ValueError(f'Replayed masks do not match the two sealed states in {packet.name}.')
    return after, affine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, default=Path('replay'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    manifest_path = args.recipe / 'native-mask-export.json'
    manifest = load(manifest_path)
    rows = verify_registry(manifest)
    packet_hashes = load(args.recipe / 'packet-sha256.json')
    target_manifest = args.output / manifest_path.name
    if args.output.exists():
        parser.error('Choose a new output directory for the replay.')
    args.output.mkdir(parents=True)

    def restore(row):
        path = args.recipe / f'fold-{row["fold"]}' / f'{row["case"]}.npz'
        if sha(path) != packet_hashes[row['case']]:
            raise ValueError(f'The released MRI inputs changed for {row["case"]}.')
        mask, affine = rebuild(path)
        if signature(mask) != row['native_binary_sha256']:
            raise ValueError(f'Replayed output differs from the original native mask for {row["case"]}.')
        target = args.output / row['filepath']
        target.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), target)
        written = nib.load(target)
        if not (np.array_equal(written.affine, affine) and np.array_equal(np.asarray(written.dataobj), mask)):
            raise ValueError(f'Export failed native readback for {row["case"]}.')
        return dict(row, sha256=sha(target))

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        files = list(workers.map(restore, rows))
    target_manifest.write_text(json.dumps(dict(manifest, files=files), indent=2) + '\n', encoding='utf-8')
    print(f'Replayed {len(files)} binary masks with their original voxel signatures and affines.', flush=True)


if __name__ == '__main__':
    main()
