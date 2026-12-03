"""Checkpoint a Real-IAD registration in separate MASt3R and VGGT processes."""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from fiveview.diagnostics import model_identity, save_diagnostic, validate_cameras
from fiveview.geometry import registration_metrics
from fiveview.models import MASt3RMatching, VGGTGeometry
from fiveview.output import write_json
from fiveview.roi import file_sha, product_input
from fiveview.types import Correspondence, VIEWS


def run(args):
    torch.set_num_threads(4)
    product, images = product_input(args.data, args.source_id)
    records = [
        {'view': c.view, 'image': str(c.image.resolve()), 'image_sha256': file_sha(c.image),
         'height': image.shape[0], 'width': image.shape[1]}
        for c, image in zip(product.captures, images, strict=True)
    ]
    output = args.output.resolve()
    if args.data.resolve() in (output, *output.parents):
        raise ValueError('Geometry output must be outside the source data')
    output.mkdir(parents=True, exist_ok=True)
    a = VIEWS.index(args.anchor)
    root = args.models
    mast_source, mast_weights = root/'third_party/mast3r', root/'weights/mast3r'
    vg_source, vg_weights = root/'third_party/vggt', root/'weights/vggt/model.pt'
    identity = {'source_id': product.source_id, 'views': list(VIEWS), 'inputs': records,
                'anchor_view': args.anchor, 'model': model_identity(mast_source, mast_weights),
                'size': 512}
    identity_file = output/'matching.json'
    if identity_file.exists():
        checkpoint = json.loads(identity_file.read_text())
        if checkpoint['identity'] != identity:
            raise ValueError('Matching checkpoint inputs or weights changed')
    else:
        checkpoint = {'identity': identity, 'pairs': {}}
    if args.phase == 'match':
        matcher = None
        for i, view in enumerate(VIEWS):
            if i == a:
                continue
            path = output/f'{view}-matches.npz'
            if view in checkpoint['pairs']:
                if file_sha(path) != checkpoint['pairs'][view]['sha256']:
                    raise ValueError('Matching artifact changed')
                continue
            if matcher is None:
                matcher = MASt3RMatching(mast_source, mast_weights, 512)
            start = monotonic()
            m = matcher.match(images[a], images[i])
            np.savez_compressed(path, first_xy=m.first_xy, second_xy=m.second_xy)
            checkpoint['pairs'][view] = {'seconds': monotonic()-start, 'sha256': file_sha(path),
                                        'preprocessing': matcher.last_preprocessing}
            write_json(identity_file, checkpoint)
        return

    destination = output/'register'
    vg_id = model_identity(vg_source, vg_weights)
    if destination.exists():
        cached = json.loads((destination/'probe.json').read_text())
        if (cached['inputs'] != records or cached['models']['vggt'] != vg_id
                or cached['matching_manifest_sha256'] != file_sha(identity_file)):
            raise ValueError('Saved VGGT registration provenance changed')
        return
    pairs = []
    for view in VIEWS:
        if view == args.anchor:
            continue
        path = output/f'{view}-matches.npz'
        record = checkpoint['pairs'][view]
        if file_sha(path) != record['sha256']:
            raise ValueError('Matching artifact failed verification')
        with np.load(path, allow_pickle=False) as array:
            pairs.append((view, Correspondence(array['first_xy'], array['second_xy']), record['preprocessing']))
    start = monotonic()
    cameras = VGGTGeometry(vg_source, vg_weights, 224).infer(images)
    validate_cameras(cameras, images)
    results = {view: registration_metrics(cameras[a], cameras[VIEWS.index(view)], m) for view, m, _ in pairs}
    report = {'mode': 'recovered_registration', 'source_id': product.source_id,
              'anchor_view': args.anchor, 'views': list(VIEWS), 'inputs': records, 'results': results,
              'geometry_inference_seconds': monotonic()-start,
              'matching_manifest_sha256': file_sha(identity_file),
              'models': {'vggt': vg_id, 'mast3r': identity['model']}}
    save_diagnostic(destination, report, cameras=cameras, pairs=pairs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('match','geometry'))
    for name in ('data','models','output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    cli.add_argument('--source-id', required=True)
    cli.add_argument('--anchor', choices=VIEWS, default='C2')
    run(cli.parse_args())
