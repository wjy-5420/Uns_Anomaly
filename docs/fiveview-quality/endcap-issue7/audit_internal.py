"""Evaluate the independently reviewed internal-feature references."""
import csv
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch

from run import HERE, OUT, REF, VIEWS, VGGTGeometry, inputs, score, transfer


def references():
    with (HERE / 'internal-view-reference.csv').open(newline='') as handle:
        records = list(csv.DictReader(handle))
    result = {}
    for row in records:
        point = None
        if row['approx_x'] and row['approx_y']:
            point = np.array([float(row['approx_x']), float(row['approx_y'])])
        key = row['sample'], int(row['view'][1:]) - 1, row['feature']
        result[key] = row['visibility'], point
    return result


def compare(model_status, projected, expected_status, expected_point):
    if expected_status == 'undetermined':
        return 'reference_unknown', None
    if expected_status == 'occluded':
        if model_status == 'predicted_occlusion':
            return 'occlusion_agrees', None
        if model_status == 'supported':
            return 'false_visible', None
        return model_status, None
    if model_status != 'supported':
        return model_status, None
    if expected_point is None:
        return 'visible_unlocalized', None
    error, result = score(projected, model_status, expected_point)
    return result, error


def audit(model, sample, annotations, reference, writer):
    images, _ = inputs(sample, annotations)
    edges = {}
    for a, b in combinations(VIEWS, 2):
        ca, cb = model.infer([images[a], images[b]])
        edges[a, b], edges[b, a] = (ca, cb), (cb, ca)
        print(f'{sample} C{a+1}-C{b+1}', flush=True)

    features = sorted({feature for product, _, feature in reference if product == sample})
    for method, orders in (('pairwise', permutations(VIEWS, 2)),
                           ('cycle', permutations(VIEWS, 3))):
        for order in orders:
            path = order if method == 'pairwise' else (*order, order[0])
            route = '-'.join(f'C{index+1}' for index in path)
            for feature in features:
                start_status, coordinate = reference[sample, path[0], feature]
                for hop, (a, b) in enumerate(zip(path, path[1:]), 1):
                    expected, point = reference[sample, b, feature]
                    if coordinate is None or (hop == 1 and start_status != 'visible'):
                        writer.writerow((sample, method, route, feature, hop, expected,
                                         'no_source_coordinate', 'not_evaluated', None))
                        break
                    coordinate, status = transfer(edges[a, b], coordinate)
                    result, error = compare(status, coordinate, expected, point)
                    writer.writerow((sample, method, route, feature, hop, expected,
                                     status, result, error))
                    # Depth transfer requires a supported pixel on the next image.
                    if status != 'supported':
                        break


def main():
    torch.set_num_threads(4)
    model = VGGTGeometry(Path('third_party/vggt'), Path('weights/vggt-model.pt'), 224)
    reference = references()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'internal-depth-results.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(('sample', 'method', 'route', 'feature', 'hop', 'reference_visibility',
                         'model_status', 'comparison', 'error_px'))
        for sample, annotations in REF['samples'].items():
            audit(model, sample, annotations, reference, writer)
            handle.flush()


if __name__ == '__main__':
    main()
