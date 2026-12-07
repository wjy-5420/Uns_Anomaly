"""CPU-only validation and provenance for single-view preparation jobs."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from .anomalyany_cpu import validate_edit_input
from .data import FILENAME, RESOLVED_CODES
from .roi import file_sha
from .types import VIEWS

SCHEMA = 'r12.job.v1'
EXPLORATORY = 'UNFILTERED_EXPLORATORY'
VISIBILITY = 'UNVERIFIED_SINGLE_VIEW_CANDIDATE'
READY = 'PLACEMENT_PRECHECK_PASSED'
CONFIG = {'device': 'cpu', 'size': 128, 'crop_size': 256, 'steps': 8,
          'edit_fraction': 0.5, 'iterations': 1, 'prompt_status': 'UNVERIFIED'}
ORIGINAL = {'variant': 'original', 'angle': 0, 'scale': 1, 'dx': 0, 'dy': 0}
MAX_PLACEMENT_OFFSET = 64


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inside(root, relative):
    require(isinstance(relative, str) and not Path(relative).is_absolute(), 'INVALID_PATH')
    resolved = (root / relative).resolve()
    require(root in resolved.parents, 'PATH_OUTSIDE_ROOT')
    return resolved


def capture_key(path):
    p = Path(path)
    match = FILENAME.fullmatch(p.with_suffix('.jpg').name)
    require(match is not None, 'INVALID_CAPTURE_FILENAME')
    item, serial, status, code, view, stamp = match.groups()
    code = code or 'OK'
    parts = p.parts[1:] if p.parts[:2] == (item, item) else p.parts
    folder = parts[-2]
    require(folder.startswith('S') and folder[1:].isdigit()
            and int(folder[1:]) == int(serial), 'INVALID_CAPTURE_PATH')
    expected = (item, status) if code == 'OK' else (item, status, code)
    resolved = (len(parts) == 5 and parts[:2] == (item, status)
                and (item, serial, stamp, parts[2], code) in RESOLVED_CODES)
    require(parts[:-2] == expected or resolved, 'INVALID_CAPTURE_PATH')
    return '/'.join((item, status, code, f'S{int(serial):04d}', stamp)), view


def rgb(path):
    with Image.open(path) as image:
        require(image.format == 'JPEG' and image.mode == 'RGB', 'INVALID_NORMAL_IMAGE_FORMAT')
        return np.array(image)


def read_mask(path, *, source=False):
    with Image.open(path) as image:
        require(image.format == 'PNG', 'INVALID_MASK_FORMAT')
        raw = np.asarray(image)
        if source and raw.ndim == 3:
            require(raw.shape[2] in (3, 4) and np.all(raw[:, :, :3] == raw[:, :, :1]),
                    'SOURCE_MASK_CHANNELS')
            raw = raw[:, :, 0]
        require(raw.ndim == 2, 'INVALID_MASK_CHANNELS')
        if not source:
            require(image.mode == 'L' and not ((raw != 0) & (raw != 255)).any(),
                    'NON_BINARY_GUIDANCE')
        mask = raw > 0
        require(mask.any(), 'EMPTY_SOURCE_MASK' if source else 'EMPTY_MASK')
        return mask


def foreground(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([side.reshape(-1, 3) for side in
                             (lab[:16], lab[-16:], lab[:, :16], lab[:, -16:])])
    background = np.median(border, axis=0)
    spread = np.linalg.norm(border - background, axis=1)
    threshold = max(15, float(np.percentile(spread, 95)) + 5)
    distance = cv2.absdiff(lab, (*map(float, background), 0.))
    squared = cv2.transform(cv2.multiply(distance, distance), np.ones((1, 3), dtype=np.float32))
    candidate = (cv2.sqrt(squared) > threshold).astype(np.uint8)
    closed = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return cv2.erode(closed, np.ones((9, 9), np.uint8)).astype(bool)


def bounds(mask):
    y, x = np.nonzero(mask)
    require(x.size, 'EMPTY_MASK')
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def crop_for(mask):
    x0, y0, x1, y1 = bounds(mask)
    h, w = mask.shape
    size = CONFIG['crop_size']
    require(max(x1 - x0, y1 - y0) <= size <= min(w, h), 'CROP_SIZE')
    cx = int(np.clip(round((x0 + x1 - 1) / 2), size // 2, w - size // 2))
    cy = int(np.clip(round((y0 + y1 - 1) / 2), size // 2, h - size // 2))
    return [cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2]


def relative_shape(mask):
    x0, y0, x1, y1 = bounds(mask)
    return mask[y0:y1, x0:x1]


def translate(mask, dx, dy):
    if dx == dy == 0:
        return mask
    x0, y0, x1, y1 = bounds(mask)
    h, w = mask.shape
    require(0 <= x0 + dx < x1 + dx <= w and 0 <= y0 + dy < y1 + dy <= h,
            'MASK_CLIPPED_IMAGE')
    shifted = np.zeros_like(mask)
    shifted[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = mask[y0:y1, x0:x1]
    return shifted


def transform(mask, recipe):
    if all(recipe[k] == ORIGINAL[k] for k in ('angle', 'scale', 'dx', 'dy')):
        return mask
    y, x = np.where(mask)
    matrix = cv2.getRotationMatrix2D((float(x.mean()), float(y.mean())),
                                     recipe['angle'], recipe['scale'])
    matrix[:, 2] += [recipe['dx'], recipe['dy']]
    h, w = mask.shape
    # Check the transformed source pixel support independently, then reproduce
    # the original raster coordinates. Padding changes near-tie OpenCV rounding.
    support = np.array([[x.min() - .5, y.min() - .5], [x.min() - .5, y.max() + .5],
                        [x.max() + .5, y.min() - .5], [x.max() + .5, y.max() + .5]])
    projected = support @ matrix[:, :2].T + matrix[:, 2]
    require((projected.min(axis=0) >= -.5).all() and
            (projected.max(axis=0) <= np.array([w - .5, h - .5])).all(), 'MASK_CLIPPED_IMAGE')
    return cv2.warpAffine(mask.astype(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST) > 0


def mask_digest(mask):
    sha = hashlib.sha256(str(mask.shape).encode())
    sha.update(np.packbits(mask))
    return sha.hexdigest()


class SplitIndex:
    """Accept explicit official image assignments; screen serials conservatively."""
    def __init__(self, path=None):
        self.images = {}
        self.leaks = set()
        self.sha256 = None
        self.provenance = None
        if path is None:
            return
        self.sha256 = file_sha(path)
        def unique_object(pairs):
            obj = dict(pairs)
            require(len(obj) == len(pairs), 'DUPLICATE_SPLIT_ENTRY')
            return obj

        record = json.loads(path.read_text(), object_pairs_hook=unique_object)
        require(record.get('authority') == 'OFFICIAL_REAL_IAD'
                and bool(record.get('provenance')) and bool(record.get('images')),
                'UNVERIFIED_SPLIT_MANIFEST')
        self.provenance = record['provenance']
        groups = defaultdict(set)
        for image, split in record['images'].items():
            require(split in {'train', 'validation', 'test'}, 'INVALID_SPLIT')
            key, _ = capture_key(image)
            self.images[image] = split
            groups[self.group(key)].add(split)
        self.leaks = {key for key, splits in groups.items() if len(splits) > 1}

    @staticmethod
    def group(key):
        item, _, _, serial, _ = key.split('/')
        return item, serial

    def status(self, source, normals):
        if self.sha256 is None:
            return EXPLORATORY
        paths = [str(Path(source).with_suffix('.jpg')), *normals.values()]
        if any(self.group(capture_key(path)[0]) in self.leaks for path in paths):
            return 'SPLIT_LEAK_BLOCKED'
        if all(self.images.get(path) == 'train' for path in paths):
            return 'TRAIN_SOURCES_CONFIRMED'
        return 'NON_TRAIN_OR_UNKNOWN'


class Validator:
    def __init__(self, dataset, normals, split=None):
        self.dataset = dataset.resolve()
        self.normals = normals
        self.split = split or SplitIndex()
        self.sha = lru_cache(maxsize=16000)(file_sha)
        self.normal_target = lru_cache(maxsize=12)(self.normal_target)
        self.normal_info = lru_cache(maxsize=16000)(self.normal_info)
        self.source_mask = lru_cache(maxsize=12)(self.source_mask)
        self.foreground_bits = lru_cache(maxsize=3072)(self.foreground_bits)

    def normal_target(self, path):
        image = rgb(path)
        return image, foreground(image)

    def foreground_bits(self, path):
        _, mask = self.normal_target(path)
        return mask.shape, np.packbits(mask, bitorder='little')

    def normal_info(self, path):
        with Image.open(path) as image:
            require(image.format == 'JPEG' and image.mode == 'RGB', 'INVALID_NORMAL_IMAGE_FORMAT')
            return image.size

    def source_mask(self, path):
        return read_mask(path, source=True)

    def validate(self, job, mask=None):
        require(job['schema_version'] == SCHEMA and job['generation_config'] == CONFIG
                and job['visibility_status'] == VISIBILITY, 'INCOMPATIBLE_JOB_CONTRACT')
        require(re.fullmatch(r'[0-9a-f]{24}', job['job_id']) is not None
                and job['evidence_level'] in {'A', 'B', 'C'} and type(job['seed']) is int,
                'INVALID_JOB_ID_EVIDENCE_OR_SEED')
        category, view, code = (job[k] for k in ('category', 'target_view', 'defect_type'))
        source = job['source_ng_mask']
        source_key, source_view = capture_key(source)
        require(source_key.split('/')[:3] == [category, 'NG', code] and view == source_view,
                'SOURCE_CATEGORY_DEFECT_OR_VIEW_MISMATCH')
        source_path = inside(self.dataset, source)
        require(self.sha(source_path) == job['source_ng_mask_sha256'], 'SOURCE_HASH_MISMATCH')
        require(inside(self.dataset, str(Path(source).with_suffix('.jpg'))).is_file(),
                'SOURCE_IMAGE_MISSING')
        source_mask = self.source_mask(source_path)

        capture = job['normal_capture_id']
        paths = job['normal_images']
        require(set(paths) == set(VIEWS) and self.normals.get(capture) == paths
                and capture.split('/')[:3] == [category, 'OK', 'OK']
                and all(capture_key(path) == (capture, v) for v, path in paths.items()),
                'NORMAL_CAPTURE_MISMATCH')
        hashes = job['normal_image_hashes']
        require(set(hashes) == set(VIEWS), 'NORMAL_HASHES_MISSING')
        for v, relative in paths.items():
            path = inside(self.dataset, relative)
            require(self.sha(path) == hashes[v], f'NORMAL_HASH_MISMATCH:{v}')
            require(self.normal_info(path) == source_mask.shape[::-1],
                    f'NORMAL_RESOLUTION_MISMATCH:{v}')

        if mask is None:
            guide = Path(job['guidance_mask'])
            require(file_sha(guide) == job['guidance_mask_sha256'], 'GUIDANCE_HASH_MISMATCH')
            mask = read_mask(guide)
        require(mask.shape == source_mask.shape == (1024, 1024), 'MASK_RESOLUTION')
        require(mask.dtype == bool and mask.any(), 'EMPTY_MASK')
        require(int(mask.sum()) == job['mask_area'], 'MASK_AREA_MISMATCH')
        recipe = job['augmentation']
        require(abs(recipe['angle']) <= 10 and 0.9 <= recipe['scale'] <= 1.1
                and max(abs(recipe['dx']), abs(recipe['dy'])) <= 8
                and (recipe['angle'] == 0 or code == 'HS')
                and (recipe['scale'] == 1 or code in {'HS', 'ZW', 'QS'}),
                'AUGMENTATION_POLICY')
        base = source_mask
        if job.get('placement_base'):
            base_path = Path(job['placement_base'])
            require(file_sha(base_path) == job['placement_base_sha256'], 'PARENT_HASH_MISMATCH')
            base = read_mask(base_path)
            require(base.shape == source_mask.shape and np.array_equal(
                relative_shape(base), relative_shape(source_mask)), 'PARENT_SHAPE_MISMATCH')
            if 'placement_anchor' in job:
                y, x = np.nonzero(source_mask)
                anchor_x, anchor_y = job['placement_anchor']
                require(bounds(base)[:2] == (int(x.min()) + round(anchor_x - x.mean()),
                                             int(y.min()) + round(anchor_y - y.mean())),
                        'PARENT_LOCATION_MISMATCH')
        expected = transform(base, recipe)
        offset = job.get('placement_offset', [0, 0])
        require(len(offset) == 2 and all(type(x) is int for x in offset)
                and np.hypot(*offset) <= MAX_PLACEMENT_OFFSET, 'PLACEMENT_OFFSET_POLICY')
        expected = translate(expected, *offset)
        require(np.array_equal(mask, expected) and .75 <= mask.sum() / source_mask.sum() <= 1.25,
                'GUIDANCE_SHAPE_MISMATCH')
        x0, y0, x1, y1 = job['crop']
        h, w = mask.shape
        require(all(type(x) is int for x in job['crop']) and
                0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
                and x1 - x0 == y1 - y0 == CONFIG['crop_size'], 'INVALID_CROP')
        guide = mask[y0:y1, x0:x1]
        require(guide.sum() == mask.sum(), 'MASK_CLIPPED_CROP')
        image, fg = self.normal_target(inside(self.dataset, paths[view]))
        require(fg[mask].all(), 'APPROX_FOREGROUND_REJECTED')
        validate_edit_input(image[y0:y1, x0:x1], guide,
                            CONFIG['size'], CONFIG['steps'], CONFIG['edit_fraction'])
        digest = mask_digest(mask)
        require(job.get('guidance_pixel_sha256', digest) == digest, 'GUIDANCE_PIXEL_HASH_MISMATCH')
        return {**job, 'guidance_pixel_sha256': digest, 'normal_physical_product_id': None,
                'source_ng_capture_id': source_key, 'split_status': self.split.status(source, paths),
                'validation_status': READY}
