"""Versioned representative surface ROIs and conservative per-instance alignment."""
import hashlib
from pathlib import Path
import tomllib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_fill_holes

from .data import FILENAME, load_product
from .output import png, write_json
from .types import Capture, Product, VIEWS


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def product_input(root, source_id):
    root=Path(root).resolve()
    parts=source_id.split('/')
    if len(parts)!=4:
        raise ValueError('Expected item/OK/Sserial/timestamp')
    item,status,serial,stamp=parts
    if item in ('.','..') or status!='OK' or not serial.startswith('S') or not serial[1:].isdigit():
        raise ValueError('Expected a normal product source ID')
    found={}
    for base in (root/item/'OK',root/item/item/'OK'):
        if not base.is_dir(): continue
        for folder in base.iterdir():
            if not folder.is_dir() or not folder.name.startswith('S') or not folder.name[1:].isdigit(): continue
            if int(folder.name[1:])!=int(serial[1:]): continue
            for path in folder.iterdir():
                match=FILENAME.fullmatch(path.name)
                if match is None: continue
                actual_item,number,kind,code,view,timestamp=match.groups()
                if (actual_item!=item or int(number)!=int(serial[1:]) or kind!='OK' or code or timestamp!=stamp): continue
                if root not in path.resolve().parents:
                    raise ValueError('Source image escapes the declared dataset root')
                if view in found: raise ValueError('Duplicate capture in the requested source set')
                found[view]=Capture(view,path,None)
    if set(found)!=set(VIEWS):
        raise ValueError(f'Complete normal C1–C5 product not found: {source_id}')
    product=Product(item,f'{int(serial[1:]):04d}','OK',stamp,tuple(found[v] for v in VIEWS))
    return product, load_product(product, {})[0]


def read_mask(path, hw):
    with Image.open(path) as raster:
        mask = np.asarray(raster.convert('L'))
    if mask.shape != tuple(hw) or not set(np.unique(mask)).issubset({0, 255}):
        raise ValueError(f'ROI must be original-resolution binary 0/255: {path}')
    return mask > 0


def overlay(image, mask, excluded=None, title=''):
    out = image.copy()
    out[mask] = (0.75 * out[mask] + 0.25 * np.array([0, 255, 70])).astype(np.uint8)
    for raster, color in ((mask, (0, 255, 0)),
                          (~mask if excluded is None else excluded, (255, 40, 40))):
        contours, _ = cv2.findContours(raster.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 2)
    cv2.putText(out, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 90, 0), 2)
    return out


def image_grid(rows, title, tile=256):
    sheet=Image.new('RGB',(tile*5,42+len(rows)*(tile+28)),'#eeeeee')
    draw=ImageDraw.Draw(sheet)
    path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font=ImageFont.truetype(str(path),14) if path.exists() else ImageFont.load_default()
    draw.text((8,8),title,fill='black',font=font)
    for j,(label,images) in enumerate(rows):
        top=42+j*(tile+28)
        for i,image in enumerate(images):
            draw.text((i*tile+4,top),f'C{i+1} {label}',fill='black',font=font)
            sheet.paste(Image.fromarray(image).resize((tile,tile)),(i*tile,top+24))
    return sheet


def align_roi(reference, target, roi, excluded, *, min_matches=12, max_median=3., max_p90=6.):
    """SIFT/homography from a planar representative region; held-out error gates acceptance."""
    cv2.setRNGSeed(42)
    detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=.01, edgeThreshold=20)
    first, d1 = detector.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY),
                                         roi.astype(np.uint8) * 255)
    second, d2 = detector.detectAndCompute(cv2.cvtColor(target, cv2.COLOR_RGB2GRAY), None)
    failure = {'status': 'review_required', 'method': 'sift_homography_holdout_v2', 'matches': 0,
               'sift_contrast_threshold': .01, 'ratio_threshold': .7}
    if d1 is None or d2 is None or len(d2) < 2:
        return None, None, {**failure, 'reason': 'insufficient_descriptors'}
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    matches = [a for a, b in pairs if a.distance < .7 * b.distance]
    # One target feature must not count as many independent correspondences.
    matches = sorted(matches, key=lambda m: m.distance)
    unique = {}
    for match in matches:
        unique.setdefault(match.trainIdx, match)
    matches = list(unique.values())
    failure['matches'] = len(matches)
    if len(matches) < 2 * min_matches:
        return None, None, {**failure, 'reason': 'insufficient_matches'}
    xy1 = np.float64([first[m.queryIdx].pt for m in matches])
    xy2 = np.float64([second[m.trainIdx].pt for m in matches])
    order = np.random.default_rng(42).permutation(len(matches))
    train, test = order[:len(order) * 2 // 3], order[len(order) * 2 // 3:]
    matrix, inliers = cv2.findHomography(xy1[train], xy2[train], cv2.RANSAC, 3.)
    if matrix is None or inliers.sum() < min_matches or not np.isfinite(matrix).all():
        return None, None, {**failure, 'reason': 'homography_failed'}
    mapped = cv2.perspectiveTransform(xy1[test, None], matrix)[:, 0]
    errors = np.linalg.norm(mapped - xy2[test], axis=1)
    metrics = {**failure, 'inliers': int(inliers.sum()), 'heldout_matches': len(test),
               'median_px': float(np.median(errors)), 'p90_px': float(np.percentile(errors, 90)),
               'original_to_target': matrix.tolist()}
    corners = cv2.perspectiveTransform(np.float64([[[0, 0]], [[reference.shape[1]-1, 0]],
                                                 [[reference.shape[1]-1, reference.shape[0]-1]],
                                                 [[0, reference.shape[0]-1]]]), matrix)[:, 0]
    area_ratio = abs(cv2.contourArea(corners.astype(np.float32))) / (target.shape[0]*target.shape[1])
    if (len(test) < min_matches or metrics['median_px'] > max_median or metrics['p90_px'] > max_p90
            or not .5 < area_ratio < 2 or not cv2.isContourConvex(corners.astype(np.float32))):
        return None, None, {**metrics, 'reason': 'alignment_threshold_failed'}
    height, width = target.shape[:2]
    warped = cv2.warpPerspective(roi.astype(np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST) > 0
    forbidden = cv2.warpPerspective(excluded.astype(np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST) > 0
    warped &= ~forbidden
    if not warped.any():
        return None, None, {**metrics, 'reason': 'empty_aligned_roi'}
    return warped, forbidden, {**metrics, 'status': 'valid', 'reason': None}


def silhouette_candidate(reference, target, roi, excluded):
    """Low-texture fallback for ROI transfer only; never a 3D registration substitute."""
    def segment(image):
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        background=np.median(np.r_[gray[0],gray[-1],gray[:,0],gray[:,-1]])
        flag=cv2.THRESH_BINARY if background<127 else cv2.THRESH_BINARY_INV
        _,binary=cv2.threshold(gray,0,255,flag+cv2.THRESH_OTSU)
        count,labels,stats,_=cv2.connectedComponentsWithStats(binary)
        if count<2: raise ValueError('No silhouette')
        component=labels==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        filled=binary_fill_holes(component)
        y,x=np.nonzero(filled)
        return component,filled,(x.min(),y.min(),x.max()+1,y.max()+1)
    try:
        _,first,b1=segment(reference)
        component,second,b2=segment(target)
    except ValueError:
        return None,None,{'status':'review_required','reason':'silhouette_missing'}
    sx,sy=(b2[2]-b2[0])/(b1[2]-b1[0]),(b2[3]-b2[1])/(b1[3]-b1[1])
    matrix=np.float64([[sx,0,b2[0]-sx*b1[0]],[0,sy,b2[1]-sy*b1[1]]])
    size=(target.shape[1],target.shape[0])
    def warp(mask): return cv2.warpAffine(mask.astype(np.uint8),matrix,size,flags=cv2.INTER_NEAREST)>0
    moved=warp(first)
    iou=float((moved&second).sum()/max(1,(moved|second).sum()))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    edge1=moved&~cv2.erode(moved.astype(np.uint8),kernel).astype(bool)
    edge2=second&~cv2.erode(second.astype(np.uint8),kernel).astype(bool)
    from scipy.ndimage import distance_transform_edt
    distances=np.r_[distance_transform_edt(~edge1)[edge2],distance_transform_edt(~edge2)[edge1]]
    p90=float(np.percentile(distances,90))
    info={'status':'review_required','method':'silhouette_bbox_affine_candidate',
          'reason':'silhouette_needs_surface_review','silhouette_iou':iou,
          'boundary_p90_px':p90,'original_to_target':matrix.tolist(),
          'not_physical_surface_registration':True}
    if not (.85<sx<1.15 and .85<sy<1.15 and iou>=.97 and p90<=6):
        return None,None,{**info,'reason':'silhouette_threshold_failed'}
    holes=second&~component
    forbidden=warp(excluded)|~second|cv2.dilate(holes.astype(np.uint8),np.ones((15,15),np.uint8)).astype(bool)
    before=warp(roi)
    mask=before&~forbidden
    loss=1-float(mask.sum()/max(1,before.sum()))
    info['roi_clip_loss_fraction']=loss
    if loss>.1 or not mask.any():
        return None,None,{**info,'reason':'silhouette_roi_loss'}
    return mask,forbidden,info


class ROIRegistry:
    def __init__(self, config, data_root):
        self.path, self.root = Path(config).resolve(), Path(data_root).resolve()
        with self.path.open('rb') as stream:
            config = tomllib.load(stream)
        self.entries = {}
        self.reviews = {(r['source_id'],r['view']):r for r in config.get('alignment_review',[])}
        for entry in config['roi']:
            key = (entry['item'], entry['view'])
            if key in self.entries:
                raise ValueError(f'Duplicate representative ROI: {key}')
            self.entries[key] = entry

    def apply(self, product, images):
        masks, exclusions, records = [], [], []
        for capture, image in zip(product.captures, images, strict=True):
            entry = self.entries.get((product.item, capture.view))
            record = {'view': capture.view, 'status': 'review_required',
                      'source_id': product.source_id, 'actual_change_check': 'not_run'}
            mask = forbidden = None
            if entry is None:
                record['reason'] = 'missing_representative_roi'
            else:
                record.update(representative_id=entry['representative_id'], version=entry['version'],
                              representative_image=entry['image'], mask=entry['mask'],
                              mask_sha256=file_sha(self.path.parent / entry['mask']))
                path = self.root / entry['image']
                if file_sha(path) != entry['image_sha256']:
                    raise ValueError(f'Representative image changed: {path}')
                with Image.open(path) as raster:
                    reference = np.asarray(raster.convert('RGB'))
                hw = (entry['height'], entry['width'])
                if reference.shape[:2] != hw or not entry.get('reviewed', False):
                    record['reason'] = 'unreviewed_or_invalid_reference'
                else:
                    roi = read_mask(self.path.parent / entry['mask'], hw)
                    excluded = read_mask(self.path.parent / entry['excluded_mask'], hw)
                    if not roi.any() or (roi & excluded).any():
                        raise ValueError('Representative ROI is empty or overlaps exclusions')
                    if product.source_id == entry['representative_id']:
                        if image.shape != reference.shape or not np.array_equal(image, reference):
                            raise ValueError('Representative ID does not match the actual raster')
                        mask, forbidden = roi, excluded
                        record.update(status='valid', method='representative_self', reason=None)
                    else:
                        mask, forbidden, metrics = align_roi(reference, image, roi, excluded)
                        record.update(metrics)
                        if mask is None:
                            record['feature_alignment']=metrics
                            for key in ('median_px','p90_px','original_to_target','inliers','heldout_matches'):
                                record.pop(key,None)
                            mask,forbidden,metrics=silhouette_candidate(reference,image,roi,excluded)
                            record['feature_alignment_reason']=record.get('reason')
                            record.update(metrics)
                            review=self.reviews.get((product.source_id,capture.view))
                            if mask is not None:
                                digest=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
                                record['candidate_mask_pixels_sha256']=digest
                                if (review and review['image_sha256']==file_sha(capture.image)
                                        and review['mask_pixels_sha256']==digest
                                        and review['representative_mask_sha256']==record['mask_sha256']
                                        and review.get('reviewer') and review.get('rationale')):
                                    record.update(status='valid',reason=None,alignment_review=review)
            if mask is None:
                mask = np.zeros(image.shape[:2], bool)
                forbidden = np.zeros_like(mask)
            masks.append(mask)
            exclusions.append(forbidden)
            record.update(width=image.shape[1], height=image.shape[0], roi_pixels=int(mask.sum()),
                          excluded_pixels=int(forbidden.sum()))
            records.append(record)
        return masks, exclusions, records


def run_roi(args):
    if args.data_root is None:
        raise ValueError('Provide --data-root or REALIAD_DATA_ROOT')
    output = args.output.resolve()
    if output.exists() or args.data_root.resolve() in (output, *output.parents):
        raise ValueError('Use a new output directory outside original data')
    product, images = product_input(args.data_root, args.source_id)
    masks, excluded, records = ROIRegistry(args.roi_config, args.data_root).apply(product, images)
    output.mkdir(parents=True)
    for capture, image, mask, exclusion, record in zip(product.captures, images, masks, excluded, records, strict=True):
        png(output/capture.view/'roi.png', mask.astype(np.uint8)*255)
        png(output/capture.view/'excluded.png', exclusion.astype(np.uint8)*255)
        png(output/capture.view/'overlay.png', overlay(image, mask, exclusion, f'{capture.view} {record["method"] if "method" in record else "review"}'))
    report = {'source_id': product.source_id, 'config': str(args.roi_config.resolve()),
              'stage': 'roi_alignment_only', 'actual_change_check': 'not_run', 'views': records,
              'valid': all(r['status']=='valid' for r in records), 'output': str(output)}
    write_json(output/'roi.json', report)
    image_grid([('green=ROI red=excluded',[overlay(image,mask,exclusion)
        for image,mask,exclusion in zip(images,masks,excluded,strict=True)])],product.source_id).save(output/'comparison.jpg',quality=92)
    return report
