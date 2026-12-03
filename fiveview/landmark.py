"""Explicit, two-view landmark transfer in original raster coordinates."""
from contextlib import redirect_stdout
import json
import sys
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .diagnostics import model_identity, validate_cameras
from .geometry import backproject, reproject, valid_depth
from .models import MASt3RMatching, VGGTGeometry
from .output import png, write_json
from .registration import refine_pose, roi_matches, within
from .roi import ROIRegistry, file_sha, overlay, product_input
from .surface import generate_surface_views, load_registration
from .types import Camera, Correspondence, VIEWS


def rotation_affine(shape, turns):
    """Map original pixel centers to np.rot90 coordinates, including rectangles."""
    height, width = shape
    return np.array((
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, width-1], [0, 0, 1]],
        [[-1, 0, width-1], [0, -1, height-1], [0, 0, 1]],
        [[0, -1, height-1], [1, 0, 0], [0, 0, 1]],
    )[turns], dtype=float)


def original_camera(camera, affine, turns):
    return Camera(camera.extrinsic, np.linalg.solve(affine, camera.intrinsic),
                  np.rot90(camera.depth, -turns), np.rot90(camera.confidence, -turns))


def map_xy(matrix, points):
    return np.c_[points, np.ones(len(points))] @ matrix[:2].T


def percentile(values):
    return float(np.percentile(values, 90))


def check_local(source, target, matches, center, observed, radius, source_roi, target_roi):
    """Compare an annotated feature, MASt3R and independently predicted VGGT geometry."""
    empty = np.zeros_like(target_roi)
    selection = roi_matches(matches, source_roi, target_roi)
    near = np.linalg.norm(selection.first_xy-center, axis=1) <= 64
    first, second = selection.first_xy[near], selection.second_xy[near]
    report = {'observed_landmark_xy': observed.tolist(), 'matching_radius_px': 64,
              'local_matches': len(first), 'max_position_error_px': radius / 2,
              'depth_tolerance_fraction': .05, 'min_depth_confidence': 1.1}
    diagnostics = {'source_xy': first, 'observed_xy': second}
    def reject(reason):
        return empty, {**report, 'status': 'excluded', 'reason': reason}, diagnostics

    sx, sy = np.rint(first).astype(int).T
    cx, cy = np.rint(center).astype(int)
    sample_xy = np.vstack([center, first])
    source_z = np.r_[source.depth[cy, cx], source.depth[sy, sx]]
    reliable = valid_depth(source_z, np.r_[source.confidence[cy, cx], source.confidence[sy, sx]], 1.1)
    projected, z = reproject(target, backproject(source, sample_xy, source_z))
    good_center = bool(reliable[0] and z[0] > 0 and np.isfinite(projected[0]).all())
    report['projected_xy'] = projected[0].tolist() if good_center else None
    diagnostics['vggt_xy'] = projected[1:]
    if not good_center or not within(target_roi, projected[:1])[0] or not within(target_roi, observed[None])[0]:
        return reject('Center lacks reliable projection inside target ROI')
    dx, dy = np.rint(projected[0]).astype(int)
    reference_z = target.depth[dy, dx]
    center_depth_error = abs(z[0]-reference_z)/max(z[0],reference_z)
    center_error = float(np.linalg.norm(projected[0]-observed))
    report.update(vggt_center_to_feature_px=center_error,
                  vggt_center_depth_error_fraction=float(center_depth_error),
                  projected_center_depth=float(z[0]), observed_center_depth=float(reference_z))
    if len(first) < 12:
        return reject('Fewer than 12 surrounding ROI correspondences')
    offsets = first-center
    quadrants = np.bincount((offsets[:, 0]>=0)+2*(offsets[:, 1]>=0), minlength=4)
    report['quadrant_counts'] = quadrants.tolist()
    if min(quadrants) < 2:
        return reject('Correspondences do not surround the landmark')
    order = np.random.default_rng(42).permutation(len(first))
    train, heldout = order[::2], order[1::2]
    basis = np.c_[offsets, np.ones(len(first))]
    model, _, rank, _ = np.linalg.lstsq(basis[train], second[train], rcond=None)
    axes = np.linalg.svd(model[:2], compute_uv=False)
    affine_error = percentile(np.linalg.norm(basis[heldout] @ model-second[heldout], axis=1))
    affine_center = model[2]
    affine_center_error = float(np.linalg.norm(affine_center-observed))
    ox, oy = np.rint(second).astype(int).T
    target_z = target.depth[oy, ox]
    depth_ok = (reliable[1:] & valid_depth(target_z, target.confidence[oy, ox], 1.1)
                & (z[1:] > 0) & (np.abs(z[1:]-target_z) <= .05*np.maximum(z[1:],target_z)))
    reproj = np.linalg.norm(projected[1:]-second, axis=1)
    finite = np.isfinite(reproj) & reliable[1:] & (z[1:]>0)
    report.update(heldout_matches=len(heldout), affine_heldout_p90_px=affine_error,
                  affine_center_xy=affine_center.tolist(), affine_center_to_feature_px=affine_center_error,
                  affine_linear_xy=model[:2].T.tolist(), local_vggt_depth_support=float(depth_ok.mean()),
                  local_vggt_p90_px=percentile(reproj[finite]) if finite.any() else None,
                  local_vggt_median_px=float(np.median(reproj[finite])) if finite.any() else None,
                  reprojectable_matches=int(finite.sum()))
    allowed = radius / 2
    if rank != 3 or not (.4 <= min(axes) <= max(axes) <= 2.5) or np.linalg.det(model[:2]) <= 0:
        return reject('Local mapping is degenerate, reflected or excessively scaled')
    if center_error > allowed or affine_center_error > allowed or affine_error > allowed:
        return reject('Landmark error exceeds half the defect radius')
    if (not valid_depth(reference_z, target.confidence[dy, dx], 1.1) or center_depth_error > .05
            or depth_ok.mean() < .8 or finite.mean() < .8 or percentile(reproj[finite]) > allowed):
        return reject('Local VGGT depth or reprojection disagrees with the visible feature')
    y, x = np.indices(target_roi.shape)
    delta = np.stack((x-affine_center[0], y-affine_center[1]), axis=-1)
    approximate = ((delta @ np.linalg.inv(model[:2]))**2).sum(axis=-1) <= radius**2
    if not approximate.any() or (approximate & ~target_roi).any():
        return reject('Approximate mask crosses the target ROI')
    return approximate, {**report, 'status': 'visible', 'reason': None,
                         'mask_method': 'landmark_based_approximate_mask',
                         'center_xy': affine_center.tolist()}, diagnostics


def pair_models(args, original, target, turns, cameras, matches):
    affine = rotation_affine(target.shape[:2], turns)
    aligned = np.ascontiguousarray(np.rot90(target, turns))
    with redirect_stdout(sys.stderr):
        if args.vggt_source:
            geometry = VGGTGeometry(args.vggt_source, args.vggt_weights, 224)
            a, b = geometry.infer([original, aligned])
            cameras = a, original_camera(b, affine, turns)
            del geometry
        if args.mast3r_source:
            matcher = MASt3RMatching(args.mast3r_source, args.mast3r_weights, 512)
            rotated = matcher.match(original, aligned)
            matches = Correspondence(rotated.first_xy, map_xy(np.linalg.inv(affine), rotated.second_xy))
    return cameras, matches


def mark(image, point, color='yellow'):
    raster = Image.fromarray(image)
    if point is not None:
        x, y = point
        draw = ImageDraw.Draw(raster)
        draw.line((x-9,y,x+9,y),fill=color,width=2)
        draw.line((x,y-9,x,y+9),fill=color,width=2)
    return np.asarray(raster)


def changed_overlay(source, generated, mask, row, output):
    changes = np.any(source != generated, axis=2)
    y, x = np.nonzero(changes)
    point = np.asarray(row['center_xy'])
    row['changed_centroid_xy'] = [float(x.mean()), float(y.mean())]
    row['changed_centroid_distance_px'] = float(np.linalg.norm(np.array(row['changed_centroid_xy'])-point))
    png(output/row['view']/'changed-overlay.png', mark(overlay(generated, changes, ~mask), point))


def comparison(output, rows):
    completed = [row for row in rows if row['generation_status']=='real_inference_success']
    if not completed:
        return
    labels = ('Original', 'Landmark and ROI', 'Final mask', 'AnomalyAny', 'Changed pixels and landmark')
    names = ('source.png','landmark-overlay.png','projected-mask.png','generated.png','changed-overlay.png')
    sheet = Image.new('RGB',(5*240, len(completed)*280),'white')
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(completed):
        folder = output/row['view']
        for col, (name,label) in enumerate(zip(names,labels,strict=True)):
            with Image.open(folder/name) as src:
                image = src.convert('RGB').crop(tuple(row['region_xyxy']))
            sheet.paste(image.resize((240,240)), (col*240,index*280+30))
            draw.text((col*240+5,index*280+8),f'{row["view"]} {label}',fill='black')
    sheet.save(output/'comparison.jpg',quality=95)


def finish_landmark(args, images, rois, masks, report, output):
    if not report['input_hashes_verified']:
        report.update(status='blocked', blocked_reason='Registration lacks verified source image hashes')
        return
    if args.source is None or args.weights is None or args.clip_weights is None:
        raise ValueError('Provide the official AnomalyAny source and both sets of weights')
    identity = {'anomalyany':model_identity(args.source,args.weights),
                'clip_sha256':file_sha(args.clip_weights),'variant':args.variant,'defect_word':args.defect_word}
    if 'generation_model' in report and report['generation_model'] != identity:
        raise ValueError('Generation model or settings changed since the saved checkpoint')
    report['generation_model'] = identity
    try:
        generate_surface_views(args, images, rois, masks, report, output,
            after_edit=lambda source, generated, mask, row:
                changed_overlay(source, generated, mask, row, output))
    except Exception as error:
        report.update(status='blocked', error=f'{type(error).__name__}: {error}')
        for row in report['views']:
            if row['generation_status'] == 'running':
                row['generation_status'] = 'failed'
        write_json(output/'manifest.json', report)
        raise
    report.pop('error', None)
    report['status'] = ('two_view_landmark_demonstration' if report['generated_views'] == 2
                        else 'single_view_inference')
    comparison(output, report['views'])


def resume_landmark(args, output):
    from .surface import validate_surface_edit
    started = monotonic()
    if not args.generate:
        raise ValueError('Landmark resume requires --generate')
    report = json.loads((output/'manifest.json').read_text())
    identity = {key:getattr(args,key) for key in ('source_id','defect_id','defect_code',
                                                  'prompt','normal_prompt','seed','size','steps','edit_fraction')}
    identity.update(radius_px=args.radius,plan_sha256=file_sha(args.landmark_plan),
                    roi_config_sha256=file_sha(args.roi_config),
                    registration_sha256=file_sha(args.registration/'probe.json'))
    if not all(report.get(k)==v for k,v in identity.items()):
        raise ValueError('Saved landmark configuration changed')
    product, images = product_input(args.data_root,args.source_id)
    masks, rois = [], []
    completed = 0
    for capture,image,row in zip(product.captures,images,report['views'],strict=True):
        view = capture.view
        folder = output/view
        if row['view']!=view or row['image_sha256']!=file_sha(capture.image):
            raise ValueError('Saved view IDs or source hashes differ')
        for name, masks_list in (('roi',rois),('projected-mask',masks)):
            path = folder/f'{name}.png'
            if row['input_artifact_sha256'][name]!=file_sha(path):
                raise ValueError('Saved ROI or mask hash differs')
            with Image.open(path) as raster:
                masks_list.append(np.asarray(raster.convert('L'))>0)
        if row['generation_status']=='real_inference_success':
            path = folder/'generated.png'
            if file_sha(path)!=row['generated_sha256']:
                raise ValueError('Previously generated view hash differs')
            with Image.open(path) as raster:
                validate_surface_edit(image,np.asarray(raster.convert('RGB')),masks[-1],rois[-1])
            completed += 1
    report['generated_views'] = completed
    report['reused_generated_views'] = completed
    finish_landmark(args,images,rois,masks,report,output)
    report['timing']['resume_seconds'] = monotonic()-started
    write_json(output/'manifest.json',report)
    return report


def run_landmark(args):
    import torch

    if args.data_root is None or args.threads < 1:
        raise ValueError('A data root and positive thread count are required')
    if (args.size < 64 or args.size % 64 or args.steps < 2 or not 0 < args.edit_fraction <= 1
            or int(args.steps*args.edit_fraction)<1):
        raise ValueError('Select a multiple-of-64 inference size and a nonempty denoising schedule')
    if args.radius < 2:
        raise ValueError('Landmark radius must be at least two pixels')
    if args.pair_cache and args.vggt_source:
        raise ValueError('Use a verified pair cache or infer pair VGGT, not both')
    if args.projection_review:
        raise ValueError('Full-surface review is separate from landmark transfer')
    if bool(args.mast3r_source) != bool(args.mast3r_weights) or bool(args.vggt_source) != bool(args.vggt_weights):
        raise ValueError('Supply source and weights together for each pair model')
    run_started = monotonic()
    torch.set_num_threads(args.threads)
    output = args.output.resolve()
    if args.data_root.resolve() in (output, *output.parents):
        raise ValueError('Use an output directory outside original data')
    if getattr(args,'resume_landmark',False):
        return resume_landmark(args,output)
    if output.exists():
        raise ValueError('Use a new output directory or --resume-landmark')
    plan = json.loads(args.landmark_plan.read_text())
    product, images = product_input(args.data_root, args.source_id)
    image_hashes = {c.view: file_sha(c.image) for c in product.captures}
    if plan['source_id'] != product.source_id or plan['image_sha256'] != image_hashes:
        raise ValueError('Landmark annotations must match the exact source rasters')
    phase_started = monotonic()
    rois, exclusions, roi_records = ROIRegistry(args.roi_config, args.data_root).apply(product, images)
    roi_seconds = monotonic()-phase_started
    phase_started = monotonic()
    registration, cameras, pairs, verified = load_registration(args.registration, product, images)
    anchor = VIEWS.index(registration['anchor_view'])
    target = VIEWS.index(plan['target_view'])
    if plan['anchor_view'] != VIEWS[anchor] or target == anchor:
        raise ValueError('Landmark plan and registration anchors must agree; target must differ')
    center = np.asarray(plan['anchor_xy'], dtype=float)
    observed = np.asarray(plan['target_feature_xy'], dtype=float)
    for point in (center, observed):
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError('Landmarks must give finite original (x, y) coordinates')
    if not plan['feature_rationale'].strip():
        raise ValueError('Record identifying features and visibility evidence')
    y, x = np.indices(rois[anchor].shape)
    base = (x-center[0])**2+(y-center[1])**2 <= args.radius**2
    if (roi_records[anchor]['status'] != 'valid' or not within(rois[anchor], center[None])[0]
            or not base.any() or (base & ~rois[anchor]).any()):
        raise ValueError('Entire anchor mask must lie within a verified surface ROI')
    turns = plan.get('target_rotation_ccw_turns', 0)
    if turns not in range(4) or (turns and not args.mast3r_source):
        raise ValueError('Rotation must be 0 to 3 quarter turns and requires fresh MASt3R for nonzero turns')
    anchor_camera, target_camera = cameras[anchor], cameras[target]
    matches = pairs[VIEWS[target]][0]
    models = registration.get('models', {}).copy()
    if args.mast3r_source or args.vggt_source:
        (anchor_camera, target_camera), matches = pair_models(
            args, images[anchor], images[target], turns, (anchor_camera, target_camera), matches)
        if args.mast3r_source:
            models['landmark_mast3r'] = model_identity(args.mast3r_source, args.mast3r_weights)
        if args.vggt_source:
            models['landmark_vggt'] = model_identity(args.vggt_source, args.vggt_weights)
    pair_seconds = monotonic()-phase_started
    phase_started = monotonic()
    if args.pair_cache:
        cached = json.loads((args.pair_cache/'manifest.json').read_text())
        views = {row['view']:row['image_sha256'] for row in cached['views']}
        if (not cached['input_hashes_verified'] or views != image_hashes
                or cached['source_id'] != args.source_id
                or (cached['anchor_view'],cached['target_view']) != (VIEWS[anchor],VIEWS[target])
                or cached['target_rotation_ccw_turns'] != turns):
            raise ValueError('Pair cache does not match verified images, pair and rotation')
        loaded=[]
        for view in (VIEWS[anchor],VIEWS[target]):
            path=args.pair_cache/f'{view}-pair-camera.npz'
            expected=cached.get('pair_camera_sha256',{}).get(view)
            if expected and file_sha(path) != expected:
                raise ValueError('Cached pair camera checksum differs')
            with np.load(path,allow_pickle=False) as data:
                loaded.append(Camera(*(data[name] for name in ('extrinsic','intrinsic','depth','confidence'))))
        anchor_camera,target_camera=loaded
        models['landmark_vggt']=cached['models']['landmark_vggt']
    validate_cameras((anchor_camera, target_camera), (images[anchor], images[target]))
    pair_camera_inputs = (anchor_camera, target_camera)
    refinement = {'accepted': False, 'reason': 'not_requested'}
    if args.refine_pose:
        candidates = roi_matches(matches, rois[anchor], rois[target])
        outside = np.linalg.norm(candidates.first_xy - center, axis=1) > 64
        distant = Correspondence(candidates.first_xy[outside], candidates.second_xy[outside])
        if turns and (args.vggt_source or args.pair_cache):
            # OpenCV PnP requires conventional intrinsics. Fit in the model's
            # rotated raster, then restore original pixel coordinates for checks.
            affine = rotation_affine(images[target].shape[:2], turns)
            rotated = Camera(target_camera.extrinsic, affine @ target_camera.intrinsic,
                             np.rot90(target_camera.depth, turns), np.rot90(target_camera.confidence, turns))
            matched = Correspondence(distant.first_xy, map_xy(affine, distant.second_xy))
            fitted, refinement = refine_pose(anchor_camera, rotated, matched)
            target_camera = original_camera(fitted, affine, turns)
        else:
            target_camera, refinement = refine_pose(anchor_camera, target_camera, distant)
    proposed, local, points = check_local(
        anchor_camera, target_camera, matches, center, observed, args.radius, rois[anchor], rois[target])
    projection_seconds = monotonic()-phase_started
    local['pose_refinement_outside_64px'] = refinement
    if plan['same_visible_feature_confirmed'] is not True or roi_records[target]['status'] != 'valid':
        local['numeric_reason'] = local['reason']
        local.update(status='excluded', reason='Same visible feature or target ROI unconfirmed')
        proposed[:] = False
    masks = [np.zeros_like(roi) for roi in rois]
    masks[anchor], masks[target] = base, proposed
    output.mkdir(parents=True)
    np.savez_compressed(output/'local-matches.npz', **points)
    pair_hashes = {}
    if args.vggt_source or args.pair_cache:
        for view, camera in zip((VIEWS[anchor], VIEWS[target]), pair_camera_inputs, strict=True):
            np.savez_compressed(output/f'{view}-pair-camera.npz',
                                extrinsic=camera.extrinsic, intrinsic=camera.intrinsic,
                                depth=camera.depth, confidence=camera.confidence)
            pair_hashes[view] = file_sha(output/f'{view}-pair-camera.npz')

    report = dict(mode='landmark_based_partial_generation', source_id=product.source_id,
                  defect_id=args.defect_id, defect_code=args.defect_code, anchor_view=VIEWS[anchor],
                  anchor_xy=center.tolist(), target_view=VIEWS[target], radius_px=args.radius,
                  plan_sha256=file_sha(args.landmark_plan), registration_sha256=file_sha(args.registration/'probe.json'),
                  roi_config_sha256=file_sha(args.roi_config), input_hashes_verified=verified,
                  pair_camera_sha256=pair_hashes,
                  models=models, feature_rationale=plan['feature_rationale'], target_rotation_ccw_turns=turns,
                  prompt=args.prompt, normal_prompt=args.normal_prompt, seed=args.seed, size=args.size,
                  steps=args.steps, edit_fraction=args.edit_fraction, local_correspondences='local-matches.npz',
                  generated_views=0, views=[], status='evaluated',
                  timing={'roi_seconds':roi_seconds, 'pair_and_cache_seconds':pair_seconds,
                          'projection_seconds':projection_seconds})
    for i, view in enumerate(VIEWS):
        info = {'status': 'excluded', 'reason': 'Outside the explicitly selected landmark pair'}
        if i == anchor:
            info = {'status':'visible', 'reason':None, 'center_xy': center.tolist(), 'mask_method':'anchor_circle'}
        if i == target:
            info = local
        row = {**info, 'view':view, 'roi_status':roi_records[i]['status'],
               'image_sha256':image_hashes[view], 'final_mask_pixels':int(masks[i].sum()),
               'final_mask_outside_roi_pixels':int((masks[i]&~rois[i]).sum()),
               'generation_status':'not_run' if info['status']=='visible' else 'excluded',
               'changed_pixels':None,'outside_roi_changed_pixels':None,'outside_mask_changed_pixels':None}
        report['views'].append(row)
        folder = output/view
        point = center if i == anchor else observed if i == target else None
        png(folder/'source.png', images[i])
        png(folder/'roi.png', rois[i].astype(np.uint8)*255)
        png(folder/'projected-mask.png', masks[i].astype(np.uint8)*255)
        row['input_artifact_sha256'] = {name:file_sha(folder/f'{name}.png')
                                       for name in ('roi','projected-mask')}
        visual = mark(overlay(images[i], rois[i], exclusions[i]), point)
        png(folder/'landmark-overlay.png', visual)
        if i == target:
            visual = mark(visual, local.get('projected_xy'), 'magenta')
            raster = Image.fromarray(visual)
            draw = ImageDraw.Draw(raster)
            for match, reprojection in zip(points['observed_xy'], points['vggt_xy'], strict=True):
                if np.isfinite(reprojection).all() and np.abs(reprojection).max() < 10000:
                    draw.line((*match, *reprojection), fill='orange', width=1)
                px, py = match
                draw.ellipse((px-2, py-2, px+2, py+2), fill='cyan')
            png(folder/'reprojection-overlay.png', np.asarray(raster))
    write_json(output/'manifest.json', report)
    if args.generate:
        finish_landmark(args,images,rois,masks,report,output)
    report['timing']['total_seconds'] = monotonic()-run_started
    write_json(output/'manifest.json', report)
    return report
