"""ROI -> validated shared-surface projection -> sequential real AnomalyAny editing."""
from contextlib import redirect_stdout
import json
import resource
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.spatial import KDTree

from .anomalyany_cpu import AnomalyAnyCPU, native_region, needs_clip_loss
from .diagnostics import validate_cameras
from .geometry import project
from .output import png, write_json
from .preview import token_index
from .registration import coordinate_audit, pair_diagnostics, reprojection_overlay
from .roi import ROIRegistry, file_sha, image_grid, overlay, product_input
from .types import Camera, Correspondence, Defect, Rejected, VIEWS


def validate_surface_edit(source, generated, mask, roi):
    if source.shape != generated.shape or source.dtype != generated.dtype or generated.dtype != np.uint8:
        raise ValueError('Generated RGB must preserve original shape/dtype')
    if (mask.dtype != bool or roi.dtype != bool or mask.shape != source.shape[:2]
            or roi.shape != mask.shape or (mask & ~roi).any()):
        raise ValueError('Final mask is not inside the original-resolution product ROI')
    delta = np.max(np.abs(source.astype(np.int16)-generated.astype(np.int16)), axis=2)
    metrics = {'changed_pixels': int((delta>0).sum()), 'changed_pixels_ge2': int((delta>=2).sum()),
               'outside_roi_changed_pixels': int(((delta>0)&~roi).sum()),
               'outside_mask_changed_pixels': int(((delta>0)&~mask).sum()),
               'final_mask_outside_roi_pixels': int((mask&~roi).sum())}
    if metrics['outside_roi_changed_pixels'] or metrics['outside_mask_changed_pixels']:
        raise ValueError('Generated pixels escaped the ROI or final mask')
    if not metrics['changed_pixels_ge2']:
        raise ValueError('No perceptible generated change')
    return metrics


def anchor_mask(roi, matches, radius):
    if radius < 2:
        raise ValueError('Defect radius must be at least two original pixels')
    distance = distance_transform_edt(roi)
    ys, xs = np.nonzero(distance > radius+2)
    if not len(xs):
        raise ValueError('No ROI surface region supports the requested anchor mask')
    candidates = np.c_[xs[::16], ys[::16]]
    scores = []
    for correspondence in matches:
        if len(correspondence.first_xy):
            scores.append(KDTree(correspondence.first_xy).query_ball_point(candidates, 64., return_length=True))
    support = np.min(scores, axis=0) if scores else np.zeros(len(candidates))
    score = support + distance[candidates[:,1], candidates[:,0]] / max(1., distance.max()) * .1
    cx, cy = candidates[int(np.argmax(score))]
    y, x = np.indices(roi.shape)
    mask = ((x-cx)**2+(y-cy)**2 <= radius**2)
    if (mask & ~roi).any():
        raise ValueError('Anchor mask escaped ROI')
    return mask, {'center_xy': [int(cx),int(cy)], 'radius_px': radius,
                  'selection': 'single anchor ROI with shared correspondence support'}


def load_registration(path, product, images):
    report = json.loads((path/'probe.json').read_text())
    if report['source_id'] != product.source_id or report['views'] != list(VIEWS):
        raise ValueError('Registration product ID or C1–C5 order differs from generation input')
    inputs_verified = True
    for capture, image, record in zip(product.captures, images, report['inputs'], strict=True):
        if (record['view'] != capture.view or Path(record['image']).resolve()!=capture.image.resolve()
                or (record['height'],record['width'])!=image.shape[:2]):
            raise ValueError('Registration source images/coordinates do not match')
        if 'image_sha256' not in record:
            inputs_verified = False
        elif file_sha(capture.image) != record['image_sha256']:
            raise ValueError('Registration source raster changed')
    cameras = {}
    for entry in report['artifacts']['geometry']:
        with np.load(path/entry['file'], allow_pickle=False) as arrays:
            cameras[entry['view']] = Camera(*[arrays[k] for k in ('extrinsic','intrinsic','depth','confidence')])
    cameras = [cameras[v] for v in VIEWS]
    validate_cameras(cameras, images)
    pairs = {}
    anchor = report.get('anchor_view','C1')
    for entry in report['artifacts']['pairs']:
        if entry['first_view'] != anchor:
            raise ValueError('Registration correspondence anchor IDs disagree')
        with np.load(path/entry['file'], allow_pickle=False) as arrays:
            pairs[entry['second_view']] = (Correspondence(arrays['first_xy'], arrays['second_xy']),
                                           entry['preprocessing'])
    if set(pairs) != set(VIEWS)-{anchor}:
        raise ValueError('Registration must identify all four target pairs')
    return report, cameras, pairs, inputs_verified


def verify_projection_review(path, report, output):
    if path is None:
        return False
    review = json.loads(path.read_text())
    for key in ('source_id','defect_id','anchor_view','registration_sha256','roi_config_sha256'):
        if review.get(key) != report[key]:
            raise ValueError(f'Projection review provenance mismatch: {key}')
    if not review.get('reviewer') or not review.get('rationale'):
        raise ValueError('Projection review must identify reviewer and physical-surface rationale')
    views = review.get('views',{})
    if set(views) != set(VIEWS):
        raise ValueError('Projection review must cover C1–C5 including visibility')
    for row in report['views']:
        entry = views[row['view']]
        if (entry.get('status') != row['status'] or not entry.get('surface_or_visibility_verified')
                or entry.get('mask_sha256') != file_sha(output/row['view']/'projected-mask.png')):
            raise ValueError('Projection review does not approve the recorded masks/visibility')
    return True


def projection_for_view(mask, anchor_camera, target_camera, roi, registration_valid, local_support, code='HS'):
    empty = np.zeros_like(roi)
    if not registration_valid:
        return empty, {'status': 'registration_failed', 'reason': 'surface_correspondence_gate_failed',
                       'raw_projected_pixels': None, 'roi_loss_fraction': None}
    if local_support < 3:
        return empty, {'status': 'registration_failed', 'reason': 'insufficient_local_mask_support',
                       'local_matches': local_support}
    try:
        projected = project(Defect(0, mask, code, {}), [anchor_camera, target_camera],
                            min_confidence=1.1, depth_tolerance=.05, min_supported_fraction=.8)[1]
    except Rejected as exc:
        return empty, {'status': 'registration_failed', 'reason': str(exc)}
    raw = int(projected.mask.sum())
    final = projected.mask & roi
    retained = int(final.sum())
    loss = 1-retained/raw if raw else 0.
    record = {'status': projected.visibility, 'reason': None, 'raw_projected_pixels': raw,
              'roi_intersection_pixels': retained, 'final_mask_pixels': retained, 'roi_loss_fraction': loss,
              'local_matches': local_support, 'geometry_validated': True,
              'depth_tolerance': .05, 'min_confidence': 1.1}
    if projected.visibility=='visible' and (loss > .2 or retained < 8):
        return empty, {**record, 'status': 'registration_failed', 'final_mask_pixels': 0,
                       'reason': 'projection_roi_loss_or_too_small'}
    return final, record


def generate_surface_views(args, images, rois, masks, report, output, *, after_edit=None):
    if None in (args.source,args.weights,args.clip_weights,args.prompt,args.normal_prompt):
        raise ValueError('Generation requires official source, SD/CLIP weights and a fixed prompt pair')
    pending = [row for row in report['views'] if row['status']=='visible'
               and row['generation_status']!='real_inference_success']
    if not pending:
        return
    regions = {row['view']:native_region(final,args.size)
               for final,row in zip(masks,report['views'],strict=True) if row['status']=='visible'}
    started = monotonic()
    with redirect_stdout(sys.stderr):
        editor = AnomalyAnyCPU(args.source,args.weights,args.clip_weights,variant=args.variant,
            iterations=1,use_clip_loss=needs_clip_loss(args.steps,args.edit_fraction),release_text_encoder=False)
    report['inference_runtime'] = {'execution': 'one_model_sequential', 'tensor_batch_size': 1,
                                   'model_load_seconds': monotonic()-started}
    index = token_index(editor.pipeline.tokenizer,args.prompt,args.defect_word)
    for image,roi,final,row in zip(images,rois,masks,report['views'],strict=True):
        if row['status']!='visible':
            if row['generation_status'] == 'not_run':
                row['generation_status']='skipped_geometrically_invisible'
            continue
        if row['generation_status']=='real_inference_success':
            continue
        bounds = regions[row['view']]
        left,top,right,bottom=bounds
        region=np.s_[top:bottom,left:right]
        row['generation_status']='running'
        write_json(output/'manifest.json',report)
        started = monotonic()
        with redirect_stdout(sys.stderr):
            edited = editor.edit(image[region],final[region],prompt=args.prompt,
                normal_prompt=args.normal_prompt,detailed_prompt=args.prompt,token_index=index,
                size=args.size,steps=args.steps,seed=args.seed,edit_fraction=args.edit_fraction)
        generated=image.copy(); generated[region]=edited
        metrics=validate_surface_edit(image,generated,final,roi)
        destination=output/row['view']/'generated.png'
        png(destination,generated)
        with Image.open(destination) as raster:
            validate_surface_edit(image,np.asarray(raster.convert('RGB')),final,roi)
        row.update(metrics,generation_status='real_inference_success',region_xyxy=list(bounds),
                   generated_sha256=file_sha(destination),actual_change_check='passed',
                   generation_seconds=monotonic()-started,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        png(output/row['view']/'generated-overlay.png',overlay(generated,final,~roi,f'{row["view"]}: actual edited pixels'))
        if after_edit is not None:
            after_edit(image, generated, final, row)
        report['generated_views']+=1
        write_json(output/'manifest.json',report)


def _run_surface(args):
    import torch

    if args.data_root is None or args.threads < 1:
        raise ValueError('Provide a data root and positive thread count')
    if (args.size < 64 or args.size % 64 or args.steps < 2 or not 0 < args.edit_fraction <= 1
            or int(args.steps*args.edit_fraction)<1):
        raise ValueError('Select a multiple-of-64 inference size and a nonempty denoising schedule')
    torch.set_num_threads(args.threads)
    output = args.output.resolve()
    if output.exists() or args.data_root.resolve() in (output,*output.parents):
        raise ValueError('Use a new output directory outside original data')
    product, images = product_input(args.data_root, args.source_id)
    rois, exclusions, roi_records = ROIRegistry(args.roi_config, args.data_root).apply(product, images)
    source, cameras, pairs, verified = load_registration(args.registration, product, images)
    anchor = VIEWS.index(source.get('anchor_view','C1'))
    results, selected = {}, {}
    original_cameras = list(cameras)
    for view, (matches, preprocessing) in pairs.items():
        index = VIEWS.index(view)
        camera, correspondence, diagnostic = pair_diagnostics(
            cameras[anchor], cameras[index], matches, rois[anchor], rois[index], args.refine_pose)
        cameras[index], selected[view] = camera, correspondence
        diagnostic['coordinate_audit'] = coordinate_audit(original_cameras[index], images[index].shape[:2], preprocessing)
        audit = diagnostic['coordinate_audit']
        if (audit['self_roundtrip_max_px'] > 1e-3 or not audit['intrinsic_focal_positive']
                or abs(audit['rotation_determinant']-1) > 1e-3
                or audit['resize_crop_affine_roundtrip_max'] > 1e-6):
            diagnostic['passes_surface_thresholds'] = False
            diagnostic['coordinate_audit_failed'] = True
        results[view] = diagnostic
    good_pairs = [selected[v] for v in selected if results[v]['passes_surface_thresholds']]
    try:
        mask, parameters = anchor_mask(rois[anchor], good_pairs, args.radius)
    except ValueError as exc:
        mask, parameters = np.zeros_like(rois[anchor]), {'reason': str(exc)}
    output.mkdir(parents=True)
    png(output/'anchor-mask.png', mask.astype(np.uint8)*255)
    report = {'mode': 'shared_surface_projected_masks', 'source_id': product.source_id,
              'defect_id': args.defect_id, 'anchor_view': VIEWS[anchor], 'anchor_parameters': parameters,
              'defect_code': args.defect_code,
              'independent_target_masks_used': False, 'status': 'blocked',
              'eligible_for_final_dataset': False, 'physical_consistency': 'not_approved',
              'registration_source': str(args.registration.resolve()),
              'registration_sha256': file_sha(args.registration/'probe.json'),
              'registration_input_hashes_verified': verified, 'models': source.get('models'),
              'roi_config': str(args.roi_config.resolve()), 'roi_config_sha256': file_sha(args.roi_config),
              'prompt': args.prompt, 'normal_prompt': args.normal_prompt, 'seed': args.seed,
              'size': args.size, 'steps': args.steps, 'edit_fraction': args.edit_fraction,
              'registration': results, 'views': [], 'generated_views': 0}
    masks = []
    for index, (capture, image, roi, excluded, rr) in enumerate(zip(product.captures, images, rois, exclusions, roi_records, strict=True)):
        if rr['status'] != 'valid' or not mask.any():
            final, record = np.zeros_like(roi), {'status':'registration_failed','reason':'roi_or_anchor_failed'}
        elif index==anchor:
            final, record = mask.copy(), {'status':'visible','reason':None, 'raw_projected_pixels':int(mask.sum()),
                                         'final_mask_pixels':int(mask.sum()), 'roi_loss_fraction':0.}
        else:
            center = np.asarray(parameters['center_xy'])
            local = int((np.linalg.norm(selected[capture.view].first_xy-center,axis=1)<=64).sum())
            final, record = projection_for_view(mask,cameras[anchor],cameras[index],roi,
                                                 results[capture.view]['passes_surface_thresholds'],local,args.defect_code)
        masks.append(final)
        row = {**record, 'view':capture.view, 'roi':rr, 'source_image':str(capture.image),
               'source_sha256':file_sha(capture.image), 'final_mask_outside_roi_pixels':int((final&~roi).sum()),
               'generation_status':'not_run', 'changed_pixels':None,'outside_roi_changed_pixels':None,
               'outside_mask_changed_pixels':None}
        report['views'].append(row)
        png(output/capture.view/'source.png',image)
        png(output/capture.view/'roi.png',roi.astype(np.uint8)*255)
        png(output/capture.view/'excluded.png',excluded.astype(np.uint8)*255)
        png(output/capture.view/'projected-mask.png',final.astype(np.uint8)*255)
        png(output/capture.view/'roi-overlay.png',overlay(image,roi,excluded,f'{capture.view} {rr["status"]}'))
        png(output/capture.view/'projection-overlay.png',overlay(image,final,~roi,f'{capture.view} {row["status"]}'))
        np.savez_compressed(output/capture.view/'camera.npz', extrinsic=cameras[index].extrinsic,
                            intrinsic=cameras[index].intrinsic, depth=cameras[index].depth, confidence=cameras[index].confidence)
        if index!=anchor:
            matches, _ = pairs[capture.view]
            png(output/capture.view/'reprojection-before.png',reprojection_overlay(image,cameras[anchor],original_cameras[index],matches,'before: original all matches'))
            png(output/capture.view/'reprojection-roi-before.png',reprojection_overlay(image,cameras[anchor],original_cameras[index],selected[capture.view],'before: fixed ROI match subset'))
            png(output/capture.view/'reprojection-after.png',reprojection_overlay(image,cameras[anchor],cameras[index],selected[capture.view],'after: ROI matches, same pixel units'))
    qualified = (verified and all(r['roi']['status']=='valid' and r['status'] in
                 ('visible','occluded','out_of_frame') for r in report['views']))
    if qualified:
        report['status'] = 'projected_pending_surface_review'
    else:
        report['blocked_reason'] = 'ROI, correspondence/depth/visibility gate failed, or legacy input hashes absent'
    write_json(output/'manifest.json',report)
    reviewed = verify_projection_review(args.projection_review,report,output) if qualified else False
    report['physical_consistency'] = 'reviewed_surface_and_visibility' if reviewed else 'not_approved'
    report['projection_review'] = str(args.projection_review) if reviewed else None
    if reviewed:
        report['status'] = 'projected_validated'
    if args.generate and qualified and not reviewed:
        report.update(status='blocked',blocked_reason='Physical surface/visibility review not recorded; no generation performed')
    if args.generate and qualified and reviewed:
        generate_surface_views(args, images, rois, masks, report, output)
        report['status']='generated_validated'
    report['five_visible_generated'] = report['generated_views']==5
    report['partial_visibility_generated'] = 0<report['generated_views']<5
    generated=[]
    for image,row in zip(images,report['views'],strict=True):
        path=output/row['view']/'generated.png'
        generated.append(np.asarray(Image.open(path).convert('RGB')) if path.exists() else image)
    image_grid([('ROI',[overlay(im,roi,exc) for im,roi,exc in zip(images,rois,exclusions,strict=True)]),
                ('projected (candidate)',[overlay(im,m,~roi) for im,m,roi in zip(images,masks,rois,strict=True)]),
                ('generation' if report['generated_views'] else 'NOT GENERATED',generated)],
                f'{product.source_id} / {args.defect_id} / {report["status"]}').save(output/'comparison.jpg',quality=92)
    report['comparison']='comparison.jpg'
    write_json(output/'manifest.json',report)
    return report


def run_surface(args):
    existed = args.output.exists()
    try:
        return _run_surface(args)
    except Exception as exc:
        manifest = args.output/'manifest.json'
        if not existed and manifest.is_file():
            report = json.loads(manifest.read_text())
            report.update(status='blocked', error=f'{type(exc).__name__}: {exc}')
            for row in report['views']:
                if row['generation_status']=='running':
                    row.update(generation_status='failed',actual_change_check='failed')
            write_json(manifest,report)
        raise
