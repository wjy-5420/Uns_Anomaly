"""Scratch morphology and conservative guides derived from Real-IAD HS masks."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def scratch_calibration(reference):
    samples = [row for row in reference if row["split"] == "calibration"]
    if not samples:
        raise ValueError("No HS calibration samples")
    for row in samples:
        measurements = [row[key] for key in (
            "major_extent_px", "mean_width_proxy_px", "direction_deg", "signed_contrast",
        )]
        offsets = row["path_minor_offsets_px"]
        if (not np.isfinite(measurements).all() or min(measurements[:2]) <= 0
                or not offsets or not np.isfinite([value for value in offsets if value is not None]).all()):
            raise ValueError("Invalid HS calibration measurements")
    typical = sorted(samples, key=lambda row: row["major_extent_px"])[len(samples) // 2]
    cap = float(np.clip(2.5 * np.median([abs(row["signed_contrast"]) for row in samples]), 24, 52))
    return typical, cap


def morphology(mask, image):
    y, x = np.nonzero(mask)
    if len(x) < 8:
        raise ValueError('Scratch mask has insufficient labeled pixels')
    points = np.column_stack((x, y))
    _, _, axes = np.linalg.svd(points-points.mean(axis=0), full_matrices=False)
    coordinates = (points-points.mean(axis=0)) @ axes.T
    width = 2*distance_transform_edt(mask)[mask]
    length = float(np.ptp(coordinates[:, 0]))
    edges = cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool) & ~mask
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(float)
    bins = np.linspace(coordinates[:,0].min(), coordinates[:,0].max()+1e-6, 13)
    path = [float(np.median(coordinates[(coordinates[:,0]>=a)&(coordinates[:,0]<b),1]))
            if np.any((coordinates[:,0]>=a)&(coordinates[:,0]<b)) else None
            for a,b in zip(bins[:-1],bins[1:],strict=True)]
    return {'pixels':len(x),'major_extent_px':length,'mean_width_proxy_px':float(width.mean()),
            'width_std_px':float(width.std()),'direction_deg':float(np.degrees(np.arctan2(*axes[0,::-1]))%180),
            'components':cv2.connectedComponents(mask.astype(np.uint8))[0]-1,
            'signed_contrast':float(np.median(gray[mask])-np.median(gray[edges])),
            'path_minor_offsets_px':path}


def scratch_guide(image, mask, seed, stats=None):
    rng = np.random.default_rng(seed)
    y,x = np.nonzero(mask)
    center = np.array([x.mean(),y.mean()])
    length = min(np.ptp(x)*.74, 90 if stats is None else stats['major_extent_px'])
    theta = np.deg2rad(-13 if stats is None else stats['direction_deg'])
    direction = np.array([np.cos(theta),np.sin(theta)])
    normal = np.array([-direction[1],direction[0]])
    t = np.linspace(-1,1,25)
    curve = 4*np.sin(t*2.3) + 2*np.cos(t*3.2)
    if stats is not None:
        values = np.array([np.nan if x is None else x for x in stats['path_minor_offsets_px']])
        good = np.isfinite(values)
        if good.sum() >= 4:
            samples = np.linspace(-1,1,len(values))
            curve = np.clip(np.interp(t,samples[good],values[good]),-10,10)
    points = np.rint(center + (t*length/2)[:,None]*direction + curve[:,None]*normal).astype(int)
    amp = np.zeros(mask.shape,np.float32)
    base_width = 4 if stats is None else np.clip(stats['mean_width_proxy_px'],2,8)
    signed = -36 if stats is None or stats['signed_contrast']<=0 else 32
    for i,(first,second) in enumerate(zip(points[:-1],points[1:],strict=True)):
        if i in (2, 17):
            continue
        width = max(1,int(base_width*(.55+.45*np.sin(i/24*np.pi))))
        intensity = signed*(.48+.52*np.sin(i/24*np.pi))*rng.uniform(.8,1.15)
        cv2.line(amp,tuple(first),tuple(second),float(intensity),width)
    feathered = gaussian_filter(amp,.65)*mask
    return np.clip(image.astype(float)+feathered[...,None],0,255).astype(np.uint8)


def repeat_metrics(signal, mask):
    field = np.where(mask,signal,0).astype(float)
    y,x = np.nonzero(mask)
    field = field[y.min():y.max()+1,x.min():x.max()+1]
    field -= field.mean()
    wy=np.hanning(field.shape[0]); wx=np.hanning(field.shape[1])
    spectrum = np.abs(np.fft.fft2(field*wy[:,None]*wx))**2
    fy,fx = np.meshgrid(np.fft.fftfreq(field.shape[0]),np.fft.fftfreq(field.shape[1]),indexing='ij')
    band = (np.hypot(fx,fy) >= 1/40) & (np.hypot(fx,fy) <= 1/3)
    power = spectrum[band]
    angles = np.arctan2(fy[band],fx[band]) % np.pi
    hist,_ = np.histogram(angles,bins=12,range=(0,np.pi),weights=power)
    corr = np.fft.ifft2(spectrum).real
    gridy,gridx = np.meshgrid(np.fft.fftfreq(field.shape[0])*field.shape[0],
                             np.fft.fftfreq(field.shape[1])*field.shape[1],indexing='ij')
    lags = (np.hypot(gridx,gridy)>=7) & (np.hypot(gridx,gridy)<=24)
    return {'spectral_peak_fraction':float(power.max(initial=0)/max(power.sum(),1e-12)),
            'direction_peak_fraction':float(hist.max()/max(hist.sum(),1e-12)),
            'autocorr_7_24px_max':float(corr[lags].max(initial=0)/max(corr[0,0],1e-12)),
            'direction_histogram':(hist/max(hist.sum(),1e-12)).tolist()}


def scratch_zones(source, guide, mask):
    """Use the guide trace only to locate protection zones in the model output."""
    if (source.ndim != 3 or source.shape[2] != 3 or source.shape != guide.shape
            or source.shape[:2] != mask.shape or mask.dtype != bool or not mask.any()):
        raise ValueError('Expected a nonempty aligned scratch mask and guide')
    if np.any(guide[~mask] != source[~mask]):
        raise ValueError('Scratch guide extends outside the allowed mask')
    trace = np.max(np.abs(guide.astype(np.int16)-source), axis=-1) >= 6
    if np.count_nonzero(trace) < 12:
        raise ValueError('Scratch trace does not contain enough core pixels')
    distance = distance_transform_edt(~trace)
    core = mask & (distance <= 2)
    return core, mask & ~core, ~mask, distance


def preserve_scratch_surface(source, model_edit, guide, mask, *, luminance_cap):
    """Feather the inferred scratch residual into the original textured surface."""
    if (source.shape != model_edit.shape or source.dtype != np.uint8
            or model_edit.dtype != np.uint8 or not np.isfinite(luminance_cap) or luminance_cap <= 0):
        raise ValueError('Model edit and original must be aligned uint8 RGB rasters')
    _, _, _, distance = scratch_zones(source, guide, mask)
    if np.any(model_edit[~mask] != source[~mask]):
        raise ValueError('Model edit extends outside the allowed mask')
    alpha = np.clip((7. - distance) / 5., 0., 1.) * mask
    alpha = alpha * alpha * (3. - 2. * alpha)
    rgb_residual = model_edit.astype(np.float32) - source
    luminance = cv2.cvtColor(rgb_residual, cv2.COLOR_RGB2GRAY)
    # Transfer the model's lightness change without copying the input guide.
    bounded = luminance_cap * np.tanh(luminance / luminance_cap)
    composed = np.rint(np.clip(source.astype(float) + (bounded * alpha)[..., None], 0, 255)).astype(np.uint8)
    return composed, alpha


def narrow_scratch_guide(source, baseline, seed, stats):
    guide = scratch_guide(source, baseline, seed, stats)
    trace = np.max(np.abs(guide.astype(np.int16) - source), axis=-1) > 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    halo = cv2.dilate(trace.astype(np.uint8), kernel) > 0
    mask = baseline & halo
    if mask.sum() < 64:
        raise ValueError('Narrow scratch support too small')
    return mask, np.where(mask[..., None], guide, source)


def adaptive_scratch_surface(source, model_edit, guide, mask, *, luminance_cap):
    """Retain exact model RGB in the core and blend into the protected surface."""
    protected, alpha = preserve_scratch_surface(
        source, model_edit, guide, mask, luminance_cap=luminance_cap)
    core, _, _, distance = scratch_zones(source, guide, mask)
    weight = np.clip((5. - distance) / 3., 0., 1.) * mask
    weight = weight * weight * (3. - 2. * weight)
    out = np.rint(protected.astype(float) + weight[..., None] *
                  (model_edit.astype(float) - protected)).astype(np.uint8)
    out[core] = model_edit[core]
    return out, alpha
