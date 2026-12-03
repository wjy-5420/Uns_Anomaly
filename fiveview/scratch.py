"""Scratch morphology and conservative guides derived from Real-IAD HS masks."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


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
