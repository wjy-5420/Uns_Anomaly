"""Separate mint silhouette, hole and safe edit surface in original pixels."""
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt


def mint_masks(image, method='topology'):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    polarity = cv2.THRESH_BINARY if np.median(border) < 127 else cv2.THRESH_BINARY_INV
    _, threshold = cv2.threshold(gray, 0, 255, polarity | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(threshold)
    if count < 2:
        raise ValueError('No product component')
    component = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if component[0].any() or component[-1].any() or component[:, 0].any() or component[:, -1].any():
        raise ValueError('Product touches the frame boundary')
    outer = binary_fill_holes(component)
    if method == 'contour':
        contours, hierarchy = cv2.findContours(component.astype(np.uint8), cv2.RETR_CCOMP,
                                               cv2.CHAIN_APPROX_SIMPLE)
        children = [i for i, h in enumerate(hierarchy[0]) if h[3] >= 0]
        if not children:
            raise ValueError('No enclosed hole contour')
        raster = np.zeros_like(threshold)
        cv2.drawContours(raster, contours, max(children, key=lambda i: cv2.contourArea(contours[i])),
                         1, cv2.FILLED)
        hole = raster.astype(bool)
    elif method == 'topology':
        count, labels, stats, _ = cv2.connectedComponentsWithStats((outer & ~component).astype(np.uint8))
        if count < 2:
            raise ValueError('No enclosed hole component')
        hole = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    else:
        raise ValueError('Unknown mint segmentation method')
    if not .01 <= hole.sum() / outer.sum() <= .45:
        raise ValueError('Enclosed hole area is implausible')
    surface = outer & ~hole
    allowed = (distance_transform_edt(outer) > 12) & (distance_transform_edt(~hole) > 18)
    return {'outer': outer, 'hole': hole, 'surface': surface, 'background': ~outer, 'allowed': allowed}


def clip_defect(proposed, allowed):
    final = proposed & allowed
    if final.sum() < 64:
        raise ValueError('Too little editable area remains after clipping')
    return final


def stress_mask(masks, radius=24):
    """Select a surface point near the inner rim so the proposal tests exclusion."""
    hole_distance = distance_transform_edt(~masks['hole'])
    candidates = masks['allowed'] & (distance_transform_edt(masks['outer']) > radius+4)
    if not candidates.any():
        raise ValueError('No protected surface patch available')
    score = np.where(candidates, np.abs(hole_distance - 20), np.inf)
    cy, cx = np.unravel_index(score.argmin(), score.shape)
    y, x = np.ogrid[:score.shape[0], :score.shape[1]]
    return (x-cx)**2 + (y-cy)**2 <= radius**2


def debris_guide(image, mask, seed):
    """A small irregular debris cluster inside the editable surface."""
    distance = distance_transform_edt(mask)
    y,x = np.unravel_index(distance.argmax(),mask.shape)
    radius = max(3, min(10, int(distance[y,x]*.7)))
    rng = np.random.default_rng(seed)
    vertices=[]
    for angle in np.linspace(0,2*np.pi,11,endpoint=False):
        width=radius*rng.uniform(.65,1.1)
        vertices.append((round(x+np.cos(angle)*width),round(y+np.sin(angle)*width*.7)))
    alpha=np.zeros(mask.shape,np.float32)
    cv2.fillPoly(alpha,[np.asarray(vertices,np.int32)],.8)
    alpha=cv2.GaussianBlur(alpha,(0,0),.8)*mask
    debris=np.array([66,49,34],dtype=float)
    return np.rint((1-alpha[...,None])*image+alpha[...,None]*debris).astype(np.uint8)


def label_masks(annotation, hw):
    layers = {k:np.zeros(hw,np.uint8) for k in ('outer','hole')}
    for shape in annotation['shapes']:
        if shape['label'] not in layers:
            raise ValueError(f'Unsupported annotation label: {shape["label"]}')
        points = np.asarray(shape['points'],float)
        layer = layers[shape['label']]
        if shape['shape_type']=='circle' and points.shape==(2,2):
            x,y = np.rint(points[0]).astype(int)
            radius = round(float(np.linalg.norm(points[1]-points[0])))
            cv2.circle(layer,(x,y),radius,1,cv2.FILLED)
        elif shape['shape_type']=='polygon' and len(points)>=3:
            cv2.fillPoly(layer,[np.rint(points).astype(np.int32)],1)
        else:
            raise ValueError('Expected LabelMe circle or polygon')
    outer,hole = (layers[k].astype(bool) for k in ('outer','hole'))
    if not hole.any() or not outer.any() or (hole&~outer).any():
        raise ValueError('Annotation needs a hole contained in the product outer layer')
    return outer,hole



def reviewed_edit_masks(image, annotation):
    """Use independent visible-hole boundaries, and conservatively intersect the exterior."""
    outer, hole = label_masks(annotation,image.shape[:2])
    automatic = mint_masks(image)
    confirmed_outer = outer & automatic['outer']
    protected = hole | automatic['hole']
    allowed = (distance_transform_edt(confirmed_outer)>12) & (distance_transform_edt(~protected)>18)
    return {'outer':confirmed_outer,'hole':protected,'surface':confirmed_outer&~protected,
            'background':~confirmed_outer,'allowed':allowed}
