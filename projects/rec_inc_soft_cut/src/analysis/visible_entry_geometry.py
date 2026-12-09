"""Image observations of the junction on the right, exposed flank of a blade.

Coordinates use the original camera pixels. This method requires a dark air
background, a bright near-vertical blade and rubber on its lower/right side.
The template origin is the optical apex in a freely moving, exposed blade.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter


TOP, RADIUS, BOTTOM = 155, 54, 30


def patch(image, point, top, bottom, half_width):
    x, y = point
    return cv2.getRectSubPix(image, (2*half_width+1, top+bottom+1),
                             (float(x), float(y + (bottom-top)/2)))


def exposed_apex(image, guess):
    crop = patch(image, guess, 43, 26, 34).astype(np.float32)
    background = np.median(crop[:, np.r_[1:7, -7:-1]], axis=1)
    contrast = cv2.GaussianBlur(crop, (3, 3), .65) - background[:, None]
    points = []
    for level in (7., 12., 18.):
        _, labels = cv2.connectedComponents((contrast > level).astype(np.uint8))
        ids, counts = np.unique(labels[:4, 15:55], return_counts=True)
        if not np.any(ids > 0):
            return None
        component = ids[ids>0][np.argmax(counts[ids>0])]
        y, x = np.nonzero(labels == component)
        last = y.max()
        if last >= len(labels)-2 or len(x) < 50:
            return None
        points.append(guess + [np.median(x[y >= last-2])-34, last-43])
    return np.array(points)


def _vertical_gradient(image):
    blurred = cv2.GaussianBlur(image.astype(np.float32), (3, 3), .8)
    return cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)


def _subpixel(values):
    if len(values) != 3:
        return 0.
    u, b, v = values
    curvature = u + v - 2*b
    return float(np.clip((u-v)/(2*curvature), -.5, .5)) if curvature < -.00001 else 0.


def _right_edge(profile, levels, minimum_width):
    edge = np.full(len(profile), np.nan)
    for j, (line, level) in enumerate(zip(profile, levels)):
        inside = np.flatnonzero(line > level)
        if len(inside) < minimum_width or not 1 <= inside[-1] < len(line)-1:
            continue
        k = inside[-1]
        edge[j] = k - RADIUS + (line[k]-level)/max(line[k]-line[k+1], .01)
    return edge


class OpticalBlade:
    def __init__(self, template):
        self.template = np.asarray(template, np.float32)
        self.contrast = self.template - np.median(self.template[:, [3,4,5,-6,-5,-4]], axis=1)[:,None]
        signed = _vertical_gradient(self.template)
        self.bands = []
        for y in (-135, -106, -82, -60, -40):
            center = np.argmax(self.template[TOP+y:TOP+y+17].mean(0))
            left, right = max(1, center-10), min(self.template.shape[1]-1, center+11)
            kernel = signed[TOP+y:TOP+y+17, left:right]
            if kernel.std() > 3:
                self.bands.append((y, left-RADIUS, kernel))
        self.level_edges = [_right_edge(self.contrast, np.full(len(template), level), 3)
                            for level in (18., 12., 23.)]
        smooth = gaussian_filter(self.contrast.astype(float), .85)
        peak = smooth.max(1)
        self.flank = _right_edge(smooth, np.maximum(7., peak*.46), 2)
        self.flank[peak<12] = np.nan

    @classmethod
    def calibrate(cls, image_at, tips, air_indices):
        """Use alternating six-exposure blocks for calibration and a reserved check."""
        air = np.asarray(air_indices, int)
        if len(air) < 12:
            raise ValueError("Too few freely exposed precontact observations")
        chosen = air[np.linspace(0, len(air)-1, min(72,len(air))).astype(int)]
        templates, reserved = [], []
        for k, i in enumerate(chosen):
            image = image_at(i)
            pts = exposed_apex(image, tips[i])
            if pts is None:
                continue
            if (k//6)%2:
                reserved.append((int(i), pts))
            else:
                templates.append(patch(image, pts[1], TOP, BOTTOM, RADIUS))
        if len(templates)<6 or not reserved:
            raise ValueError("Air images did not resolve an optical apex")
        return cls(np.median(templates, axis=0)), reserved

    def pose(self, image, guess):
        if not np.isfinite(guess).all():
            return np.full(2, np.nan)
        x,y = np.rint(guess).astype(int)
        u,v = max(0,x-60), max(0,y-TOP-45)
        signed = _vertical_gradient(image[v:min(len(image),y+17), u:x+61])
        positions, scores = [], []
        for py, px, kernel in self.bands:
            top,left = y+py,x+px
            yt,yb = max(v,top-32)-v, min(v+len(signed),top+len(kernel)+32)-v
            xl,xr = max(u,left-14)-u, min(u+signed.shape[1],left+kernel.shape[1]+14)-u
            region = signed[yt:yb, xl:xr]
            if min(np.array(region.shape)-kernel.shape)<5:
                continue
            corr = cv2.matchTemplate(region,kernel,cv2.TM_CCOEFF_NORMED)
            _,score,_,(a,b) = cv2.minMaxLoc(corr)
            yy,xx = np.indices(corr.shape)
            rival = (abs(yy-b)>5)|(abs(xx-a)>5)
            if score<.65 or (rival.any() and score-corr[rival].max()<.045):
                continue
            dx = _subpixel(corr[b,a-1:a+2])
            dy = _subpixel(corr[b-1:b+2,a])
            positions.append([u+xl+a+dx-px,v+yt+b+dy-py])
            scores.append(score)
        if len(positions)<2:
            return np.full(2, np.nan)
        points, scores = np.asarray(positions),np.asarray(scores)
        agree = np.linalg.norm(points[:,None]-points[None,:],axis=2)<=3.
        win = max(agree,key=lambda mask:(mask.sum(),scores[mask].sum()))
        return np.median(points[win],axis=0) if win.sum()>=2 else np.full(2,np.nan)


def _first_boundary(signal, rows, offsets, levels, start, dark_length, below_shift):
    pairs = []
    high = signal>levels[None,:]
    allowed_bright = 1 if dark_length == 6 else 2
    contrast_margin = 2 if dark_length == 6 else 3
    for k, dx in enumerate(offsets):
        for j in range(start, len(rows)-below_shift):
            if (not high[j,k] or high[j-dark_length:j,k].sum()>allowed_bright
                    or high[j:j+6,k].sum()<5):
                continue
            begin = 2 if dark_length==6 else 3
            if np.median(signal[j+begin:j+below_shift,k]) <= levels[k]+contrast_margin:
                continue
            a,b = signal[j-1:j+1,k]
            y = rows[j-1]+np.clip((levels[k]-a)/max(b-a,1.e-6),0,1)
            pairs.append((dx,y))
            break
    return np.array(pairs,float).reshape(-1,2)


def _intercept(pairs, iterations, tol, mad_factor, max_slope, max_rms, limit):
    if len(pairs)<5:
        return None
    x,y = pairs.T
    keep = np.ones(len(x),bool)
    for j in range(iterations+1):
        if keep.sum()<5 or x[keep].min()>5 or np.ptp(x[keep])<6:
            return None
        co = np.polyfit(x[keep],y[keep],1)
        residual = y-np.polyval(co,x)
        if j==iterations:
            break
        base = residual[keep] if iterations==3 else residual
        keep = abs(residual-np.median(base)) <= max(tol,mad_factor*np.median(abs(base-np.median(base))))
    if abs(co[0])>max_slope or np.sqrt(np.mean(residual[keep]**2))>max_rms or not limit<co[1]<=4:
        return None
    return float(co[1])


def _sample(image, x, y):
    return cv2.remap(image.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)


def _rays(rows, offsets, edge):
    valid = np.flatnonzero(np.isfinite(edge))
    if len(valid)<5 or valid[-1]-TOP < -8:
        return None
    flank = np.interp(rows,valid-TOP,edge[valid])
    x = flank[:,None]+offsets
    return flank,x,np.broadcast_to(rows[:,None],x.shape)


def _intensity_estimates(image, pose, blade):
    rows = np.arange(-74.,27.)
    estimates = []
    for edge,threshold,offsets in zip(blade.level_edges,(14.,10.,18.),
                                     (np.arange(3,14),np.arange(3,16,2),np.arange(4,17,2))):
        rays = _rays(rows,offsets,edge)
        if rays is None:
            continue
        flank,x,y = rays
        if x.min()+pose[0]<1 or x.max()+pose[0]>=image.shape[1]-1 or y.min()+pose[1]<1 or y.max()+pose[1]>=len(image)-1:
            continue
        samples = median_filter(_sample(image,x+pose[0],y+pose[1]),size=(3,3),mode="nearest")
        air = np.median(samples[:14],axis=0)
        if np.median(air)>20:
            continue
        pairs = _first_boundary(samples,rows,offsets,air+threshold,11,6,8)
        if len(pairs)<.7*len(offsets):
            continue
        intercept = _intercept(pairs,2,1.5,2.7,2.,2.3,-59.)
        if intercept is not None:
            estimates.append(np.array([np.interp(intercept,rows,flank),intercept]))
    return estimates


def _wedge(rows, flank, signal, offsets):
    intercepts, slopes = np.arange(-73.,21.),np.arange(-1.8,2.01,.20)
    idx = np.rint(intercepts[:,None,None]+slopes[None,:,None]*offsets-rows[0]).astype(int)
    idx = np.clip(idx,11,len(rows)-11)
    before = np.median([signal[idx-k,offsets] for k in (3,5,7,10)],axis=0)
    after = np.median([signal[idx+k,offsets] for k in (2,4,6,9)],axis=0)
    rise = signal[idx+2,offsets]-signal[idx-2,offsets]
    support = (before<13)&(after>=11)&(after-before>9)&(rise>1)
    strength = np.clip((after-before)/30,0,1)+np.clip(rise/18,0,1)+np.clip((13-before)/10,0,1)
    merit = np.mean(support*(.6+strength/3),axis=2)
    a,b = np.unravel_index(np.argmax(merit),merit.shape)
    y = intercepts[a]
    if (not -66<y<=4 or support[a,b].sum()<.70*len(offsets) or merit[a,b]<.91
            or merit[a,b]-merit[abs(intercepts-y)>=9].max()<.10):
        return None
    return np.array([np.interp(y,rows,flank),y])


def visible_entry(image, pose, blade):
    """Return image xy, aperture sensitivity and supporting method, or None."""
    if not np.isfinite(pose).all():
        return None
    independent = _intensity_estimates(image,pose,blade)
    if not independent:
        return None
    rows = np.arange(-90.,31.)
    rays = _rays(rows,np.arange(38.),blade.flank)
    if rays is None:
        return None
    flank,x,y = rays
    # Sample the same optical coordinates in air to remove the steel's imaging halo.
    x,y = x.astype(np.float32),y.astype(np.float32)
    difference = _sample(image,x+np.float32(pose[0]),y+np.float32(pose[1]))-_sample(blade.template,x+RADIUS,y+TOP)
    difference -= np.median(difference[:12],axis=0)
    residual = gaussian_filter(difference,(.9,.85))
    crossings = []
    for offsets,threshold in [(np.arange(3,18,2),12.),(np.arange(4,17,2),16.)]:
        pairs = _first_boundary(residual[:,offsets],rows,offsets,np.full(len(offsets),threshold),11,8,10)
        h = _intercept(pairs,3,1.7,3.,2.2,2.25,-66)
        if h is not None:
            crossings.append(np.array([np.interp(h,rows,flank),h]))

    def corroborate(pair):
        if len(pair)!=2 or any(p is None for p in pair):
            return None
        spread = np.linalg.norm(pair[0]-pair[1])
        middle = .5*(pair[0]+pair[1])
        other = min(np.linalg.norm(middle-p) for p in independent)
        return (middle,max(spread,other)) if spread<=4 and other<=6 else None

    cross = corroborate(crossings)
    wedge = [_wedge(rows,flank,residual,off) for off in (np.arange(3,16,2),np.arange(4,17,2))]
    if all(p is not None for p in wedge) and np.linalg.norm(wedge[0]-wedge[1])<=4 and cross:
        middle = .5*(wedge[0]+wedge[1])
        agreement = np.linalg.norm(middle-cross[0])
        if agreement>6:
            return None
        return pose+.5*(middle+cross[0]),max(.5*agreement,cross[1],np.linalg.norm(wedge[0]-wedge[1])),"both"
    if cross:
        return pose+cross[0],cross[1],"optical_crossings"
    verified = corroborate(wedge)
    return (pose+verified[0],verified[1],"raw_wedge") if verified else None
