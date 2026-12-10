"""A video-only extensometer for a near-vertical displacement discontinuity.

The fitted step is a local horizontal opening candidate. It is meaningful only
with texture on both sides and does not identify a crack by itself.
"""
import numpy as np


def _fit(matrix, response):
    coef, _, rank, singular = np.linalg.lstsq(matrix, response, rcond=None)
    if rank < matrix.shape[1] or singular[-1] < singular[0]/150.:
        return None
    residual = response-matrix@coef
    scale = max(.05, 1.4826*np.median(np.abs(residual-np.median(residual))))
    w = np.sqrt(np.minimum(1., (2.5*scale)/np.maximum(abs(residual), 1.e-10)))
    return np.linalg.lstsq(matrix*w[:, None], response*w, rcond=None)[0]


def opening_gauge(xy0, xy1, valid, folds, center):
    """Fit a smooth field and a field with a jump on complementary fixed-ID sets.

    The same held-out points evaluate both predictions. Return the signed step,
    its split disagreement, and cross-validated error reduction in pixels.
    """
    dx, dy = (xy0-center).T
    use = valid & (abs(dx) <= 36.) & (abs(dx) >= 2.) & (abs(dy) <= 11.5)
    if np.count_nonzero(use) < 22:
        return None
    x, y = dx[use]/36., dy[use]/11.5
    u = (xy1[use, 0]-xy0[use, 0]).astype(float)
    held = folds[use]
    side = x > 0
    if any(np.count_nonzero((held == k) & (side == s)) < 5 for k in (0, 1) for s in (0, 1)):
        return None
    if any(np.min(np.abs(x[side == s]))*36. > 11. for s in (0, 1)):
        return None
    smooth = np.column_stack([np.ones(len(x)), x, y, x*x, x*y, y*y])
    step = np.column_stack([smooth, side.astype(float)])
    jumps, residuals, controls = [], [], []
    for k in (0, 1):
        train = held == k
        base, split = _fit(smooth[train], u[train]), _fit(step[train], u[train])
        if base is None or split is None:
            return None
        jumps.append(split[-1])
        residuals.extend(np.abs(u[~train] - step[~train]@split))
        controls.extend(np.abs(u[~train] - smooth[~train]@base))
    err = float(np.median(residuals))
    null = float(np.median(controls))
    return (float(np.mean(jumps)), float(abs(jumps[0]-jumps[1])), null-err, null)


def consistent_opening(result, floor):
    jump, disagreement, gain, null = result
    return (np.isfinite(jump) and jump >= floor and disagreement <= max(.35, .4*jump)
            and gain >= max(.03, .15*null))


def persistent_cell_recoil(frames, xy, host, amplitude=.5):
    """Time the first persistent upward motion of the same material texture.

    A short plateau is allowed between compression and release. The reported
    event is the first visible up-motion exposure, not the compression peak.
    """
    frames=np.asarray(frames);p=np.asarray(xy,float)
    if (len(frames)<32 or p.ndim!=3 or p.shape[0]!=len(frames) or p.shape[1]<8 or p.shape[2]!=2
            or not np.isfinite(p).all() or np.any(np.diff(frames)!=1)):
        return None
    if np.min(np.ptp(p[np.searchsorted(frames, np.clip(host,frames[0],frames[-1]))],axis=0))<9.:
        return None
    y=p[:,:,1];best=None
    for i in np.flatnonzero((frames>=host-12)&(frames<=host+8)):
        if i<18 or i+12>=len(y):continue
        before=y[max(0,i-32):i-16]
        down=y[i]-np.median(before,axis=0)
        if np.median(down)<.25 or np.mean(down>=.1)<.60:continue
        up=y[i]-y[i:min(len(y),i+42)];middle=np.median(up,axis=1)
        seen=(middle>=.25)&(np.mean(up>=.10,axis=1)>=.70)
        released=(middle>=amplitude)&(np.mean(up>=.25,axis=1)>=.70)
        strong=np.flatnonzero(released[:-8]&released[8:]); marks=np.flatnonzero(seen[:-8]&seen[1:-7]&seen[2:-6]&seen[8:])
        if not len(marks) or not len(strong):continue
        mark=marks[0];after=strong[strong>=mark]
        if not len(after):continue
        # Require the local trajectory to have peaked before the marked rise.
        if np.min(middle[:mark+1])<-.12:continue
        stop=int(after[0]+8);row=(int(frames[i+mark]),int(frames[i+stop]),int(frames[i]),float(middle[stop]))
        if best is None or row[:2]<best[:2]:best=row
    return best
