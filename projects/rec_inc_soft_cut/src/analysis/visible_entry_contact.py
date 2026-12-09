"""Observe the original rubber surface at a specified point in the image.

The target may be the registered apex or the visible blade-flank entry.
They are distinct observables. All coordinates, distances and addresses are
in image pixels. Fixed material IDs and their observation masks come from the
loading replay. Keeping a material ID through occlusion is insufficient evidence.
"""
from __future__ import annotations

import numpy as np
from .contact_material_mapping import local_material_map


def surface_address(reference, point):
    xy = np.asarray(reference["boundary_xy"], float)
    stations = np.asarray(reference["surface_s_px"], float)
    delta = np.diff(xy, axis=0)
    length2 = np.sum(delta * delta, axis=1)
    if not np.all(length2 > 0):
        raise ValueError("Reference surface contains duplicate positions")
    alpha = np.clip(np.sum((point - xy[:-1]) * delta, axis=1) / length2, 0., 1.)
    foot = xy[:-1] + alpha[:, None] * delta
    k = np.argmin(np.sum((point - foot) ** 2, axis=1))
    if (k == 0 and alpha[k] == 0) or (k == len(delta)-1 and alpha[k] == 1):
        return np.nan, np.nan
    s = stations[k] + alpha[k] * (stations[k+1] - stations[k])
    depth = (point - foot[k]) @ reference["inward_normal"]
    return float(s), float(depth)


def measured_skin(reference, seeds, stations, layers, current, valid):
    """Continue at most the known subpixel/first-layer offset to the surface.

    An observed shallowest ID and two observed interior partners are needed.
    Omitting a station splits the path. No gap is closed in space or time.
    """
    boundary = reference["boundary_xy"]
    normal = reference["inward_normal"]
    skin = np.full((len(boundary), 2), np.nan)
    for k in np.unique(stations[valid & (layers == 0)]):
        if k < 0 or k >= len(boundary):
            continue
        ids = np.flatnonzero(valid & (stations == k) & (layers >= 0) & (layers <= 3))
        if len(ids) < 3:
            continue
        depth = (seeds[ids] - boundary[k]) @ normal
        if depth.min() > 3. or np.ptp(depth) < 8.:
            continue
        design = np.column_stack((np.ones(len(ids)), depth))
        fit = np.linalg.lstsq(design, current[ids], rcond=None)[0]
        residual = np.linalg.norm(design @ fit - current[ids], axis=1)
        if residual.max() <= 1.8 and .12 < np.linalg.norm(fit[1]) < 6.:
            skin[k] = fit[0]
    return skin


def near_skin_path(skin, stations, point, maximum_gap=4.):
    """Require bracketing, a unique material address and a contiguous local path."""
    if not np.isfinite(point).all():
        return None
    edges = np.diff(skin, axis=0)
    length2 = np.sum(edges * edges, axis=1)
    pitch = np.diff(stations)
    valid = (length2 > (.15 * pitch)**2) & (length2 < (5 * pitch)**2)
    alpha = np.full(len(edges), np.nan)
    alpha[valid] = np.sum((point - skin[:-1][valid]) * edges[valid], axis=1) / length2[valid]
    feet = skin[:-1] + alpha[:, None] * edges
    distances = np.linalg.norm(feet-point, axis=1)
    use = np.flatnonzero(valid & (alpha >= 0) & (alpha <= 1) & (distances <= maximum_gap))
    if not len(use):
        return None
    k = use[np.argmin(distances[use])]
    addresses = stations[use] + alpha[use] * pitch[use]
    if np.ptp(addresses) > 1.5 * np.median(pitch):
        return None
    lo = hi = k
    while lo > 0 and valid[lo-1]:
        lo -= 1
    while hi+1 < len(valid) and valid[hi+1]:
        hi += 1
    return dict(foot=feet[k], address=float(stations[k]+alpha[k]*pitch[k]),
                gap=float(distances[k]), path=skin[lo:hi+2].copy(), first_station=int(lo),
                last_station=int(hi+1))


def entry_material_address(reference, seeds, current, valid, target, *, radii=(28., 42.)):
    """One-sided near-field inverse estimate, conditional on a visible entry.

    The caller must select the rubber branch on the exposed side of the blade.
    Independent radii, held-out sectors, hull distance and original normal
    depth bound the estimate. State 1 denotes local material extrapolation,
    never direct observation of the embedded apex.
    """
    if not np.isfinite(target).all():
        return None
    candidates = []
    for radius in radii:
        fit = local_material_map(seeds, current, valid, target, radius=radius,
                                 max_extrapolation_px=10., max_heldout_residual_px=3.,
                                 max_fit_residual_px=2.5)
        if not fit["valid"]:
            return None
        s, depth = surface_address(reference, fit["reference_xy"])
        if not np.isfinite(s) or abs(depth) > 6.:
            return None
        candidates.append((s, depth, fit["heldout_residual_px"]))
    values = np.asarray(candidates)
    if np.ptp(values[:,0]) > 5.:
        return None
    return dict(address=float(np.mean(values[:,0])), reference_depth=float(np.mean(values[:,1])),
                scale_spread=float(np.ptp(values[:,0])), holdout_px=float(np.max(values[:,2])))
