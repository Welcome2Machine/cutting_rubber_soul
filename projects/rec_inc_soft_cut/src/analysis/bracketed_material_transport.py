"""Reconstruct short original-surface address intervals with two measured anchors.

No address may be transported across a missing rate, a contact loss, or an
evidence cutoff. Returned addresses are in original-surface coordinate pixels.
"""
import numpy as np


def paired_observations(mmt, obt):
    """Read simultaneous absolute label and rate observations from a saved method pair."""
    for key in ('frames', 'times_s', 'depth_mm', 'um_per_px', 'baseline_s_px'):
        if not np.array_equal(mmt[key], obt[key], equal_nan=True):
            raise ValueError(f'MMT and OBT disagree on {key}')
    if not np.isfinite(mmt['baseline_s_px']) or not np.isfinite(mmt['um_per_px']) or mmt['um_per_px'] <= 0:
        raise ValueError('A finite landing coordinate and positive image scale are required')
    anchors = np.stack([np.where(z['transport_absolute_used'], z['absolute_s_px'], np.nan)
                        for z in (mmt, obt)])
    rates = np.stack([np.where(z['transport_velocity_used'], z['transport_fused_flux'], np.nan)
                      for z in (mmt, obt)])
    return anchors, rates


def _observation_arrays(times, anchors, rates, permitted, max_span_s, max_step_s, tolerance_px):
    times = np.asarray(times, dtype=float)
    anchors = np.asarray(anchors, dtype=float)
    rates = np.asarray(rates, dtype=float)
    permitted = np.asarray(permitted, dtype=bool)
    if (times.ndim != 1 or anchors.shape != (2, len(times)) or rates.shape != anchors.shape
            or permitted.shape != times.shape or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError('Expected two observation channels on one increasing time grid')
    if not all(np.isfinite(v) and v > 0 for v in (max_span_s, max_step_s, tolerance_px)):
        raise ValueError('Time and pixel tolerances must be finite and positive')
    return times, anchors, rates, permitted


def bracketed_addresses(times, anchors, rates, permitted, *, max_span_s=.24, max_step_s=.05, tolerance_px=1.):
    """Cross MMT positions with OBT rates and OBT positions with MMT rates.

    For an intervening frame, forward and backward integrations must close on
    the two observed endpoint labels. At least one method must supply such a
    bracket. Exact simultaneous anchors alone are handled by the existing
    same-frame check. Support bounds allow retrospective prefix truncation.
    """
    t, q, v, valid = _observation_arrays(times, anchors, rates, permitted, max_span_s, max_step_s, tolerance_px)
    lower = np.full_like(q, np.nan)
    upper = lower.copy()
    bracket = np.zeros_like(q, bool)
    stop = np.broadcast_to(np.arange(len(t)), q.shape).copy()
    start = stop.copy()
    for method in range(2):
        observed = np.flatnonzero(valid & np.isfinite(q[method]))
        lower[method, observed] = q[method, observed]
        upper[method, observed] = q[method, observed]
        other = v[1-method]
        for left, right in zip(observed[:-1], observed[1:]):
            region = slice(left, right+1)
            if (t[right]-t[left] > max_span_s+1.e-9 or not valid[region].all()
                    or not np.isfinite(other[region]).all()):
                continue
            dt = np.diff(t[region])
            if np.any(dt > max_step_s+1.e-9):
                continue
            integral = np.r_[0., np.cumsum(.5*(other[left:right]+other[left+1:right+1])*dt)]
            forward = q[method, left] + integral
            backward = q[method, right] - (integral[-1] - integral)
            if abs(forward[-1]-q[method, right]) > tolerance_px:
                continue
            # A shared endpoint takes the earlier bracket to limit future support.
            take = np.flatnonzero(~bracket[method, region])
            indices = left + take
            lower[method, indices] = np.minimum(forward[take], backward[take])
            upper[method, indices] = np.maximum(forward[take], backward[take])
            bracket[method, indices] = True
            start[method, indices] = left
            stop[method, indices] = right
    low = np.min(lower, axis=0)
    high = np.max(upper, axis=0)
    spread = high-low
    accepted = valid & bracket.any(axis=0) & np.isfinite(spread) & (spread <= tolerance_px+1.e-10)
    return dict(address_px=np.where(accepted, (low+high)/2, np.nan), spread_px=np.where(accepted, spread, np.nan),
                left_index=np.where(accepted, start.min(axis=0), -1), right_index=np.where(accepted, stop.max(axis=0), -1),
                bracket_count=bracket.sum(axis=0))


def cross_anchor_intervals(times, anchors, rates, permitted, *, max_span_s=.24,
                           max_step_s=.05, tolerance_px=1.):
    """Use consecutive observed locations, allowing the endpoint method to change.

    Both observation methods must contribute an endpoint and a measured velocity
    throughout the interval. Take the envelope of predictions from every
    endpoint observation transported with each velocity, in both directions.
    """
    t, locations, velocities, valid = _observation_arrays(
        times, anchors, rates, permitted, max_span_s, max_step_s, tolerance_px)
    n = len(t)
    address = np.full(n, np.nan)
    spread = np.full(n, np.nan)
    start = np.full(n, -1, dtype=int)
    stop = start.copy()
    observed = np.isfinite(locations)
    indices = np.flatnonzero(valid & observed.any(axis=0))
    for left, right in zip(indices[:-1], indices[1:]):
        interval = slice(left, right + 1)
        if not (observed[:, left] | observed[:, right]).all() or not valid[interval].all():
            continue
        dt = np.diff(t[interval])
        if t[right] - t[left] > max_span_s + 1.e-9 or np.any(dt > max_step_s + 1.e-9):
            continue
        speed = velocities[:, interval]
        if not np.isfinite(speed).all():
            continue
        delta = np.cumsum((speed[:, :-1] + speed[:, 1:]) * dt / 2, axis=1)
        distance = np.column_stack([np.zeros(2), delta])
        q_left = locations[observed[:, left], left]
        q_right = locations[observed[:, right], right]
        back = distance - distance[:, -1:]
        low = np.minimum(q_left.min() + distance.min(axis=0), q_right.min() + back.min(axis=0))
        high = np.maximum(q_left.max() + distance.max(axis=0), q_right.max() + back.max(axis=0))
        width = high - low
        if np.any(width > tolerance_px + 1.e-10):
            continue
        # A shared endpoint takes the preceding interval so prefix truncation
        # requires the earliest possible confirmation.
        take = np.flatnonzero(start[interval] < 0)
        output = take + left
        address[output] = (low[take] + high[take]) / 2
        spread[output] = width[take]
        start[output] = left
        stop[output] = right
    return dict(address_px=address, spread_px=spread, left_index=start, right_index=stop)


def verified_addresses(times, anchors, rates, permitted, *, max_span_s=.24,
                       max_step_s=.05, tolerance_px=1.):
    """Prefer the two-stream address check, using mixed endpoints for extra coverage."""
    options = dict(max_span_s=max_span_s, max_step_s=max_step_s, tolerance_px=tolerance_px)
    primary = bracketed_addresses(times, anchors, rates, permitted, **options)
    mixed = cross_anchor_intervals(times, anchors, rates, permitted, **options)
    first, second = primary['address_px'], mixed['address_px']
    has_first, has_second = np.isfinite(first), np.isfinite(second)
    conflict = has_first & has_second & (np.abs(first - second) > tolerance_px)
    valid = (has_first | has_second) & ~conflict
    result = {'variant': np.select([conflict, has_first, has_second],
               ['conflict', 'two_stream', 'mixed_endpoints'], default='unavailable')}
    for key in ('address_px', 'spread_px', 'left_index', 'right_index'):
        value = np.where(has_first, primary[key], mixed[key])
        result[key] = np.where(valid, value, -1 if key.endswith('index') else np.nan)
    return result
