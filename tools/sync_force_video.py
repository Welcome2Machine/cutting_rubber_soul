"""Align a single force trace and a 200 fps blade trajectory on their native clocks.

Run python -m tools.sync_force_video --help. Input CSVs use seconds, N and mm.
The offset maps video to force time. Contact independently tests clock drift.
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy.ndimage import median_filter


@dataclass
class Trace:
    time: np.ndarray
    value: np.ndarray
    source: dict
    frames: np.ndarray | None
    cues: dict


def _read_trace(path, channel, trial_id):
    path = Path(path)
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    names = reader.fieldnames or []
    video = channel == "blade_z_mm"
    required = {"time_s", channel} | ({"frame_id"} if video else set())
    if not required.issubset(names) or len(names) != len(set(names)):
        raise ValueError(f"{path.name}: expected unique headers including {sorted(required)}")
    rows = list(reader)
    if len(rows) < 3:
        raise ValueError(f"{path.name}: insufficient samples")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path.name}: uneven CSV row lengths")
    ids = {row[key].strip() for row in rows for key in ("case_id", "trial_id") if key in names}
    if trial_id is not None:
        ids.add(trial_id.strip())
    if len(ids) != 1 or "" in ids:
        raise ValueError(f"{path.name}: missing or inconsistent trial identity; check --trial-id")

    def numbers(key):
        arr = np.array([float(row[key]) for row in rows])
        if not np.isfinite(arr).all():
            raise ValueError(f"{path.name}: nonfinite {key}")
        return arr

    time = numbers("time_s")
    if np.any(np.diff(time) <= 0):
        raise ValueError(f"{path.name}: time_s must strictly increase")
    frames, cues = None, {}
    if video:
        frames = np.array([int(row["frame_id"]) for row in rows], dtype=np.int64)
        if frames[0] < 0 or np.any(np.diff(frames) <= 0):
            raise ValueError("Source frame IDs must be nonnegative and strictly increasing")
        for key in ("contact_visible", "contact_gap_mm", "rebound_green"):
            if key in names:
                # Empty annotations are unknown, never evidence of an event.
                arr = np.array([float(row[key]) if row[key].strip() else np.nan for row in rows])
                if np.isinf(arr).any() or (key != "contact_gap_mm" and
                        not np.isin(arr[~np.isnan(arr)], [0, 1]).all()):
                    raise ValueError(f"Invalid video cue {key}")
                cues[key] = arr
    source = dict(filename=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                  trial_id=ids.pop(), samples=len(time), columns=names,
                  time_unit="s", value_unit="mm" if video else "N")
    return Trace(time, numbers(channel), source, frames, cues)


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(edges[::2], edges[1::2]))  # half-open


def _nearest(t, value):
    right = min(int(np.searchsorted(t, value)), len(t)-1)
    return right-1 if right and value-t[right-1] < t[right]-value else right


def _event(trace, time, method, localization=0.):
    t = trace.time
    if not np.isfinite(time) or not t[0] <= time <= t[-1]:
        raise ValueError(f"{method} event outside the source clock")
    i = _nearest(t, time)
    gaps = np.diff(t[max(0, i-1):i+2])
    is_video = trace.frames is not None
    return dict(time_s=float(t[i] if is_video else time), method=method, sample_index=i,
                sample_time_s=float(t[i]), frame_id=int(trace.frames[i]) if is_video else None,
                uncertainty_s=float(max(.5 * max(gaps), localization)))


def _kink(t, y, guess, w):
    """Least-squares knot of two continuous straight segments on a fixed local window."""
    support = np.abs(t - guess) <= 2*w
    tt, yy = t[support] - guess, y[support]
    knots = tt[np.abs(tt) <= w]
    if len(tt) < 7 or not len(knots):
        return guess
    knots = knots[::max(1, int(np.ceil(len(knots)/101)))]
    best, error = guess, np.inf
    for knot in knots:
        if (tt < knot).sum() < 2 or (tt > knot).sum() < 2:
            continue
        design = np.column_stack((np.ones(len(tt)), tt, np.maximum(tt-knot, 0.)))
        residual = yy - design @ np.linalg.lstsq(design, yy, rcond=None)[0]
        score = residual @ residual
        if score < error:
            best, error = guess + knot, score
    return float(best)


def _mad(y):
    return 1.4826 * np.median(np.abs(y - np.median(y)))


def _motion_events(trace, depth, w):
    t = trace.time
    z = median_filter(depth, size=3, mode="nearest")
    left, right = np.maximum(t-w/2, t[0]), np.minimum(t+w/2, t[-1])
    speed = (np.interp(right,t,z) - np.interp(left,t,z)) / (right-left)
    noise = _mad(np.diff(depth, n=2)) / np.sqrt(6)
    limit = max(4*noise/w, .12*np.percentile(np.abs(speed), 95), 1e-10)
    loading = [(a,b) for a,b in _runs(speed > limit) if t[b-1]-t[a] >= w]
    near_peak = max(.06*np.ptp(z), w*np.percentile(np.abs(speed), 95))
    for a,b in _runs(speed < -limit):
        preceding = [(i,j) for i,j in loading if j <= a]
        if not preceding or t[b-1]-t[a] < w or z[a] < z.max()-near_peak:
            continue
        last = preceding[-1][1] - 1
        retract = _event(trace, _kink(t,z,t[a],w), "blade_reversal", w/2)
        hold = None
        if t[a]-t[last] > max(2*w, .08):
            hold = _event(trace, _kink(t,z,t[last],w), "blade_hold_onset", w/2)
        return retract, hold
    return None, None


def _video_cue(trace, key, *, before, after=-np.inf):
    if key not in trace.cues:
        return None
    arr = trace.cues[key]
    evidence = arr <= 0 if key == "contact_gap_mm" else arr == 1
    hits = np.flatnonzero(evidence & (trace.time > after) & (trace.time < before))
    if not len(hits):
        return None
    i = int(hits[0])
    # An already positive flag at the start cannot date the onset.
    prior = np.flatnonzero((trace.time[:i] >= after) & np.isfinite(arr[:i]) & ~evidence[:i])
    if not len(prior):
        return None
    return _event(trace, trace.time[i], key, trace.time[i]-trace.time[prior[-1]])


def _force_features(trace, w):
    t, raw = trace.time, trace.value
    f = median_filter(raw, size=3, mode="nearest")
    # The first short window must record the unloaded preload/baseline.
    pre = raw[t <= t[0] + min(2*w, .08*(t[-1]-t[0]))]
    base, sigma = np.median(pre), _mad(pre)
    span = max(0., np.percentile(f, 99) - base)
    gate = max(5*sigma, .007*span, 1e-10)
    contact = None
    for a,b in _runs(f > base+gate):
        if a and t[b-1]-t[a] >= w:
            contact = _event(trace, _kink(t,f,t[a],w), "force_rise", w/2)
            break
    delta = np.interp(t-w/2,t,f) - np.interp(t+w/2,t,f)
    threshold = max(7*sigma, .025*span, 1e-10)
    drops = []
    for a,b in _runs(delta > threshold):
        lo, hi = max(a-1,0), min(b+1,len(t)-1)
        if hi <= lo or f[lo] < base+gate:
            continue
        falls = f[lo:hi]-f[lo+1:hi+1]
        j = lo + int(np.argmax(falls))
        if f[j]-f[j+1] >= .4 * np.max(delta[a:b]):
            onset = .5*(t[j]+t[j+1])
        else:
            # Start of a rapid finite ramp, rather than its largest noisy derivative.
            onset = _kink(t, f, t[a], w)
        drops.append(_event(trace, onset, "rapid_force_drop", w/2))
    terminal = None
    if drops:
        last = drops[-1]
        after = f[t >= last["time_s"]]
        if len(after) and np.median(after[-max(1,len(pre)):]) <= base+max(gate, .15*span):
            terminal = last
    return f, contact, drops, terminal, sigma


def _force_hold(trace, f, guess, w, sigma):
    t = trace.time
    if guess-w <= t[0] or guess+w >= t[-1]:
        return None
    knot = _kink(t, f, guess, w)
    left = np.interp(knot,t,f) - np.interp(knot-w,t,f)
    right = np.interp(knot+w,t,f) - np.interp(knot,t,f)
    if left > max(3*sigma, 1e-10) and right < .45*left:
        return _event(trace, knot, "force_hold_kink_near_video_prediction", w/2)
    return None


def _override(trace, value, automatic):
    if value is None:
        return automatic
    if trace.frames is None:
        return _event(trace, value, "reviewed_force_time")
    i = np.searchsorted(trace.frames, value)
    if i == len(trace.frames) or trace.frames[i] != value:
        raise ValueError(f"Reviewed frame {value} is absent from the video trace")
    return _event(trace, trace.time[i], "reviewed_video_frame")


def _duration_check(retract, pair):
    if not all(pair.values()):
        return None
    durations = {k: retract[k]["time_s"]-v["time_s"] for k,v in pair.items()}
    if min(durations.values()) <= 0:
        raise ValueError("Contact/hold must precede withdrawal on each source clock")
    diff = durations["force"] - durations["video"]
    resolution = sum(v["uncertainty_s"] for v in (*pair.values(), *retract.values()))
    return dict(force_duration_s=durations["force"], video_duration_s=durations["video"],
                difference_ms=1000*diff, apparent_drift_ppm=1e6*diff/durations["video"],
                resolution_ms=1000*resolution, within_resolution=abs(diff) <= resolution)


def align(force, video, *, z_positive="up", window_s=.04,
          force_contact_s=None, force_hold_s=None, force_retract_s=None, force_drop_s=None,
          video_contact_frame=None, video_hold_frame=None, video_retract_frame=None,
          video_rebound_frame=None):
    """Return per-frame aligned columns and a JSON-compatible audit from two Trace inputs."""
    if force.source["trial_id"] != video.source["trial_id"]:
        raise ValueError("Force and video belong to different trials")
    if z_positive not in ("up", "down") or not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("Invalid blade axis or detector window")
    ft, vt = force.time, video.time
    fw, vw = (max(window_s, 3*np.median(np.diff(t))) for t in (ft, vt))
    depth_axis = video.value * (-1 if z_positive == "up" else 1)
    vr, vh = _motion_events(video, depth_axis, vw)
    filtered, fc, drops, fr, sigma = _force_features(force, fw)
    fr = _override(force, force_retract_s, fr)
    vr = _override(video, video_retract_frame, vr)
    if fr is None or vr is None:
        raise ValueError("Missing withdrawal anchor; review --force-retract-s or --video-retract-frame")
    retract = dict(force=fr, video=vr)
    offset = fr["time_s"] - vr["time_s"]
    vc = _video_cue(video, "contact_visible", before=vr["time_s"])
    if vc is None:
        vc = _video_cue(video, "contact_gap_mm", before=vr["time_s"])
    contact = dict(force=_override(force, force_contact_s, fc),
                   video=_override(video, video_contact_frame, vc))
    vh = _override(video, video_hold_frame, vh)
    fh = _force_hold(force, filtered, vh["time_s"]+offset, fw, sigma) if vh else None
    hold = dict(force=_override(force, force_hold_s, fh), video=vh)
    for side in retract:
        events = [p[side]["time_s"] for p in (contact, hold, retract) if p[side] is not None]
        if np.any(np.diff(events) <= 0):
            raise ValueError(f"Invalid contact/hold/retract order on {side} clock")
    checks = {key: _duration_check(retract, pair) for key,pair in (("contact",contact),("hold",hold))}
    primary_width = fr["uncertainty_s"] + vr["uncertainty_s"]
    error = primary_width + max((abs(check["difference_ms"])/1000
                                 for check in checks.values() if check), default=0.)
    for pair, check in ((contact,checks["contact"]), (hold,checks["hold"])):
        if check:
            error = max(error, abs(check["difference_ms"])/1000 +
                        sum(event["uncertainty_s"] for event in pair.values()))

    # The contact origin must lie inside the recording. Force-only origin is
    # conditional and supplies neither an independent drift check nor fit rows.
    vc, fc = contact["video"], contact["force"]
    origin = vc["time_s"] if vc else (fc["time_s"]-offset if fc else None)
    if origin is not None and not vt[0] <= origin <= vt[-1]:
        origin = None
    zero = np.interp(origin, vt, depth_axis) if origin is not None else np.nan
    mapped = vt + offset
    in_range = (mapped >= ft[0]) & (mapped <= ft[-1])
    if not np.any(in_range):
        raise ValueError("No common recorded time interval")
    t = mapped[in_range]
    right = np.clip(np.searchsorted(ft, t), 0, len(ft)-1)
    left = np.where(ft[right] == t, right, np.maximum(right-1,0))
    force_gaps = np.diff(ft) > 3 * np.median(np.diff(ft))
    force_segment = np.r_[0, np.cumsum(force_gaps)]
    supported = force_segment[left] == force_segment[right]
    fz = np.where(supported, np.interp(t, ft, force.value), np.nan)

    after_contact = fc["time_s"] if fc else (origin+offset if origin is not None else ft[0])
    candidates = [d for d in drops if after_contact < d["time_s"]
                  and d["time_s"] + d["uncertainty_s"] < fr["time_s"] - fr["uncertainty_s"]]
    drop = _override(force, force_drop_s, candidates[0] if candidates else None)
    rebound = _override(video, video_rebound_frame,
                        _video_cue(video, "rebound_green", before=vr["time_s"],
                                   after=origin if origin is not None else -np.inf))
    if drop and not after_contact < drop["time_s"] < fr["time_s"]:
        raise ValueError("Fracture force drop must be after contact and before withdrawal")
    if rebound and origin is not None and origin >= rebound["time_s"]:
        raise ValueError("Rebound must follow contact")
    if rebound and rebound["time_s"] >= vr["time_s"]:
        raise ValueError("Rebound must precede blade withdrawal")
    cutoff, difference, tolerance = None, None, None
    status = "missing_paired_evidence"
    if drop and rebound:
        difference = rebound["time_s"] + offset - drop["time_s"]
        tolerance = error + drop["uncertainty_s"] + rebound["uncertainty_s"]
        status = "discordant" if abs(difference) > tolerance else "corroborated"
        if status == "corroborated":
            cutoff = min(drop["time_s"]-drop["uncertainty_s"],
                         rebound["time_s"]+offset-error-rebound["uncertainty_s"])

    v = vt[in_range]
    phase = np.full(len(t), "loading" if origin is not None else "unknown", dtype="U10")
    if origin is not None:
        phase[v < origin] = "precontact"
    if vh:
        phase[v >= vh["time_s"]] = "hold"
    phase[v >= vr["time_s"]] = "unloading"
    contact_checked = checks["contact"] is not None and checks["contact"]["within_resolution"]
    clock_checked = contact_checked and all(
        c["within_resolution"] for c in checks.values() if c)
    fit = np.zeros(len(t), dtype=bool)
    if cutoff is not None and clock_checked:
        fit = (supported & np.isin(phase, ("loading", "hold"))
               & (ft[left] >= fc["time_s"]) & (ft[right] < cutoff))
    columns = dict(frame_id=video.frames[in_range], video_time_s=v, force_time_s=t,
                   time_from_retract_s=v-vr["time_s"], depth_mm=depth_axis[in_range]-zero,
                   blade_z_mm=video.value[in_range], force_z_n=fz, phase=phase,
                   force_segment_id=np.where(supported, force_segment[left], -1),
                   force_left_time_s=ft[left], force_right_time_s=ft[right], intact_for_fit=fit)
    audit = dict(schema="force-video-sync/1", trial_id=force.source["trial_id"],
                 sources=dict(force=force.source, video_trace=video.source),
                 acquisition=dict(nominal_video_fps=200, measured_video_fps=float(
                     np.median(np.diff(video.frames)/np.diff(vt))), blade_z_positive=z_positive,
                     detector_window_s=window_s, effective_force_window_s=fw, effective_video_window_s=vw),
                 anchors=dict(retract=retract, hold=hold, contact=contact),
                 clock=dict(model="force_time_s = video_time_s + offset_s", offset_s=offset,
                            duration_checks=checks, independent_contact_check_passed=contact_checked,
                            fit_clock_checks_passed=clock_checked,
                            estimate_scope=("anchors_and_duration_checks" if any(checks.values())
                                            else "withdrawal_localization_only"),
                            estimated_error_ms=1000*error, depth_uncertainty_mm=.2*error,
                            reference_speed_mm_s=.2, primary_resolution_ms=1000*primary_width,
                            uncertainty_basis="localization widths and observed anchor mismatch; event latency uncalibrated"),
                 depth_origin=dict(video_time_s=origin, source=("missing" if origin is None else
                                   "video_contact" if vc else "mapped_force_contact")),
                 fracture=dict(status=status, first_force_drop=drop, video_rebound=rebound,
                               discrepancy_s=difference, coincidence_limit_s=tolerance,
                               exclusive_safe_end_force_s=cutoff),
                 rows=dict(aligned=len(t), intact=int(fit.sum()), unsupported_force=int((~supported).sum())))
    return columns, audit


def resample_loading(columns, step_mm):
    """First loading crossings on a uniform depth grid inside verified, continuous support."""
    if not np.isfinite(step_mm) or step_mm <= 0:
        raise ValueError("Depth step must be positive and finite")
    indices = np.flatnonzero(columns["intact_for_fit"] & (columns["phase"] == "loading"))
    rows = []
    last_tick = -1
    if len(indices):
        frames = columns["frame_id"][indices]
        video_t = columns["video_time_s"]
        cadence = np.median(np.diff(video_t)/np.diff(columns["frame_id"])) if len(video_t)>1 else 0.
        breaks = (np.diff(frames) != 1) | (np.diff(indices) != 1) | (np.diff(video_t[indices]) > 1.5*cadence)
        breaks |= np.diff(columns["force_segment_id"][indices]) != 0
        for block in np.split(indices, np.flatnonzero(breaks)+1):
            depths = columns["depth_mm"][block]
            # Skip backwards jitter in chronological order; keep first crossings.
            ids = block[np.r_[True, depths[1:] > np.maximum.accumulate(depths[:-1])]]
            x = columns["depth_mm"][ids]
            start = max(last_tick+1, int(np.ceil(x[0]/step_mm)), 0)
            end = int(np.floor(x[-1]/step_mm))
            for tick in range(start, end+1):
                depth = tick*step_mm
                j = min(np.searchsorted(x,depth), len(ids)-1)
                i = j if x[j] == depth else max(0,j-1)
                # Use the actual samples bracketing the first upward crossing,
                # including any small backtrack immediately before that crossing.
                left = ids[j]-1 if i != j else ids[j]
                right = ids[j]
                bounds = [left, right]
                xp = columns["depth_mm"][bounds]
                rows.append((depth, np.interp(depth, xp, columns["force_time_s"][bounds]),
                             np.interp(depth, xp, columns["force_z_n"][bounds]),
                             columns["frame_id"][left], columns["frame_id"][right]))
                last_tick = tick
    fields = ("depth_mm", "force_time_s", "force_z_n", "left_frame_id", "right_frame_id")
    return {key: np.array([row[i] for row in rows], dtype=int if i >= 3 else float)
            for i,key in enumerate(fields)}


def _write_csv(path, columns):
    def cell(value):
        if isinstance(value, np.bool_):
            return int(value)
        return "" if isinstance(value, (float,np.floating)) and np.isnan(value) else value

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in zip(*columns.values()):
            writer.writerow([cell(v) for v in row])


def _fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return dict(filename=path.name, sha256=digest.hexdigest())


def _publish(stage, output, names):
    if not output.exists():
        stage.rename(output)
        return
    # Existing directories may contain source files. Exclusive create keeps
    # every existing file; the audit is the last file made visible.
    if any((output/name).exists() for name in names):
        raise FileExistsError(f"Result name already exists in {output}; choose another run directory")
    created = []
    try:
        for name in names:
            dest = output/name
            with (stage/name).open("rb") as source, dest.open("xb") as target:
                created.append(dest)
                shutil.copyfileobj(source, target)
    except BaseException:
        for dest in created:
            dest.unlink(missing_ok=True)
        raise


def sync_files(force_csv, video_csv, output, *, trial_id=None, source_video=None,
               source_force=None, source_flow=None, depth_step_mm=None, **anchors_and_settings):
    """Read native-clock CSVs, export separate derived files and return their audit."""
    force = _read_trace(force_csv, "force_z_n", trial_id)
    video = _read_trace(video_csv, "blade_z_mm", trial_id)
    columns, audit = align(force, video, **anchors_and_settings)
    for key, path in (("original_video", source_video), ("original_force_export", source_force),
                      ("original_optical_flow", source_flow)):
        if path is not None:
            audit["sources"][key] = _fingerprint(path)
    columns["trial_id"] = np.repeat(audit["trial_id"], len(columns["frame_id"]))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".align-", dir=output.parent) as tmp:
        stage = Path(tmp)/"bundle"
        stage.mkdir()
        _write_csv(stage/"aligned.csv", columns)
        mask = columns["intact_for_fit"]
        _write_csv(stage/"intact.csv", {k:v[mask] for k,v in columns.items()})
        np.savez_compressed(stage/"aligned.npz", **columns, source_force_time_s=force.time,
                            source_force_z_n=force.value, source_video_time_s=video.time,
                            source_frame_id=video.frames, source_blade_z_mm=video.value,
                            **{"source_"+k:v for k,v in video.cues.items()})
        names = ["aligned.csv", "aligned.npz", "intact.csv"]
        if depth_step_mm is not None:
            grid = resample_loading(columns, depth_step_mm)
            grid["trial_id"] = np.repeat(audit["trial_id"], len(grid["depth_mm"]))
            _write_csv(stage/"intact_depth.csv", grid)
            names.append("intact_depth.csv")
            audit["depth_grid"] = dict(step_mm=depth_step_mm, rows=len(grid["depth_mm"]),
                                       phase="loading", method="first supported upward crossing")
        audit["outputs"] = [_fingerprint(stage/name) for name in names]
        (stage/"sync_audit.json").write_text(json.dumps(
            audit, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
        _publish(stage, output, names+["sync_audit.json"])
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", dest="force_csv", required=True, help="CSV with time_s,force_z_n")
    parser.add_argument("--video", dest="video_csv", required=True, help="CSV with frame_id,time_s,blade_z_mm")
    parser.add_argument("--out", dest="output", required=True, help="Local derived result directory")
    parser.add_argument("--trial-id", help="Declared common acquisition ID; validated against embedded IDs")
    parser.add_argument("--source-video", help="Original recording to fingerprint in addition to the trajectory")
    parser.add_argument("--source-force", help="Original commercial export if the standard CSV was derived")
    parser.add_argument("--source-flow", help="Original optical-flow file used to derive the reviewed frame cues")
    parser.add_argument("--z-positive", choices=("up","down"), default="up", help="Blade z coordinate sign")
    parser.add_argument("--window-s", type=float, default=.04, help="Physical change-detection window")
    parser.add_argument("--depth-step-mm", type=float, help="Also export intact loading on a uniform depth grid")
    for event in ("contact","hold","retract","drop"):
        parser.add_argument(f"--force-{event}-s", type=float, help=f"Reviewed {event} on the force clock (s)")
    for event in ("contact","hold","retract","rebound"):
        parser.add_argument(f"--video-{event}-frame", type=int, help=f"Reviewed {event} source frame ID")
    try:
        audit = sync_files(**vars(parser.parse_args(argv)))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Alignment failed: {exc}\n")
    clock = audit["clock"]
    print(f"{audit['trial_id']}: video-to-force offset {clock['offset_s']:+.6f} s, "
          f"estimated uncertainty {clock['estimated_error_ms']:.2f} ms, "
          f"intact rows {audit['rows']['intact']}, fracture {audit['fracture']['status']}")


if __name__ == "__main__":
    main()
