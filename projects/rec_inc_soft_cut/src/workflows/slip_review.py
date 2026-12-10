"""Qualify published MMT/OBT curves on a common stroke and frozen near-contact cohort."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.io import sha, write_json


def at_depth(depth, value, valid, target, max_span=.025):
    """Keep source order. A missing intervening sample breaks interpolation."""
    exact = np.flatnonzero(valid & np.isclose(depth, target, atol=1e-5, rtol=0))
    if len(exact):
        i = exact[0]
        return float(value[i]), i, i
    step = np.diff(depth)
    bracket = np.flatnonzero(valid[:-1] & valid[1:] & (depth[:-1] < target)
                             & (depth[1:] > target) & (step > 0) & (step <= max_span))
    if len(bracket):
        i = bracket[0]
        return float(np.interp(target, depth[i:i+2], value[i:i+2])), i, i+1
    return np.nan, None, None


def near_quality(retention, contact, turn, threshold):
    rows = retention.set_index('source_frame_zero_based')
    if not np.array_equal(rows.index, np.arange(len(rows))) or not (0 <= contact < turn < len(rows)):
        raise ValueError('Native retention must cover the full ordered exposure sequence')
    base = rows.fixed_contact_near_ids
    measured = rows.fixed_contact_near_measured
    if base.nunique() != 1 or base.iloc[0] <= 0 or not measured.between(0, base).all():
        raise ValueError('Invalid fixed near-contact cohort or observation count')
    fraction = measured / base
    loading = fraction.loc[contact:turn]
    lost = loading[loading < threshold]
    return dict(near_ids=int(base.iloc[0]), whole_near_min=float(fraction.min()),
                min_frame=int(fraction.idxmin()), loading_near_min=float(loading.min()),
                first_bad_loading_frame=int(lost.index[0]) if len(lost) else None,
                quarantine=bool(fraction.min() < threshold))


def read_evidence(path):
    """A matching name requires a supplied record; a matching zero needs its own evidence."""
    if path is None:
        return {}
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {'trial','force_file','force_zero_note','onset_file','dc_lower_mm','onset_zero_note'}
    if not required.issubset(rows) or rows.trial.duplicated().any() or rows.trial.str.strip().eq('').any():
        raise ValueError('Need one exact trial per row and the documented evidence columns')
    evidence = {}
    for row in rows.to_dict('records'):
        for key in ('force_file','onset_file'):
            if not row[key]:
                continue
            p = (path.parent / row[key]).resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
            row[key + '_sha256'] = sha(p)
        if row['dc_lower_mm']:
            if not row['onset_file'] or not row['onset_zero_note'].strip():
                raise ValueError('Onset requires an independent trial record and a common travel-zero note')
            lower = float(row['dc_lower_mm'])
            if not np.isfinite(lower) or lower <= 0:
                raise ValueError('Onset lower bound must be positive and finite')
            row['dc_lower_mm'] = lower
        evidence[row['trial']] = row
    return evidence


def address_updates(frames, times, amount_px, qualified, flux, rate_used, address_used, threshold_px=4.):
    """Screen large address corrections against same-interval signed flux, in native pixels.

    Both adjacent frames must carry qualified SA and a measured rate. The 4 px
    default mirrors the absolute-position RMS tolerance; this is a review flag,
    not a rejection test or an estimate of the true material velocity.
    """
    slip_step = np.diff(amount_px)
    from_rate = .5 * (flux[:-1] + flux[1:]) * np.diff(times)
    discrepancy = slip_step - from_rate
    comparable = qualified[:-1] & qualified[1:] & rate_used[:-1] & rate_used[1:] & address_used[1:]
    idx = np.flatnonzero(comparable & np.isfinite(discrepancy) & (np.abs(discrepancy) > threshold_px))
    return [dict(left_frame=int(frames[i]),right_frame=int(frames[i+1]),
                 correction_px=float(discrepancy[i]),change_px=float(slip_step[i]),
                 integrated_rate_px=float(from_rate[i]),address_resumed=not bool(address_used[i])) for i in idx]


def review(batch, out, *, evidence_path=None, threshold=.35, targets=(.2,.5,.7)):
    if not 0 < threshold <= 1 or not targets or not np.isfinite(targets).all() or min(targets) <= 0:
        raise ValueError('Invalid near fraction or target depths')
    batch, out = Path(batch), Path(out)
    summary = pd.read_csv(batch/'trial_summary.csv').set_index('trial')
    series = pd.read_csv(batch/'slip_all.csv')
    if (not summary.index.is_unique or set(series.trial) != set(summary.index)
            or series.duplicated(['trial','method','source_frame']).any()):
        raise ValueError('Mismatch between trial list and source exposures')
    evidence = read_evidence(Path(evidence_path) if evidence_path else None)
    detail, quality, ledger, artifacts, corrections = [],[],[],{},[]
    for trial in sorted(set(summary.index) | set(evidence)):
        entry = evidence.get(trial,{})
        has_video = trial in summary.index
        has_force = bool(entry.get('force_file'))
        dc = entry.get('dc_lower_mm') or np.nan
        ledger.append(dict(trial=trial,video=has_video,force_status='provided' if has_force else
                           'unlisted' if evidence_path else 'manifest_not_received',
                           same_id_force_and_video=(has_video and has_force) if evidence_path else None,
                           force_zero_documented=bool(entry.get('force_zero_note','').strip()) if has_force else None,
                           **{k:v for k,v in entry.items() if k!='trial'}))
        if not has_video:
            continue
        s = summary.loc[trial]
        path = batch/'cases'/trial/'retention_by_frame.csv'
        retention = pd.read_csv(path)
        artifacts[trial] = dict(retention_sha256=sha(path),video_sha256=s.input_sha256)
        q = near_quality(retention,int(s.contact_frame),int(s.turn_frame),threshold)
        if not np.isclose(q['whole_near_min'],s.near_min_fraction):
            raise ValueError(f'{trial}: published near cohort differs')
        quality.append(dict(trial=trial,**q))
        by_method = series[series.trial == trial].groupby('method')
        if set(by_method.groups) != {'mmt','obt'}:
            raise ValueError(f'{trial}: both estimator grids are required')
        for method, part in by_method:
            part = part.sort_values('source_frame')
            fr = part.source_frame.to_numpy(dtype=int)
            d = part.depth_mm.to_numpy()
            val = part.sliding_amount_um.to_numpy()
            native = part.qualified.to_numpy()
            if (not np.isin(native,[0,1]).all() or not np.array_equal(native.astype(bool),np.isfinite(val))
                or fr[0]!=s.contact_frame or fr[-1]!=s.turn_frame or np.any(np.diff(fr)<=0)
                or not np.allclose(part.camera_time_s,retention.camera_time_s.to_numpy()[fr])):
                raise ValueError(f'{trial}/{method}: invalid loading grid or source qualification')
            raw = native.astype(bool)
            observed = batch/'cases'/trial/'loading_replay'/trial/(method+'.npz')
            with np.load(observed,allow_pickle=False) as obs:
                np.testing.assert_array_equal(fr,obs['frames'])
                np.testing.assert_allclose(val[raw],obs['offset_um'][raw],atol=1e-7)
                scale = float(obs['um_per_px'])
                if not np.isclose(scale,s.scale_um_px):
                    raise ValueError('Spatial scale differs from the trial summary')
                events = address_updates(fr,obs['times_s'],val/scale,raw,obs['transport_fused_flux'],
                                         obs['transport_velocity_used'],obs['transport_absolute_used'])
                for event in events:
                    i = int(np.searchsorted(fr,event['right_frame']))
                    near = retention.iloc[fr[i]]
                    corrections.append(dict(trial=trial,method=method,depth_mm=d[i],
                        near_fraction=near.fixed_contact_near_measured/near.fixed_contact_near_ids,**event))
            artifacts[trial][method+'_sha256'] = sha(observed)
            prefix = raw if q['first_bad_loading_frame'] is None else raw & (fr < q['first_bad_loading_frame'])
            reviewed_prefix = prefix & (fr < events[0]['right_frame']) if events else prefix
            cross = np.flatnonzero(d >= dc) if np.isfinite(dc) else []
            stop = int(cross[0]) if len(cross) else len(d)
            for policy, valid in [('published',raw),('loading_prefix',prefix),('reviewed_prefix',reviewed_prefix),
                                  ('whole_trial',np.zeros_like(raw) if q['quarantine'] else raw)]:
                def add(key, target, value, i, j):
                    upper = d[j] if j is not None else np.nan
                    pre = bool(np.isfinite(dc) and j is not None and j < stop and np.isfinite(upper) and upper < dc)
                    detail.append(dict(trial=trial, angle_deg=int(s.angle_deg), group=s.group.upper(), method=method,
                       policy=policy,anchor=key,depth_mm=target,slip_um=value,
                       support='missing' if i is None else 'observed' if i==j else 'adjacent',
                       left_frame=fr[i] if i is not None else None,right_frame=fr[j] if j is not None else None,
                       prefracture_confirmed=pre,dc_lower_mm=dc,
                       distance_to_dc_mm=dc-target if np.isfinite(dc) and np.isfinite(target) else np.nan))
                for target in targets:
                    value, lo, hi = at_depth(d,val,valid,target)
                    add(f'{target:.2f}',target,value,lo,hi)
                # Stop at first crossing (including excursions); no post-onset re-entry.
                eligible = np.flatnonzero(valid[:stop] & np.isfinite(d[:stop]) & (d[:stop] < dc))
                j = int(eligible[-1]) if len(eligible) else None
                add('dc_minus',d[j] if j is not None else np.nan,val[j] if j is not None else np.nan,j,j)
    out.mkdir(parents=True, exist_ok=True)
    records = pd.DataFrame(detail)
    records.to_csv(out/'checkpoints.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'quality.csv',index=False)
    pd.DataFrame(ledger,columns=['trial','video','force_status','same_id_force_and_video','force_zero_documented',
        'force_file','force_file_sha256','force_zero_note','onset_file','onset_file_sha256',
        'dc_lower_mm','onset_zero_note']).to_csv(out/'evidence_ledger.csv',index=False)
    pd.DataFrame(corrections,columns=['trial','method','depth_mm','near_fraction','left_frame','right_frame',
        'correction_px','change_px','integrated_rate_px','address_resumed']).to_csv(out/'address_updates.csv',index=False)
    counts = records.groupby(['policy','anchor','method']).slip_um.agg(['count','size']).reset_index()
    counts.to_csv(out/'coverage.csv',index=False)
    write_json(out/'provenance.json',dict(threshold=threshold,targets=list(targets),native=artifacts,
               series_sha256=sha(batch/'slip_all.csv'),summary_sha256=sha(batch/'trial_summary.csv'),
               evidence_sha256=sha(evidence_path) if evidence_path else None))
    return counts


def transport_review(argv):
    from src.analysis.bracketed_material_transport import verified_addresses, paired_observations
    from src.analysis.reference_slip_check import reference_distances

    parser=argparse.ArgumentParser(description='Verify surface transport between observed contact addresses.')
    for name in ('mmt','obt','surface','window','out'):
        parser.add_argument('--'+name, type=Path, required=True,
                            help='CSV with one row per source frame and a boolean eligible flag' if name=='window' else None)
    parser.add_argument('--material-landing-s-px',type=float,
                        help='Independently reconstructed original material coordinate at first contact, in pixels')
    args=parser.parse_args(argv)
    window=pd.read_csv(args.window)
    flags=window['eligible']
    if flags.isna().any() or not flags.isin([True,False]).all():
        raise ValueError('The eligible flag must be boolean on every row')
    with np.load(args.mmt) as mmt,np.load(args.obt) as obt,np.load(args.surface) as surface:
        anchors,rates=paired_observations(mmt,obt)
        frames=mmt['frames']
        if not np.array_equal(frames,window.frame):raise ValueError('Window must match the ordered MMT/OBT source frames')
        result=verified_addresses(mmt['times_s'],anchors,rates,flags.to_numpy(dtype=bool))
        s=result['address_px'];scale=float(mmt['um_per_px']);origin=float(mmt['baseline_s_px'])
        arc,chord=reference_distances(surface['surface_s_px'],surface['boundary_xy'],origin,s,surface['station_pitch_px'])
        ok=np.isfinite(s)
        out=pd.DataFrame(dict(frame=frames,depth_mm=mmt['depth_mm'],eligible=flags,address_px=s,variant=result['variant'],
            geometric_landing_s_px=origin,
            signed_original_arc_um=arc*scale,original_chord_distance_um=chord*scale,spread_px=result['spread_px'],
            start_frame=np.where(ok,frames[result['left_index'].clip(0)],np.nan),
            end_frame=np.where(ok,frames[result['right_index'].clip(0)],np.nan)))
        if args.material_landing_s_px is not None:
            location=args.material_landing_s_px
            stations=surface['surface_s_px']
            if not np.isfinite(location) or not stations[0]<=location<=stations[-1]:
                parser.error('The material landing must be on the observed original surface')
            material_arc,material_chord=reference_distances(stations,surface['boundary_xy'],location,s,surface['station_pitch_px'])
            out['material_landing_s_px']=location
            out['measured_landing_arc_um']=material_arc*scale
            out['measured_landing_chord_um']=material_chord*scale
    args.out.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.out,mode='x',index=False)
    print(f'{int(ok.sum())} supported material addresses in {len(out)} frames')


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv and argv[0]=='transport':return transport_review(argv[1:])
    p=argparse.ArgumentParser(description=__doc__,epilog='Use slip-review transport --help for the short-window address check.')
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--evidence',type=Path,help='Trial-keyed register with force/onset input paths and zero notes')
    p.add_argument('--near-threshold',type=float,default=.35)
    a=p.parse_args(argv)
    print(review(a.batch,a.out,evidence_path=a.evidence,threshold=a.near_threshold).to_string(index=False))
