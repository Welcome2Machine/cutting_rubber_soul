"""Summarize traceable force, contact, work and surface-field data without interpolating histories."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

KEYS = ('angle_deg','Gv_over_Ginf','alpha_eq','radius_um','surface_um','drop_s_mm','mirror_mesh')
GRID = (0.,.25,.5,.7)


def read_csv(path):
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def as_number(value):
    return float(value) if value not in (None,'') else None


def difference(a,b):
    return a-b if a is not None and b is not None else None


def relative(a,b):
    den = abs(a)+abs(b)
    return 2*(a-b)/den if den else None


def factor_key(meta, omit=()):
    return tuple(meta[k] if k=='mirror_mesh' else float(meta[k]) for k in KEYS if k not in omit)


def groups(meta):
    pairs = defaultdict(dict)
    for name,m in meta.items():
        group = pairs[factor_key(m)]
        if m['condition'] in group:
            raise ValueError('Two cases have identical physical comparison factors')
        group[m['condition']] = name
    return [g for _,g in sorted(pairs.items())]


def common_forces(meta, traces):
    rows, coverage = [], []
    for g in groups(meta):
        dry,wet = g.get('DRY'),g.get('LUB')
        shared = sorted(traces[dry].keys() & traces[wet].keys()) if dry and wet else []
        coverage.append(dict(dry_case=dry,wet_case=wet,common_count=len(shared),
                             last_common_mm=shared[-1] if shared else None,
                             status='matched' if shared else 'no_matched_condition'))
        for d in shared:
            a,b = traces[dry][d],traces[wet][d]
            if abs(float(a['depth_mm'])-float(b['depth_mm']))>1e-10:
                raise ValueError('Mismatched depths in pairing')
            rows.append(dict(dry_case=dry,wet_case=wet,depth_mm=d,dry_checkpoint_sha256=a['checkpoint_sha256'],
                wet_checkpoint_sha256=b['checkpoint_sha256'],dry_Fz_N=a['Fz_N'],wet_Fz_N=b['Fz_N'],
                dry_Fy_N=a['Fy_N'],wet_Fy_N=b['Fy_N'],delta_Fz_N=float(a['Fz_N'])-float(b['Fz_N']),
                delta_Fy_N=float(a['Fy_N'])-float(b['Fy_N'])))
    return rows,coverage


def curvature(meta,traces,archive):
    from tools.replay_intact_drivers import csv_from_zip
    from tools.summarize_intact_mechanisms import Case, slopes
    original = {r['case_id']:r for r in csv_from_zip(archive,'force_slopes.csv')}
    results = {}
    for name,m in meta.items():
        rows = traces[name]
        c = Case(name,dict(angle_deg=int(m['angle_deg']),condition=m['condition'],ratio=float(m['Gv_over_Ginf']),
                          group=m['group'],target_mm=float(m['target_mm'])))
        c.forces = {d:(float(r['Fz_N']),float(r['Fy_N'])) for d,r in rows.items()}
        recalculated = slopes(c)
        out = dict(case_id=name,**{k:m[k] for k in (*KEYS,'condition','source','target_mm','audited_mm',
            'accepted','rejected','solve','audit','max_positive_L2_N','min_J','result_sha256','audit_sha256')})
        for k in ('k1_N_per_mm','k2_N_per_mm','rk'):
            out[k] = recalculated[k]
            ref = as_number(original[name][k])
            if ref is None or out[k] is None:
                if ref != out[k]:
                    raise ValueError(f'{name} missing {k}')
            else:
                np.testing.assert_allclose(ref,out[k],rtol=1e-12,atol=1e-12)
        for d,label in zip(GRID,('0','025','050','070')):
            data = rows.get(d,{})
            for k in ('Fz_N','Fy_N','checkpoint_sha256'):
                out[k+'_'+label] = data.get(k)
        out['shape'] = ('insufficient_depth' if out['rk'] is None else
                        'later_steeper' if out['rk']>1 else 'later_shallower' if out['rk']<1 else 'equal')
        results[name] = out
    effects = []
    for name,row in results.items():
        for factor,base in [('Gv_over_Ginf',.9424/.1064),('alpha_eq',2.)]:
            if np.isclose(float(row[factor]),base):
                continue
            match = [o for o in results.values() if o['condition']==row['condition']
                     and factor_key(row,(factor,))==factor_key(o,(factor,)) and np.isclose(float(o[factor]),base)]
            if len(match)>1:
                raise ValueError('Ambiguous single-factor control')
            if not match:
                continue
            ref = match[0]
            item = dict(case_id=name,reference_case=ref['case_id'],factor=factor,value=row[factor],reference_value=base,
                        rk=row['rk'],reference_rk=ref['rk'],delta_rk=difference(row['rk'],ref['rk']),
                        crosses_one=(row['rk']-1)*(ref['rk']-1)<0 if None not in (row['rk'],ref['rk']) else None)
            for label in ('0','025','070'):
                key = 'checkpoint_sha256_'+label
                item[key],item['reference_'+key] = row[key],ref[key]
            effects.append(item)
    return results,effects


def spans(row,key):
    return json.loads(row[key+'_S_intervals_mm'])


def interval_shifts(a,b):
    # Differences of every tied peak interval. No arbitrary representative.
    intervals = sorted((al-bh,ah-bl) for al,ah in a for bl,bh in b)
    merged = []
    for lo,hi in intervals:
        if merged and lo<=merged[-1][1]+1e-12:
            merged[-1][1] = max(merged[-1][1],hi)
        else:
            merged.append([lo,hi])
    return json.dumps(merged,separators=(',', ':'),allow_nan=False)


def field_tables(meta,root,names):
    from tools.intact_surface_fields import EVENTS, QUANTITIES
    from tools.summarize_intact_mechanisms import depth_key
    field,states,asym,pair_peaks,event,unavailable = {},[],[],[],[],[]
    for name in names:
        target = root/name
        work = read_csv(target/'work.csv')
        peakrows,regionrows = read_csv(target/'peaks.csv'),read_csv(target/'regions.csv')
        by_depth = {depth_key(r['depth_mm']):r for r in work}
        peaks = {(depth_key(r['depth_mm']),r['domain'],int(r['projection_branch']),r['side']):r for r in peakrows}
        region = {(depth_key(r['depth_mm']),r['center'],int(r['projection_branch']),int(r['multiple_R'])):r for r in regionrows}
        requests = read_csv(target/'requests.csv')
        branches_at = defaultdict(list)
        for (depth,center,branch,multiple) in region:
            if center=='pole_projection' and multiple==2:
                branches_at[depth].append(branch)
        case = dict(work=by_depth,peaks=peaks,regions=region,requests=requests,branches_at=branches_at)
        field[name] = case
        for (d,domain,branch,side),r in peaks.items():
            if side!='all':
                continue
            left,right = peaks[d,domain,branch,'left'],peaks[d,domain,branch,'right']
            for k in QUANTITIES:
                lval = as_number(left[k+'_max'])
                rval = as_number(right[k+'_max'])
                asym.append(dict(case_id=name,depth_mm=d,checkpoint_sha256=r['checkpoint_sha256'],
                    domain=domain,projection_branch=branch,quantity=k,peak=as_number(r[k+'_max']),
                    peak_S_intervals_mm=r[k+'_S_intervals_mm'],left_peak=lval,right_peak=rval,
                    left_S_intervals_mm=left[k+'_S_intervals_mm'],right_S_intervals_mm=right[k+'_S_intervals_mm'],
                    asym_right_minus_left=(relative(rval,lval)/2 if lval is not None and rval is not None and abs(lval)+abs(rval)>0 else None)))
        for request in requests:
            if request['relation']=='outside':
                unavailable.append(dict(case_id=name,request=request['request'],target_mm=request['target_depth_mm'],
                                        last_mm=work[-1]['depth_mm'],last_sha256=work[-1]['checkpoint_sha256']))
                continue
            d = depth_key(request['depth_mm'])
            # Each pole-projection branch has a separate row if the material projection is tied.
            for branch in branches_at[d]:
                row = dict(by_depth[d],request=request['request'],requested_mm=request['target_depth_mm'],
                           relation=request['relation'],projection_branch=branch)
                for domain,b in [('surface',0),('near5R',branch)]:
                    for side in ('all','left','right'):
                        pk = peaks[d,domain,b,side]
                        for k in QUANTITIES:
                            prefix = domain+'_'+side+'_'+k
                            row[prefix] = pk[k+'_max']
                            row[prefix+'_S_mm'] = pk[k+'_S_intervals_mm']
                for center,b in [('fixed',0),('pole_projection',branch)]:
                    for m in (2,5):
                        rr = region[d,center,b,m]
                        for k in ('W_mean_MPa','W_max_MPa','center_S_minus_S0_mm'):
                            row[f'{center}_{m}R_'+k] = rr[k]
                states.append(row)
    for g in groups(meta):
        a,b = g.get('DRY'),g.get('LUB')
        if a not in field or b not in field:
            continue
        ca,cb = field[a],field[b]
        for (d,domain,ba,side),ra in ca['peaks'].items():
            if d not in cb['work']:
                continue
            # Surface-wide peaks or every branch pair in the local 5R comparison.
            branches = [0] if domain=='surface' else cb['branches_at'][d]
            for bb in branches:
                rb = cb['peaks'][d,domain,bb,side]
                for k in QUANTITIES:
                    aa,ab = as_number(ra[k+'_max']),as_number(rb[k+'_max'])
                    pair_peaks.append(dict(dry_case=a,wet_case=b,depth_mm=d,domain=domain,side=side,
                        dry_branch=ba,wet_branch=bb,quantity=k,dry_peak=aa,wet_peak=ab,
                        wet_minus_dry=difference(ab,aa),wet_minus_dry_peak_S_intervals_mm=interval_shifts(spans(rb,k),spans(ra,k)),
                        dry_checkpoint_sha256=ra['checkpoint_sha256'],wet_checkpoint_sha256=rb['checkpoint_sha256']))
        if int(meta[a]['angle_deg'])!=33:
            continue
        dry_rows = [r for r in states if r['case_id']==a and r['request']=='dry_event']
        wet_rows = [r for r in states if r['case_id']==b and r['request']=='lub_event']
        metrics = ['surface_all_lambda_s','surface_all_sigma1_MPa','near5R_all_lambda_s','near5R_all_sigma1_MPa',
                   *[f'{center}_{m}R_{kind}_MPa' for center in ('pole_projection','fixed')
                     for m in (2,5) for kind in ('W_mean','W_max')],'Fz_N','Fy_N','W_fric_Nmm','W_fric_tool_Nmm']
        for dry,wet in product(dry_rows,wet_rows):
            for k in metrics:
                x,y = float(dry[k]),float(wet[k])
                event.append(dict(dry_case=a,wet_case=b,dry_target_mm=EVENTS['dry_event'],wet_target_mm=EVENTS['lub_event'],
                    dry_relation=dry['relation'],wet_relation=wet['relation'],dry_depth_mm=dry['depth_mm'],wet_depth_mm=wet['depth_mm'],
                    dry_branch=dry['projection_branch'],wet_branch=wet['projection_branch'],quantity=k,dry_value=x,wet_value=y,
                    wet_minus_dry=y-x,signed_relative_wet_minus_dry=relative(y,x),
                    dry_checkpoint_sha256=dry['checkpoint_sha256'],wet_checkpoint_sha256=wet['checkpoint_sha256']))
    return states,asym,pair_peaks,event,unavailable,field


def threshold_checks(fields,events):
    """Use each measured dry bracket as a candidate level, then test both histories."""
    results=[]
    unique={(r['dry_case'],r['wet_case'],r['dry_depth_mm'],r['dry_relation'],r['quantity'],r['dry_value'],
             r['dry_checkpoint_sha256']) for r in events
            if r['quantity'].startswith(('surface_all_','near5R_all_','fixed_','pole_projection_'))}
    for dry,wet,dref,side,key,level,sha in sorted(unique):
        for name in (dry,wet):
            c=fields[name]
            for rule in ('any_projection','all_projections'):
                last=None
                reached=None
                for d,work in c['work'].items():
                    branches=c['branches_at'][d]
                    if '_all_' in key:
                        domain,quantity=key.split('_all_')
                        values=[float(c['peaks'][d,domain,b,'all'][quantity+'_max']) for b in (branches if domain=='near5R' else [0])]
                    else:
                        prefix,qty=key.split('R_',1)
                        center,span=prefix.rsplit('_',1)
                        values=[float(c['regions'][d,center,b,int(span)][qty]) for b in (branches if center=='pole_projection' else [0])]
                    val=max(values) if rule=='any_projection' else min(values)
                    if val>=float(level):
                        reached=work
                        break
                    last=work
                results.append(dict(case_id=name,dry_case=dry,wet_case=wet,quantity=key,level=level,
                    dry_event_side=side,dry_source_depth_mm=dref,dry_level_sha256=sha,projection_rule=rule,
                    status='first_accepted_at_or_above' if reached else 'not_reached_in_window',
                    previous_mm=last['depth_mm'] if last else None,previous_sha256=last['checkpoint_sha256'] if last else None,
                    first_mm=reached['depth_mm'] if reached else None,first_sha256=reached['checkpoint_sha256'] if reached else None))
    return results


def run(study,stage1,root):
    from tools.replay_intact_drivers import catalog, csv_from_zip, write_rows
    from tools.summarize_intact_mechanisms import depth_key
    dest = root/'summary'
    dest.mkdir(exist_ok=True)
    meta = catalog(study,stage1)
    traces, footprint, locations = {},[],[]
    for name,m in meta.items():
        data = read_csv(root/'cases'/name/'contact.csv')
        traced = {depth_key(r['depth_mm']):r for r in data}
        if len(data)!=int(m['audited']) or len(traced)!=len(data) or max(traced)!=depth_key(m['audited_mm']):
            raise ValueError('Wrong case coverage for ' + name)
        traces[name] = traced
        locations.extend(dict(case_id=name,index=r['index'],depth_mm=r['depth_mm'],checkpoint_sha256=r['checkpoint_sha256'],
            accepted_record_sha256=r['accepted_record_sha256'],Fz_N=r['Fz_N'],Fy_N=r['Fy_N']) for r in data)
        footprint.append(dict(case_id=name,states=len(data),force_center_states=sum(bool(r['SA_contact_mm']) for r in data),
            direct_unique_pole_states=sum(bool(r['SA_pole_contact_mm']) for r in data),
            multiple_pole_states=sum(len(json.loads(r['pole_contact_candidates_mm']))>1 for r in data),
            wide_unique_pole_states=sum(bool(r['wide_pole_mm']) for r in data),
            multiple_nodal_components=sum(int(r['nose_component_count'])>1 for r in data),
            normal_closure_max_N=max(float(r['native_normal_closure_N']) for r in data),
            case_result_sha256=m['result_sha256'],audit_sha256=m['audit_sha256']))
    with ZipFile(study/'report/intact-stage2-mechanism-closeout-20261211.zip') as archive:
        curv,effects=curvature(meta,traces,archive)
        for r in csv_from_zip(archive,'accepted_forces.csv'):
            d = traces[r['case_id']][depth_key(r['depth_mm'])]
            np.testing.assert_allclose([float(r[k]) for k in ('Fz_N','Fy_N')],[float(d[k]) for k in ('Fz_N','Fy_N')],atol=1e-12,rtol=0)
    paired,availability=common_forces(meta,traces)
    fields=(root/'fields.txt').read_text().splitlines()
    states,asym,peakpairs,event,outside,histories=field_tables(meta,root/'cases',fields)
    crossings=threshold_checks(histories,event)
    manifest=[{k:v for k,v in m.items() if k!='jobid' and not k.startswith('slurm_')} for m in meta.values()]
    for n,rows in [('case_manifest.csv',manifest),('state_forces.csv.gz',locations),
                   ('force_slopes.csv',list(curv.values())),('curvature_effects.csv',effects),
                   ('paired_forces.csv.gz',paired),('paired_force_nodes.csv',[r for r in paired if r['depth_mm'] in GRID]),
                   ('pair_coverage.csv',availability),('footprint_coverage.csv',footprint),
                   ('field_nodes.csv',states),('flank_asymmetry.csv.gz',asym),
                   ('paired_surface_peaks.csv.gz',peakpairs),('event_comparison.csv',event),
                   ('threshold_checks.csv',crossings),('out_of_range.csv',outside)]:
        write_rows(dest/n,rows)
    print(len(locations),'force states;',len(states),'field anchor rows;',len(event),'paired event metric rows')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('study','stage1','output'):
        cli.add_argument('--'+arg,type=Path,required=True)
    args=cli.parse_args()
    run(args.study,args.stage1,args.output)
