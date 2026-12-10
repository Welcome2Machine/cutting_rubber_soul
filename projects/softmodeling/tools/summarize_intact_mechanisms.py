"""Compare independent intact IPC histories on actual common depths (stage 2)."""
import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from prototype.contact_trace import audit_coverage, record_digest
from tools.material_queue_control import active
from tools.verify_intact_numerics import interval_distance_mm

REFERENCE_SHA = 'cafa15f2773722f84d49f740f5120c269c95c0b9e10101b8cb8a9afc5345e2d3'
DEPTHS = (.25,.50,.70)
BANDS = ('narrow','primary','wide')
GAPS = (.000125,.0005,.00125)


def read(path):
    return json.loads(path.read_bytes())


def depth_key(x):
    return round(float(x),12)


@dataclass
class Case:
    id: str
    spec: dict
    status: dict = field(default_factory=dict)
    # Force rows and SA are populated only after independent verification.
    forces: dict = field(default_factory=dict)
    observations: dict = field(default_factory=dict)
    horizontal: dict = field(default_factory=dict)

    def key(self):
        s=self.spec
        return (s['angle_deg'],s['ratio'],s.get('equilibrium_alpha',2),s.get('radius_um',20),
                s.get('surface_um',5),s.get('drop_s_mm',7),s.get('mirror_mesh',False))

    def metadata(self):
        angle,ratio,alpha,r,h,drop,mirror=self.key()
        return dict(case_id=self.id,group=self.spec['group'],angle_deg=angle,condition=self.spec['condition'],
                    Gv_over_Ginf=(.9424/.1064 if ratio=='reference' else ratio),alpha_eq=alpha,
                    radius_um=r,surface_um=h,drop_s_mm=drop,mirror_mesh=mirror,target_mm=self.spec['target_mm'])


def reference_cases(path,stage1_root=None):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=REFERENCE_SHA:
        raise ValueError('Stage 1 release SHA-256 mismatch')
    cases={}
    with ZipFile(io.BytesIO(data)) as bundle:
        def rows(name):
            with bundle.open(name) as f:
                yield from csv.DictReader(io.TextIOWrapper(f,encoding='utf-8'))
        for row in rows('case_summary.csv'):
            if int(row['angle_deg'])==45:
                continue
            friction='DRY' if row['condition']=='dry' else 'LUB'
            c=Case(row['case_id'],dict(angle_deg=int(row['angle_deg']),condition=friction,
                ratio='reference',group='stage1_reference',target_mm=float(row['target_mm']),
                surface_um=float(row['surface_spacing_um'])))
            if row['audit_status']!='completed' or row['export_status']!='completed':
                raise ValueError('Unqualified stage 1 reference')
            c.status=dict(solve=row['solve_status'],audit='completed',export='completed',accepted=int(row['accepted_states']),
                          rejected=int(row['total_rejections']),accepted_mm=float(row['last_depth_mm']),
                          audited=int(row['accepted_states']),audited_mm=float(row['last_depth_mm']),
                          min_J=float(row['min_J']),max_positive_L2_N=float(row['max_positive_L2_N']),
                          preparation_L2_N=float(row['preparation_L2_N']),source='stage1_release')
            cases[c.id]=c
        for row in rows('accepted_mechanics.csv'):
            if row['case_id'] in cases:
                cases[row['case_id']].forces[depth_key(row['depth_mm'])]=(float(row['Fz_N']),float(row['Fy_N']))
        for row in rows('sa_observations.csv'):
            if row['case_id'] in cases:
                cases[row['case_id']].observations[depth_key(row['depth_mm']),row['band']]=dict(
                    pole_status=row['pole_status'],pole_offset_mm=float(row['pole_SA_mm']) if row['pole_SA_mm'] else None,
                    pole_candidates_mm=json.loads(row['pole_candidates_mm']),nose_status=row['nose_status'],
                    nose_offset_intervals_mm=json.loads(row['nose_SA_intervals_mm']))
        if stage1_root is not None:
            ids=json.loads(bundle.read('model_and_sources.json'))['case_source_sha256s']
            for c in cases.values():
                if c.key()[0]!=0:
                    continue
                raw=(stage1_root/c.id/c.id/'result.json').read_bytes()
                if hashlib.sha256(raw).hexdigest()!=ids[c.id]['result_sha256']:
                    raise ValueError('Historical horizontal force ledger has a different result identity')
                for step in json.loads(raw)['steps']:
                    bal=step['boundary_balance']
                    c.horizontal[depth_key(step['depth_mm'])]=dict(normal_Fy_N=step['reaction_normal_fx_n'],
                        friction_Fy_N=step['reaction_friction_fx_n'],support_y_N=bal['support_on_body_N'][0],
                        actuator_y_N=bal['actuator_on_tool_N'][0],summed_external_y_N=bal['net_external_force_N'][0])
    return list(cases.values())


def native_case(study,spec,design):
    c=Case(spec['case_id'],spec)
    root=study/c.id
    attempt=active(root)
    c.status=dict(solve='awaiting_output',audit='awaiting',export='awaiting',accepted=None,rejected=None,
                  accepted_mm=None,audited=0,audited_mm=None,source='stage2')
    if not (attempt/'queue_status.json').is_file():
        return c
    queue=read(attempt/'queue_status.json')
    job,=queue['jobs']
    c.status.update(solve=job.get('solve_status') or job['status'],audit=job.get('audit_status') or 'awaiting',
                    export=job.get('export_status') or 'awaiting')
    folder=Path(job['output'])
    if not (folder/'result.json').is_file():
        return c
    raw=(folder/'result.json').read_bytes()
    result=json.loads(raw)
    steps=result['steps']
    if result.get('case_id')!=c.id or job['case_id']!=c.id:
        raise ValueError('Mismatched native identity')
    settings=result['settings']
    angle,ratio,alpha,r,h,drop,mirror=c.key()
    gv=design['reference_Gv_MPa'] if ratio=='reference' else ratio*design['G_inf_MPa']
    expected=dict(angle=angle,mu=.35 if spec['condition']=='DRY' else .1,tip_radius=r/1000,
        surface_spacing=h/1000,drop_s=drop,equilibrium_shear=design['G_inf_MPa'],maxwell_shear=gv,
        bulk_modulus=design['K_MPa'],loading_rate=design['loading_rate_mm_s'],relaxation_s=design['tau_s'],
        equilibrium_alpha=alpha,maxwell_alpha=2.,dhat=design['dhat_mm'],nose_facets=64,depth=spec['target_mm'],
        preparation_force_tolerance_n=1e-6,friction_velocity_mm_s=.0004,increment=design['increment_mm'])
    if (any(not math.isclose(settings[k],v,rel_tol=1e-12,abs_tol=1e-14) for k,v in expected.items())
            or settings.get('mirror_mesh',False)!=mirror or not settings['enforce_physical_chord']
            or not settings['parent_chord_search'] or result['force_tolerance_n']!=1e-4):
        raise ValueError('Actual solve settings differ from the experimental design')
    c.status.update(accepted=len(steps),rejected=len(result.get('rejected_load_attempts',[])),
                    accepted_mm=steps[-1]['depth_mm'] if steps else None)
    sa_path=attempt/'exports'/c.id/'independent_sa.json'
    if not (folder/'audit.json').is_file():
        frozen=study/'prefix'/c.id
        if not (frozen/'binding.json').is_file():
            return c
        captured=(frozen/'result.json').read_bytes()
        earlier=json.loads(captured)
        previous=earlier['steps']
        if (len(previous)>len(steps) or any(record_digest(l)!=record_digest(r) for l,r in zip(previous,steps))
                or any(record_digest(earlier[k])!=record_digest(result[k]) for k in ('signature','settings','source_sha256'))
                or read(frozen/'binding.json')['frozen_live_result_sha256']!=hashlib.sha256(captured).hexdigest()):
            raise ValueError('Captured result and live run no longer have the same prefix')
        folder=frozen;raw=captured;result=earlier;steps=previous
        sa_path=frozen/'independent_sa.json'
        c.status['audit']='independent_snapshot'
    count,proof=audit_coverage(folder,result)
    digest=hashlib.sha256(raw).hexdigest()
    rows=proof.get('rows',[])
    if not count:
        return c
    if not read(folder/'audit.json')['trajectory_checked'] or count>len(steps) or count!=len(rows):
        raise ValueError('Invalid bound trajectory coverage')
    c.status.update(audited=count,audited_mm=steps[count-1]['depth_mm'],min_J=min(row['min_j'] for row in rows),
        max_positive_L2_N=max((row['residual_n'] for row in rows[1:]),default=None),
        preparation_L2_N=rows[0]['residual_n'],result_sha256=digest,audit_sha256=proof['audit_sha256'])
    for index,(step,proofrow) in enumerate(zip(steps,rows)):
        d=depth_key(step['depth_mm'])
        if not (proofrow['passed'] and proofrow['trajectory_passed'] and proofrow['min_j']>0
                and 0<=proofrow['residual_n']<=(1e-6 if index==0 else 1e-4)):
            raise ValueError('Unqualified force, deformation or path')
        c.forces[d]=(proofrow['reaction_fz_n'],proofrow['reaction_x_n'])
        balance=step['boundary_balance']
        c.horizontal[d]=dict(normal_Fy_N=step['reaction_normal_fx_n'],friction_Fy_N=step['reaction_friction_fx_n'],
            support_y_N=balance['support_on_body_N'][0],actuator_y_N=balance['actuator_on_tool_N'][0],
            summed_external_y_N=balance['net_external_force_N'][0])
    if sa_path.is_file():
        sa=read(sa_path)
        if (sa['result_sha256']!=digest or sa['protocol']['S0_mm']!=drop or
                (sa['protocol']['sensitivity_geometric_gaps_mm'][0],sa['protocol']['primary_geometric_gap_mm'],
                 sa['protocol']['sensitivity_geometric_gaps_mm'][1])!=GAPS or len(sa['rows'])>count):
            raise ValueError('Independent SA identity, observation convention or prefix mismatch')
        for i,(obs,audit) in enumerate(zip(sa['rows'],rows)):
            if (obs['index']!=i or obs['depth_mm']!=audit['depth_mm'] or
                    any(obs[k]!=audit[k] for k in ('checkpoint_sha256','accepted_record_sha256'))):
                raise ValueError('SA and independent audit reference different states')
            for band in BANDS:
                c.observations[depth_key(obs['depth_mm']),band]=obs['observations'][band]
    return c


def force(c,d):
    return c.forces.get(d,(None,None))


def difference(a,b):
    return a-b if a is not None and b is not None else None


def slopes(c):
    z0=force(c,0.)[0];z1,y1=force(c,.25);z2,y2=force(c,.70)
    k1=(z1-z0)/.25 if z0 is not None and z1 is not None else None
    k2=(z2-z1)/.45 if z1 is not None and z2 is not None else None
    rk=k2/k1 if k2 is not None and k1 not in (None,0) else None
    return dict(case_id=c.id,Fz_at_0_N=z0,Fz_at_0p25_N=z1,Fy_at_0p25_N=y1,Fz_at_0p70_N=z2,Fy_at_0p70_N=y2,
                k1_N_per_mm=k1,k2_N_per_mm=k2,rk=rk,**{k:v for k,v in c.metadata().items() if k!='case_id'},
                **c.status)


def comparisons(cases):
    by_key={(c.key(),c.spec['condition']):c for c in cases}
    if len(by_key)!=len(cases):
        raise ValueError('Duplicate physical configuration')
    for c in cases:
        k,mode=c.key(),c.spec['condition']
        angle,ratio,alpha,r,h,drop,mirror=k
        def match(kind,other,friction=mode):
            b=by_key.get((other,friction))
            if b:
                yield kind,c,b
        if mode=='DRY':
            yield from match('dry_minus_lub',k,'LUB')
        if ratio!='reference':
            yield from match('ratio_minus_reference',(angle,'reference',alpha,r,h,drop,mirror))
        if alpha!=2:
            yield from match('Ogden_minus_NH',(angle,ratio,2,r,h,drop,mirror))
        if r<20:
            yield from match('smaller_R_minus_R20',(angle,ratio,alpha,20,h,drop,mirror))
        if r==5:
            yield from match('R5_minus_R10',(angle,ratio,alpha,10,h,drop,mirror))
        if h in (1.25,2.5):
            yield from match('finer_h_minus_coarser_h',(angle,ratio,alpha,r,2*h,drop,mirror))
        if mirror:
            yield from match('mirrored_minus_ordinary',(angle,ratio,alpha,r,h,drop,False))
        if drop==15 and not mirror:
            yield from match('centered_minus_offset',(angle,ratio,alpha,r,h,7,False))


def window(a,b,increment,start,end):
    grid=[depth_key(start+i*increment) for i in range(round((end-start)/increment)+1)]
    shared=[d for d in grid if d in a.forces and d in b.forces]
    row=dict(start_mm=start,end_mm=end,common_nodes=len(shared),expected_nodes=len(grid),window_complete=len(shared)==len(grid),
             last_common_mm=shared[-1] if shared else None)
    for col,q in enumerate(('Fz','Fy')):
        if not shared:
            continue
        av=np.array([a.forces[d][col] for d in shared]);bv=np.array([b.forces[d][col] for d in shared])
        delta=av-bv
        rms=float(np.sqrt(np.mean(delta**2)));mean_rms=float(np.sqrt(np.mean((.5*(av+bv))**2)))
        row.update({q+'_rms_delta_N':rms,q+'_max_abs_delta_N':float(max(abs(delta))),
                    q+'_mean_delta_N':float(np.mean(delta)),q+'_relative_rms':rms/mean_rms if mean_rms else None})
    distances=[]
    changed=0
    observed=0
    both_unique=[]
    for d in shared:
        left=a.observations.get((d,'primary'));right=b.observations.get((d,'primary'))
        if left is None or right is None:
            continue
        observed+=1
        x=left['nose_offset_intervals_mm'];y=right['nose_offset_intervals_mm']
        changed+=bool(x)!=bool(y)
        value=interval_distance_mm(x,y)
        if value is not None:
            distances.append(value)
        if left['pole_status']==right['pole_status']=='unique':
            both_unique.append(abs(left['pole_offset_mm']-right['pole_offset_mm']))
    row.update(primary_SA_observed_pairs=observed,primary_SA_empty_nonempty_changes=changed,
               nonempty_interval_pairs=len(distances),max_nose_Hausdorff_mm=max(distances,default=None),
               both_unique_pole_pairs=len(both_unique),max_abs_unique_pole_delta_mm=max(both_unique,default=None))
    return row


def sa_pair(a,b,d,band):
    left=a.observations.get((d,band))
    right=b.observations.get((d,band))
    row=dict(band=band,gap_mm=GAPS[BANDS.index(band)])
    for prefix,value in [('a',left),('b',right)]:
        for key in ('pole_status','pole_offset_mm','pole_candidates_mm','nose_status','nose_offset_intervals_mm'):
            row[prefix+'_'+key]=value[key] if value is not None else None
    if left is not None and right is not None:
        x=left['nose_offset_intervals_mm'];y=right['nose_offset_intervals_mm']
        row.update(nose_Hausdorff_mm=interval_distance_mm(x,y),empty_nonempty_changed=bool(x)!=bool(y),
                   delta_unique_pole_mm=difference(left['pole_offset_mm'],right['pole_offset_mm'])
                       if left['pole_status']==right['pole_status']=='unique' else None)
    return row


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=fields);out.writeheader()
        for row in rows:
            out.writerow({k:json.dumps(v,separators=(',',':'),allow_nan=False) if isinstance(v,(list,dict)) else v
                          for k,v in row.items()})
    tmp.replace(path)


def collect(design,study,archive,out,stage1_root=None):
    cases=reference_cases(archive,stage1_root)
    failures=[]
    accounting=study/'control/accounting.json'
    scheduler=read(accounting) if accounting.is_file() else {}
    for spec in design['cases']:
        try:
            c=native_case(study,spec,design)
        except (ValueError,KeyError,IndexError,OSError,TypeError,AssertionError) as err:
            failures.append((spec['case_id'],str(err)))
            c=Case(spec['case_id'],spec,dict(solve='see_native_result',audit='summary_binding_failed',export='withheld',
                                           accepted=None,accepted_mm=None,audited=0,audited_mm=None,reason=str(err)))
        c.status.update(scheduler.get(c.id,{}))
        slurm=c.status.get('slurm_state','')
        if c.status.get('solve')=='awaiting_output' and slurm in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'):
            c.status['solve']='allocation_ended_without_result'
        cases.append(c)
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/'force_slopes.csv',[slopes(c) for c in cases])
    write_csv(out/'case_summary.csv',[dict(**c.metadata(),**c.status) for c in cases])
    paired=[]; factors=[]; sets=[]; windows=[];sym=[]
    for kind,a,b in comparisons(cases):
        link=dict(contrast=kind,case_a=a.id,case_b=b.id,angle_deg=a.spec['angle_deg'])
        for lo,hi in ((0.,.25),(.25,.70)):
            windows.append(dict(**link,**window(a,b,design['increment_mm'],lo,hi)))
        for d in (.025,.05,.10,.15,.20,*DEPTHS):
            za,ya=force(a,d);zb,yb=force(b,d)
            dz=difference(za,zb);dy=difference(ya,yb)
            if kind=='dry_minus_lub' and d in DEPTHS:
                paired.append(dict(angle_deg=link['angle_deg'],depth_mm=d,dry_Fz_N=za,lubricated_Fz_N=zb,
                    delta_Fz_dry_minus_lub_N=dz,dry_Fy_N=ya,lubricated_Fy_N=yb,delta_Fy_dry_minus_lub_N=dy,
                    dry_case=a.id,lubricated_case=b.id))
            dr=a.key()[3]-b.key()[3] if kind in ('smaller_R_minus_R20','R5_minus_R10') else 0
            factors.append(dict(**link,depth_mm=d,a_Fz_N=za,b_Fz_N=zb,delta_Fz_N=dz,
                                a_Fy_N=ya,b_Fy_N=yb,delta_Fy_N=dy,
                                dFz_dR_N_per_um=dz/dr if dr and dz is not None else None,
                                dFy_dR_N_per_um=dy/dr if dr and dy is not None else None))
            for band in BANDS:
                item=sa_pair(a,b,d,band);dist=item.get('nose_Hausdorff_mm')
                sets.append(dict(**link,depth_mm=d,**item,
                    nose_distance_um_per_radius_um=1000*dist/abs(dr) if dr and dist is not None else None))
    for c in cases:
        if c.key()[0]==0 and c.spec['ratio']=='reference':
            for d in (0.,.005,.025,.25,.5,.7,1.,1.5):
                z,y=force(c,d)
                sym.append(dict(case_id=c.id,depth_mm=d,drop_s_mm=c.key()[5],mirror_mesh=c.key()[6],
                                Fz_N=z,Fy_N=y,abs_Fy_over_Fz=abs(y/z) if y is not None and z else None,
                                **c.horizontal.get(d,{})))
    refs={}
    for row in windows:
        c=next(c for c in cases if c.id==row['case_a'])
        if row['contrast']=='dry_minus_lub' and c.spec['ratio']=='reference' and row['window_complete']:
            k=c.key();refs[(k[:1]+k[2:],row['start_mm'])]=row
    for row in windows:
        c=next(c for c in cases if c.id==row['case_a']);k=c.key()
        ref=refs.get((k[:1]+k[2:],row['start_mm']))
        if row['contrast']=='dry_minus_lub' and ref and row['window_complete']:
            row.update(reference_dry_case=ref['case_a'],rms_gap_change_vs_reference_N=row['Fz_rms_delta_N']-ref['Fz_rms_delta_N'],
                       relative_gap_change_vs_reference=row['Fz_relative_rms']-ref['Fz_relative_rms'])
    for name,rows in [('paired_forces',paired),('factor_forces',factors),('sa_comparison',sets),
                      ('window_comparisons',windows),('symmetry',sym)]:
        write_csv(out/(name+'.csv'),rows)
    forces=[dict(case_id=c.id,depth_mm=d,Fz_N=f[0],Fy_N=f[1]) for c in cases for d,f in sorted(c.forces.items())]
    observations=[dict(case_id=c.id,depth_mm=d,band=band,gap_mm=GAPS[BANDS.index(band)],**obs)
        for c in cases for (d,band),obs in c.observations.items()]
    write_csv(out/'accepted_forces.csv',forces);write_csv(out/'sa_observations.csv',observations)
    return cases,failures


def markdown_report(cases,errors,path):
    lookup={c.id:c for c in cases}
    def fmt(x,places=4):
        return f'{x:.{places}f}' if x is not None else '—'
    def table(lines,labels,rows):
        lines.extend(['','| '+' | '.join(labels)+' |','| '+' | '.join(['---']*len(labels))+' |'])
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        lines.append('')
    new=[c for c in cases if c.spec['group']!='stage1_reference']
    target=sum(c.status.get('audited_mm') is not None and abs(c.status['audited_mm']-c.spec['target_mm'])<1e-10 for c in new)
    lines=['# 二维完整橡胶斜向压入 · 阶段 2 单因素对照','',
        f'本批 {len(new)} 个独立新工况中，{target} 个已有覆盖目标的独立审查，已复核的阶段 2 状态合计 {sum(c.status.get("audited",0) for c in new)} 个。另列 6 条阶段 1 参考轨迹。表中横杠表示该深度或该观测量缺少受审数据。',
        '', '实验采用 0.200 mm/s 的真实竖直加载，刃型 A，试样宽 20 mm，二维平面应变。全底固定。干态和润滑的有效摩擦系数分别为 0.35、0.10。受审轨迹检查整条真实增量路径、正 J、自由力整体 L2、真实时间和材料及摩擦历史。准备门为 10⁻⁶ N，正深度门为 10⁻⁴ N。',
        '', '## 0° 对称性','',
        '旧构型以材料地址 7 mm 下刀，刀具到两端的距离为 7 和 23 mm。两组居中构型均以 15 mm 下刀。镜像组复制半侧单元的连通性，在完整试样上独立求解两侧自由度。Fy 为橡胶对整刀的水平力，正向与实验室水平轴一致。']
    names=['A0_DRY_1500','A0_LUB_1500','S2_C15_REG_DRY','S2_C15_REG_LUB','S2_C15_MIR_DRY','S2_C15_MIR_LUB']
    table(lines,['网格 / 条件','已审 (mm)','Fy(0.25) N','Fy(0.70) N','Fy(1.50) N'],
          [[n,fmt(lookup[n].status.get('audited_mm')),*[fmt(force(lookup[n],d)[1],6) for d in (.25,.7,1.5)]] for n in names])
    lines.extend(['旧干态在 1.500 mm 的法向、摩擦水平力分别为 −0.241082 和 −0.471304 N，底座和执行器的水平外力之和为 −1.84×10⁻⁶ N。受审力的额外分量见 symmetry.csv。','',
        '## 形状及干湿差','',
        '保持 G∞ = 0.1064 MPa、K = 23.343333 MPa。非零 Maxwell 支的 τ = 1.7 s。比例零采用纯超弹。参考比为 0.9424/0.1064。k₁ = [Fz(0.25) − Fz(0)]/0.25，保留实际零点预载；k₂ = [Fz(0.70) − Fz(0.25)]/0.45。rₖ > 1 对应两窗间后段较陡（下凹），rₖ < 1 对应后段较缓（上凸）。这是两条割线的比较。'])
    indexed={(c.key(),c.spec['condition']):c for c in cases}
    shape=[]
    for ratio in ('reference',0,.5,1,2):
        def val(angle,wet,center=False):
            c=indexed.get(((angle,ratio,2,20,5,15 if center else 7,center),wet))
            return fmt(slopes(c)['rk']) if c else '—'
        dry=indexed[((33,ratio,2,20,5,7,False),'DRY')];wet=indexed[((33,ratio,2,20,5,7,False),'LUB')]
        shape.append(['8.8571' if ratio=='reference' else str(ratio),
            val(0,'DRY',True)+' / '+val(0,'LUB',True),val(0,'DRY')+' / '+val(0,'LUB'),
            val(33,'DRY')+' / '+val(33,'LUB'),*[fmt(difference(force(dry,d)[0],force(wet,d)[0])) for d in DEPTHS]])
    table(lines,['Gv/G∞','0° 居中 rₖ 干 / 湿','0° 原地址 rₖ 干 / 湿','33° rₖ 干 / 湿','33° ΔFz(0.25) N','ΔFz(0.50) N','ΔFz(0.70) N'],shape)
    ref=indexed[((33,'reference',2,20,5,7,False),'DRY')]
    low_dry=indexed[((33,1,2,20,5,7,False),'DRY')];low_wet=indexed[((33,1,2,20,5,7,False),'LUB')]
    measured=slopes(low_dry)['rk']
    if measured is not None:
        baseline=slopes(ref)['rk']
        sign='跨过 1，后段较陡' if baseline<1<measured else ('仍小于 1，后段较缓' if measured<1 else '达到或超过 1')
        lines.append(f'33° 干态从参考比变为比例 1 时，rₖ 从 {baseline:.4f} 变为 {measured:.4f}，{sign}。')
    reference_wet=indexed[((33,'reference',2,20,5,7,False),'LUB')]
    for lo,hi in ((.25,.70),):
        before=window(ref,reference_wet,.0025,lo,hi)
        after=window(low_dry,low_wet,.0025,lo,hi)
        if before['window_complete'] and after['window_complete']:
            lines.append(f"33° 干湿 Fz 差在 0.25–0.70 mm 的均方根由 {before['Fz_rms_delta_N']:.4f} N "
                         f"变为 {after['Fz_rms_delta_N']:.4f} N。相对两力均值的比例分别为 "
                         f"{100*before['Fz_relative_rms']:.2f}% 和 {100*after['Fz_relative_rms']:.2f}%。")
    lines.append('干湿差统一取干减湿。window_comparisons.csv 给出同一材料、网格和地址的公共名义节点数、力差均方根、峰值及相对均方根。相对值取力差均方根除以两力均值序列的均方根。仅覆盖全窗的干湿差才与相同网格参考比作整窗对照。松弛参数及有效摩擦尚无独立实验标定。')
    lines.extend(['','## 57° 润滑旧阻塞和 Ogden 对照',''])
    for n in ['A57_LUB_H2_1500','S2_A57_LUB_V1_H25','S2_A57_DRY_V1_H25']:
        c=lookup[n];d=c.status.get('audited_mm')
        meaning=('达到 0.90 mm' if d is not None and d>=.90-1e-10 else '已越过旧阻塞深度' if d is not None and d>.373125+1e-10
                 else '旧参考终点' if n.startswith('A57_') else '尚无跨窗证据')
        lines.append(f'- {n}，已审 {fmt(d,6)} mm，{meaning}。')
    lines.extend(['','代表比例预先取 1。57° 湿态与旧轨迹使用同一 2.5 µm 网格和接触控制。33° 干、湿和 57° 干的 Ogden 对照只把平衡支指数从 2 提至 4，两支小应变模量及松弛支指数保持相同。'])
    table(lines,['工况','已审 (mm)','k₁ (N/mm)','k₂ (N/mm)','rₖ'],[[c.id,fmt(c.status.get('audited_mm')),
                   *[fmt(slopes(c)[key]) for key in ('k1_N_per_mm','k2_N_per_mm','rk')]]
                    for c in cases if c.key()[2]==4])
    lines.extend(['## 33° 圆鼻半径与材料地址','',
        '比例 1，平衡支指数 2，激活距离固定 1.25 µm。R20/R10/R5 使用同一 1.25 µm 网格对比，同时保留 R20 和 R10 的较粗网格参照。固定激活距离相对于三档半径的比例依次为 6.25%、12.5%、25%。'])
    table(lines,['R (µm)','条件','已审 (mm)','Fz(0.70) N','Fy(0.70) N','主带圆鼻 SA 区间 (mm)'],
        [[c.key()[3],c.spec['condition'],fmt(c.status.get('audited_mm')),fmt(force(c,.7)[0]),fmt(force(c,.7)[1]),
          json.dumps(c.observations[.7,'primary']['nose_offset_intervals_mm']) if (.7,'primary') in c.observations else '—']
         for c in cases if c.key()[0]==33 and c.key()[4]==1.25])
    lines.extend(['SA 使用初始材料表面地址之差 S−S₀。三种间隙带为 0.125、0.5（主带）和 1.25 µm。空集 [] 是已观测的空足迹，空白是该配对缺少结果。集合距离仅在两侧均非空时取一维对称 Hausdorff 距离。pole 候选和圆鼻区间分别报告。','',
        '## 结果索引','',
        '- force_slopes.csv、paired_forces.csv 分别保存逐案割线和同条件干湿反力。factor_forces.csv 给出同网格半径效应、同半径网格效应、模量比例及本构形状效应。',
        '- sa_comparison.csv、sa_observations.csv 保存配对集合差与全部受审的独立地址观测。window_comparisons.csv 同时给出 0–0.25、0.25–0.70 mm 的集合覆盖及最大距离。',
        '- case_summary.csv 中 accepted_mm 是求解器已写出的深度，audited_mm 是独立重组最深点。accepted_forces.csv 仅含后者覆盖的实际节点。求解、审查与导出分别记账。'])
    if errors:
        lines.extend(['','## 数据绑定异常','']+[f'- {n}，{msg}' for n,msg in errors])
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('design','study','archive','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--stage1-root',type=Path,help='Optional raw reference for SHA-bound horizontal force components')
    args=parser.parse_args()
    cases,errors=collect(read(args.design),args.study,args.archive,args.out,args.stage1_root)
    markdown_report(cases,errors,args.out/'README.md')
    print('Cases',len(cases),'audited force rows',sum(len(c.forces) for c in cases),'binding errors',errors)
    if errors:
        raise SystemExit(2)


if __name__=='__main__':
    main()
