"""Matched finite-width and tied-width indentation on the audited 33-degree geometry."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np

from numerical_runtime import numerical_runtime
from prototype.contact_trace import record_digest
from prototype.finite_width import WidthProblem
from prototype.ipc_reference import adaptive_load_steps, IPCSolveTimeout, LoadStepFailure
from run_support import save_npz, source_hashes, write_json
from tools.verify_intact_numerics import interval_distance_mm


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def baseline(root, name, target):
    run = root/name/name
    exports = root/name/'exports'/name
    result = read(run/'result.json')
    audit = read(run/'audit.json')
    sa = read(exports/'independent_sa.json')
    identity = digest(run/'result.json')
    if not (audit['passed'] and audit['trajectory_checked'] and
            audit['source_result_sha256'] == sa['result_sha256'] == identity and
            result['signature']['config']['inclination_deg'] == 33 and result['case_id'] == name):
        raise ValueError(f'Archived simulation and audit disagree for {name}')
    with np.load(exports/'fixed_material_points.npz', allow_pickle=False) as f:
        addresses = f['SN_mm']
        weights = f['reference_weights_mm2']
        depths = f['depth_mm']
        hashes = f['checkpoint_sha256']
        displacements = f['displacement_xz_mm'][depths <= target+1e-12]
    rows = {}
    count = audit['qualified_prefix_states']
    if not (len(depths) == count == len(sa['rows']) and len(hashes) == count):
        raise ValueError('Incomplete reference export')
    for i, depth in enumerate(depths):
        if depth > target+1e-12:
            break
        step, checked, obs = result['steps'][i], audit['rows'][i], sa['rows'][i]
        if not (checked['trajectory_passed'] and checked['passed']
                and depth == step['depth_mm'] == checked['depth_mm'] == obs['depth_mm']
                and hashes[i] == checked['checkpoint_sha256'] == obs['checkpoint_sha256']
                and record_digest(step) == checked['accepted_record_sha256'] == obs['accepted_record_sha256']):
            raise ValueError(f'Unauthenticated reference state at {depth}')
        rows[round(depth,12)] = (np.array([step['reaction_x_n'],step['reaction_fz_n']]),
                                 displacements[i],obs['observations']['primary'],str(hashes[i]))
    if round(target,12) not in rows or 0. not in rows:
        raise ValueError('Reference requires both ends of the comparison window')
    return dict(identity={'result_sha256':identity, 'audit_sha256':digest(run/'audit.json'),
                          'fixed_points_sha256':digest(exports/'fixed_material_points.npz'),
                          'independent_sa_sha256':digest(exports/'independent_sa.json')},
                signature=result['signature'], settings=result['settings'], protocol=sa['protocol'],
                addresses=addresses, weights=weights, rows=rows)


def section_interpolation(sn, triangles, addresses):
    from matplotlib.tri import Triangulation
    index = Triangulation(*sn.T,triangles=triangles).get_trifinder()(*addresses.T)
    if np.any(index < 0):
        raise ValueError('A common reference marker is outside the section')
    nodes = triangles[index]
    X = sn[nodes]
    uv = np.linalg.solve((X[:,1:]-X[:,:1]).transpose(0,2,1),(addresses-X[:,0])[...,None])[...,0]
    bary = np.column_stack((1.-uv.sum(axis=1),uv))
    if bary.min() < -1e-9 or not np.allclose(np.einsum('pa,pai->pi',bary,X),addresses,rtol=0,atol=1e-10):
        raise ValueError('Reference marker interpolation failed')
    return nodes,bary


def marker_difference(u, v, weights):
    error2 = np.sum((u-v)**2, axis=1)
    return dict(weighted_rms_um=float(1000*np.sqrt(np.average(error2,weights=weights))),
                maximum_um=float(1000*np.sqrt(np.max(error2))))


def sa_difference(a, b):
    x,y = a['nose_offset_intervals_mm'],b['nose_offset_intervals_mm']
    value = interval_distance_mm(x,y)
    return dict(hausdorff_um=None if value is None else 1000*value, branches=[len(x),len(y)],
                same_existence=bool(x)==bool(y),pole_status=[a['pole_status'],b['pole_status']],
                unique_pole_delta_um=1000*(a['pole_offset_mm']-b['pole_offset_mm'])
                if a['pole_status']==b['pole_status']=='unique' else None)


def observe(p, y, record, refs, nodes, bary):
    u = y[p.node_map[:p.nbody]].reshape(len(p.stations),p.nsection,3)
    layers = (0,len(p.stations)//2,len(p.stations)-1)
    sampled = np.einsum('laic,ai->lac',u[list(layers)][:,nodes],bary)
    d = record['depth_mm']
    section_sa = {}
    bulge = {}
    labels = ('minus','middle','plus')
    tool = p.reference[p.nbody:,2] + y[-1,2]
    for i,(label,layer) in enumerate(zip(labels,layers)):
        width = p.stations[layer]+u[layer,:,2]
        if width.min() <= tool.min() or width.max() >= tool.max():
            raise ValueError('Section left the straight span of the extruded blade')
        positions = np.vstack((p.section+u[layer,:,:2],p.blade2+y[-1,:2]))
        sa = p.section_observer.observe(positions,d)
        section_sa[label] = dict(pole_status=sa['status'],pole_offset_mm=sa['reference_offset_mm'],
                                 pole_candidates_mm=[c['reference_offset_mm'] for c in sa['candidates']],
                                 nose_status=sa['nose_status'],nose_offset_intervals_mm=sa['nose_offset_intervals_mm'])
        if label != 'middle':
            outward = np.sign(p.stations[layer])*u[layer,:,2]
            peak = int(np.argmax(outward))
            bulge[label] = dict(max_outward_um=float(1000*outward[peak]),min_outward_um=float(1000*outward.min()),
                                max_location_SN_mm=p.sn[peak].tolist(),
                                marker_max_outward_um=float(1000*np.max(np.sign(p.stations[layer])*sampled[i,:,2])))
    differences = {}
    for name,ref in refs.items():
        other = ref['rows'].get(round(d,12))
        if other is None:
            continue
        force,markers,sa,sha = other
        differences[name] = dict(reference_checkpoint_sha256=sha,
            delta_Fx_Fz_n=(np.asarray(record['reaction_xzw_n'][:2])-force).tolist(),
            marker_xz={label:marker_difference(sampled[i,:,:2],markers,ref['weights'])
                       for i,label in enumerate(labels)},
            sa={label:sa_difference(section_sa[label],sa) for label in labels})
    mirror = u[0]-u[-1]*np.array([1.,1.,-1.])
    return sampled,dict(sa=section_sa,bulge=bulge,old_plane_strain=differences,
                         max_face_mirror_difference_um=float(1000*np.linalg.norm(mirror,axis=1).max()),
                         max_midplane_width_motion_um=float(1000*np.abs(u[layers[1],:,2]).max()))


class Pause(Exception):
    pass


def run(args,runtime):
    if (not 0 < args.target <= .25 or args.seconds <= 0 or args.attempt_seconds <= 0
            or args.attempt_seconds > args.seconds or not 1 <= args.threads <= 16):
        raise ValueError('Invalid comparison depth, threads or finite budget')
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    states = out/'states'
    states.mkdir(exist_ok=True)
    lock = (out/'case.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    refs = {n:baseline(args.archive,n,args.target) for n in ('A33_Q1_2mm','A33_Q2_2mm')}
    main,fine = refs.values()
    for key in ('material','loading_rate','contact_formulation','dhat','friction_regularization',
                'physical_force_tolerance_n','preparation_force_tolerance_n','blade_landmarks'):
        if main['signature'][key] != fine['signature'][key]:
            raise ValueError('Two reference runs disagree on '+key)
    for key in ('inclination_deg','length_mm','height_mm','width_mm','drop_s_mm','friction_coefficient',
                'blade_thickness_mm','blade_tip_angle_deg'):
        if main['signature']['config'][key] != fine['signature']['config'][key]:
            raise ValueError('Different reference geometry/physics: '+key)
    if (main['protocol'] != fine['protocol'] or not np.array_equal(main['addresses'],fine['addresses'])
            or not np.array_equal(main['weights'],fine['weights'])):
        raise ValueError('Reference observer or material addresses differ')
    sources = source_hashes()
    sources['numerical_runtime.py'] = digest(Path(__file__).resolve().parents[1]/'numerical_runtime.py')
    sources['tools/run_finite_width.py'] = digest(Path(__file__))
    sources['tools/verify_intact_numerics.py'] = digest(Path(__file__).with_name('verify_intact_numerics.py'))
    settings = main['settings']
    increment = settings['increment']
    last_nominal = round(args.target/increment)
    if abs(args.target-last_nominal*increment)>1e-12:
        raise ValueError('The window must end at a common nominal depth')
    manifest = dict(case_id=out.name,mode=args.mode,source_commit=args.commit,source_sha256=sources,
                    source_references={name:r['identity'] for name,r in refs.items()},
                    section_level=args.level,width_refinements=args.width_refinement,
                    target_mm=args.target,increment_mm=increment,minimum_increment_mm=settings['minimum_increment_mm'],
                    nominal_rejection_limit=settings['max_rejections'],seconds=args.seconds,
                    attempt_seconds=args.attempt_seconds,threads=args.threads,observer=main['protocol'],
                    bottom='fixed x,z,w',units='mm, N, s',axes=['laboratory x','laboratory z','blade width w'],
                    interpreter=sys.executable)
    status_path = out/'status.json'
    if (out/'manifest.json').exists():
        if read(out/'manifest.json') != manifest:
            raise ValueError('Frozen numerical source, reference, model or budget changed')
    else:
        write_json(out/'manifest.json',manifest)
    status = read(status_path) if status_path.exists() else dict(status='new',elapsed_s=0.,accepted=[],
            rejected=[],last_depth_mm=None,audit_status='no_accepted_state',export_status='no_accepted_state')
    if status['status'] not in ('new','paused'):
        raise ValueError('Only a new or cooperatively paused simulation can run')
    if status['status']=='paused' and (out/'pause.request').exists():
        raise ValueError('A pause is pending; use the explicit resume control')
    begin = time.monotonic()
    spent = status['elapsed_s']
    deadline = begin+args.seconds-spent
    stop = []
    for sig in (signal.SIGTERM,signal.SIGUSR1,signal.SIGINT):
        signal.signal(sig,lambda number,frame:stop.append(number))
    def persist():
        status['elapsed_s'] = time.monotonic()-begin+spent
        write_json(status_path,status)
    def poll():
        if stop or (out/'pause.request').exists():
            raise Pause('Cooperative pause at an iteration or accepted checkpoint')
        if time.monotonic() > deadline:
            raise IPCSolveTimeout('Global comparison budget')
    status.update(status='running',job_id=os.environ.get('SLURM_JOB_ID'),
                  allocation_start_utc=datetime.now(timezone.utc).isoformat(),error=None)
    status['runtime'] = {k:runtime[k] for k in ('physical_cores_in_cpuset','ipc_threads_effective',
                                                'pardiso_threads','affinity_effective','requested')}
    persist()
    p = None
    try:
        kw = dict(level=args.level,width_refinement=args.width_refinement,tied=args.mode=='tied',threads=args.threads)
        common = (main['signature'],settings,main['protocol']['primary_geometric_gap_mm'])
        p = WidthProblem(*common,**kw)
        replay = WidthProblem(*common,**kw)
        old_zero = args.archive/'A33_Q1_2mm'/'A33_Q1_2mm'/'states'/'0000.npz'
        if digest(old_zero) != main['rows'][0.][3]:
            raise ValueError('Archived preparation checkpoint changed')
        with np.load(old_zero,allow_pickle=False) as f:
            n = int(f['body_nodes'])
            np.testing.assert_array_equal(p.blade2,f['reference_xy'][n:])
            if abs(p.options.surface_spacing_mm-settings['surface_spacing']) < 1e-12:
                np.testing.assert_array_equal(p.section,f['reference_xy'][:n])
                np.testing.assert_array_equal(p.triangles,f['triangles'])
        p.queue_checkpoint = poll
        nodes,bary = section_interpolation(p.sn,p.triangles,main['addresses'])
        ref_file = out/'reference.npz'
        if not ref_file.exists():
            save_npz(ref_file,X_xzw_mm=p.reference,tetrahedra=p.cells,reference_volumes_mm3=p.volumes,
                     surface_triangles=p.surface_faces,node_map=p.node_map,body_nodes=p.nbody,
                     section_SN_mm=p.sn,section_triangles=p.triangles,width_stations_mm=p.stations,
                     marker_SN_mm=main['addresses'],marker_weights_mm2=main['weights'],marker_nodes=nodes,
                     marker_barycentric=bary,marker_sections=np.array(['minus','middle','plus']))
        ref_sha = digest(ref_file)
        if status.get('reference_sha256',ref_sha) != ref_sha:
            raise ValueError('Reference mesh file changed')
        status.update(reference_sha256=ref_sha,tetrahedra=len(p.cells),free_dofs=len(p.free))
        mesh = hashlib.sha256()
        for array in (p.reference,p.cells,p.surface_faces):
            mesh.update(np.ascontiguousarray(array).tobytes())
        status['physical_mesh_sha256'] = mesh.hexdigest()
        old = p.start
        y = p.previous.copy()
        previous_metric = p.material_metric.copy()
        parent_hash = ref_sha
        # Check the entire saved identity chain; recover only accepted coordinates/metrics.
        for i,row in enumerate(status['accepted']):
            path = states/f'{i:04d}.npz'
            if row['parent_sha256'] != parent_hash or digest(path) != row['checkpoint_sha256']:
                raise ValueError('Saved checkpoint chain changed')
            parent_hash = row['checkpoint_sha256']
            if i >= len(status['accepted'])-2:
                with np.load(path,allow_pickle=False) as s:
                    old = row['depth_mm']
                    y = s['displacements_generalized_xzw_mm']
                    previous_metric = s['maxwell_metric']
                    p._accepted_predictor_history.append((old,y.copy()))
        p.material_metric = previous_metric.copy()
        p.material_dissipation = sum(row['viscous_loss_n_mm'] for row in status['accepted'])
        if len(list(states.glob('*.npz'))) != len(status['accepted']):
            raise ValueError('Unindexed checkpoint requires recovery review')
        def rejected(event):
            status['rejected'].append(event)
            name = f'rejected_{len(status["rejected"]):04d}.npz'
            save_npz(out/name,parent=p.failed_previous,trial=p.trial,
                     parent_metric=p.failed_material_state['previous_material_metric'],
                     dt_s=p.failed_material_state['dt_s'],context=json.dumps(event))
            persist()
            if sum(e['nominal_target_mm']==event['nominal_target_mm'] for e in status['rejected']) >= settings['max_rejections']:
                raise LoadStepFailure('Nominal depth reached the rejection budget')
        for tick in range(last_nominal+1):
            target = tick*increment
            if target <= old+1e-12:
                continue
            poll()
            for child,rec in adaptive_load_steps(p,y,old,target,deadline,settings['minimum_increment_mm'],
                                                 rejected,attempt_seconds=args.attempt_seconds):
                depth = rec['depth_mm']
                dt = (depth-old)/p.loading_rate
                if dt != rec['dt_s']:
                    raise ValueError('Accepted time does not match the committed loading increment')
                status['audit_status'] = 'checking_candidate'
                replay.setup_time(dt)
                audited,metric = replay.certify(child,depth,y,previous_metric)
                for key in ('residual_n','reaction_xzw_n','min_j','stored_n_mm','viscous_loss_n_mm','friction_work_n_mm'):
                    np.testing.assert_allclose(audited[key],rec[key],atol=1e-10,rtol=1e-10)
                np.testing.assert_allclose(metric,p.material_metric,atol=2e-12,rtol=1e-11)
                status.update(audit_status='passed',export_status='sampling_candidate')
                sampled,observation = observe(p,child,rec,refs,nodes,bary)
                idx = len(status['accepted'])
                file = states/f'{idx:04d}.npz'
                save_npz(file,displacements_generalized_xzw_mm=child,maxwell_metric=metric,dt_s=dt,
                         marker_displacements_xzw_mm=sampled,depth_mm=depth,parent_sha256=parent_hash,
                         native_audit=json.dumps(audited,allow_nan=False))
                sha = digest(file)
                row = dict(**rec,checkpoint_sha256=sha,parent_sha256=parent_hash,observations=observation)
                status['accepted'].append(row)
                status.update(last_depth_mm=depth,export_status='passed')
                persist()
                print('WIDTH_ACCEPT',depth,'N',rec['reaction_xzw_n'],'residual_N',rec['residual_n'],
                      'outward_um',observation['bulge']['plus']['max_outward_um'],flush=True)
                parent_hash,old,y,previous_metric = sha,depth,child,metric
        status['status'] = 'completed'
    except Pause as exc:
        status.update(status='paused',error=str(exc))
    except Exception as exc:
        status.update(status='budget' if isinstance(exc,IPCSolveTimeout) else 'failed',
                      error=f'{type(exc).__name__}: {exc}')
        if p is not None and hasattr(p,'failed_previous') and hasattr(p,'trial'):
            material = getattr(p,'failed_material_state',None) or p.checkpoint_data()
            save_npz(out/'last_attempt.npz',parent=p.failed_previous,trial=p.trial,
                     parent_metric=material['previous_material_metric'],dt_s=material['dt_s'],
                     context=json.dumps(getattr(p,'failed_context',{})))
        raise
    finally:
        persist()
        lock.close()


def compare(args):
    """Match only audited samples at identical nominal depths, with both provenance chains."""
    folders = {'free':args.free,'tied':args.tied}
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'compare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all((f/'status.json').is_file() for f in folders.values()):
            return
        cases = {k:read(f/'status.json') for k,f in folders.items()}
        manifests = {k:read(f/'manifest.json') for k,f in folders.items()}
        a,b = manifests.values()
        if (a['mode']!='free' or b['mode']!='tied' or any(a[k]!=b[k] for k in
                ('source_commit','source_sha256','source_references','section_level','width_refinements',
                 'target_mm','increment_mm','minimum_increment_mm','observer'))):
            raise ValueError('Paired comparisons require matching identities and boundary treatments')
        def index(case):
            return {round(row['depth_mm'],12):(i,row) for i,row in enumerate(case['accepted'])}
        l,r = (index(c) for c in cases.values())
        common = sorted(l.keys() & r.keys())
        if common and cases['free']['physical_mesh_sha256'] != cases['tied']['physical_mesh_sha256']:
            raise ValueError('Companion mesh differs')
        step = a['increment_mm']
        common = [d for d in common if abs(d-round(d/step)*step)<1e-12]
        rows = []
        if common:
            with np.load(args.free/'reference.npz',allow_pickle=False) as ref:
                weights = ref['marker_weights_mm2']
            with np.load(args.tied/'reference.npz',allow_pickle=False) as ref:
                if not np.array_equal(ref['marker_weights_mm2'],weights):
                    raise ValueError('Marker weights differ')
        for d in common:
            ia,fa = l[d]
            ib,tb = r[d]
            marker = []
            for mode,i,row in [('free',ia,fa),('tied',ib,tb)]:
                path = folders[mode]/'states'/f'{i:04d}.npz'
                if digest(path) != row['checkpoint_sha256']:
                    raise ValueError('Comparison checkpoint bytes changed')
                with np.load(path,allow_pickle=False) as state:
                    marker.append(state['marker_displacements_xzw_mm'])
            free_obs,tied_obs = fa['observations'],tb['observations']
            force_a,force_b = (np.asarray(row['reaction_xzw_n'][:2]) for row in (fa,tb))
            old_f = {name:(force_b-value['delta_Fx_Fz_n']).tolist()
                     for name,value in tied_obs['old_plane_strain'].items()}
            plane_markers = {label:marker_difference(marker[0][j,:,:2],marker[1][j,:,:2],weights)
                             for j,label in enumerate(('minus','middle','plus'))}
            rows.append(dict(depth_mm=d,free_Fx_Fz_n=force_a.tolist(),tied_Fx_Fz_n=force_b.tolist(),
                            old_Fx_Fz_n=old_f,delta_Fx_Fz_n=(force_a-force_b).tolist(),
                            side_outward_um=[free_obs['bulge'][s]['max_outward_um'] for s in ('minus','plus')],
                            locked_side_outward_um=[tied_obs['bulge'][s]['max_outward_um'] for s in ('minus','plus')],
                            marker_xz=plane_markers,sa={s:sa_difference(free_obs['sa'][s],tied_obs['sa'][s])
                            for s in ('minus','middle','plus')},
                            same_loading_depths=[x for x in l if x<=d]==[x for x in r if x<=d],
                            free_checkpoint=fa['checkpoint_sha256'],tied_checkpoint=tb['checkpoint_sha256']))
        summary = dict(status={k:v['status'] for k,v in cases.items()},
                       accepted_depth_mm={k:v['last_depth_mm'] for k,v in cases.items()},common_nominal=len(rows),
                       common_last_mm=common[-1] if common else None,rows=rows)
        if rows:
            floor = np.array([.2,.5])
            tied = np.array([v['tied_Fx_Fz_n'] for v in rows])
            def force_difference(left,right):
                delta = left-right
                denominator = np.maximum(np.mean(right**2,axis=0)**.5,floor)
                return dict(component_order=['Fx','Fz'],
                            normalized_rms_pct=(100*np.mean(delta**2,axis=0)**.5/denominator).tolist(),
                            normalized_max_pct=(100*abs(delta).max(axis=0)/denominator).tolist())
            summary['force_free_minus_tied'] = force_difference(np.array([v['free_Fx_Fz_n'] for v in rows]),tied)
            summary['force_tied_minus_archive'] = {name:force_difference(tied,np.array([v['old_Fx_Fz_n'][name] for v in rows]))
                                                   for name in rows[0]['old_Fx_Fz_n']}
        refined = getattr(args,'refined',None)
        sensitivity = []
        if refined is not None and (refined/'status.json').is_file():
            rm = read(refined/'manifest.json')
            if (rm['mode']!='free' or rm['width_refinements']!=a['width_refinements']+1
                    or any(a[k]!=rm[k] for k in ('source_commit','source_sha256','source_references',
                                                  'section_level','increment_mm','observer'))):
                raise ValueError('Incompatible width-refinement case')
            fine = index(read(refined/'status.json'))
            for d in sorted(l.keys() & fine.keys()):
                if abs(d-round(d/step)*step)>=1e-12:
                    continue
                coarse,thin = l[d][1],fine[d][1]
                sides = ('minus','plus')
                sensitivity.append(dict(depth_mm=d,delta_fine_minus_coarse_Fx_Fz_n=
                    (np.array(thin['reaction_xzw_n'][:2])-coarse['reaction_xzw_n'][:2]).tolist(),
                    outward_um_by_side={s:[v['observations']['bulge'][s]['max_outward_um'] for v in (coarse,thin)] for s in sides},
                    sa={s:sa_difference(thin['observations']['sa'][s],coarse['observations']['sa'][s]) for s in sides},
                    checkpoint_sha256=[coarse['checkpoint_sha256'],thin['checkpoint_sha256']],
                    same_loading_depths=[x for x in l if x<=d]==[x for x in fine if x<=d]))
            summary['width_refinement_free'] = sensitivity
        write_json(args.output/'comparison.json',summary)
        with (args.output/'forces.csv.tmp').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['depth_mm','free_Fx_N','free_Fz_N','tied_Fx_N','tied_Fz_N',
                        'Q1_Fx_N','Q1_Fz_N','Q2_Fx_N','Q2_Fz_N','minus_outward_um','plus_outward_um'])
            for row in rows:
                w.writerow([row['depth_mm'],*row['free_Fx_Fz_n'],*row['tied_Fx_Fz_n'],
                            *row['old_Fx_Fz_n']['A33_Q1_2mm'],*row['old_Fx_Fz_n']['A33_Q2_2mm'],
                            *row['side_outward_um']])
        (args.output/'forces.csv.tmp').replace(args.output/'forces.csv')
        lines = ['# 33° 有限宽与平面应变数值对照','',
                 f"自由宽面与锁宽算例的共同名义深度数为 {len(rows)}。目标 {a['target_mm']:.3f} mm。",
                 '两者使用相同三维刀具、材料、网格和实际宽度。旧 Q1、Q2 提供已独立审查的二维基线。',
                 '两外侧面都按各自外法向计量；表中列出各侧全表面节点的最大向外位移。','',
                 '| 深度 (mm) | 旧 Q1 / Q2 Fz (N) | 锁宽 / 自由 Fz (N) | 锁宽 / 自由 Fx (N) | 两侧外鼓 (µm) | 中面 / 正侧面标记点面内位移差 RMS (µm) |',
                 '|---:|---:|---:|---:|---:|---:|']
        for row in rows:
            d = row['depth_mm']
            if d not in (0.,.0025,.01,.025,.05,.1,.15,.2,.25,common[-1]):
                continue
            old = row['old_Fx_Fz_n']
            f,t = row['free_Fx_Fz_n'],row['tied_Fx_Fz_n']
            minus,plus = row['side_outward_um']
            marker = row['marker_xz']
            lines.append(f"| {d:g} | {old['A33_Q1_2mm'][1]:.5f} / {old['A33_Q2_2mm'][1]:.5f} | "
                         f"{t[1]:.5f} / {f[1]:.5f} | {t[0]:.5f} / {f[0]:.5f} | {minus:.3f} / {plus:.3f} | "
                         f"{marker['middle']['weighted_rms_um']:.3f} / {marker['plus']['weighted_rms_um']:.3f} |")
        if rows:
            last = rows[-1]
            lines += ['',f"末共同深度 {common[-1]:g} mm。固定点共 {len(weights)} 个，按参考面积加权。",
                      '各材料截面用固定的 0.5 µm 几何带观测刀鼻原材料地址；空集及全部分支均保留。']
            lines.append('')
            for label,desc in [('minus','负侧面'),('middle','中面'),('plus','正侧面')]:
                item = last['sa'][label]
                gap = '缺测' if item['hausdorff_um'] is None else f"{item['hausdorff_um']:.3f} µm"
                lines.append(f"- {desc}，SA 集合距离 {gap}，自由/锁宽分支数 {item['branches'][0]}/{item['branches'][1]}。")
            lines += ['', '完整逐态力、云图回放所需场、各截面材料位移及 SA 集合保存在两案独立目录。'
                      '有限宽结论受宽向及截面离散影响；不同时间子步单独标记。']
            lines += ['','| 共同窗力差 | Fx RMS / 最大 (%) | Fz RMS / 最大 (%) |','|---|---:|---:|']
            for label,metric in [('自由与锁宽',summary['force_free_minus_tied']),
                                 *[(f'锁宽与旧 {k}',v) for k,v in summary['force_tied_minus_archive'].items()]]:
                rms,mx = metric['normalized_rms_pct'],metric['normalized_max_pct']
                lines.append(f'| {label} | {rms[0]:.2f} / {mx[0]:.2f} | {rms[1]:.2f} / {mx[1]:.2f} |')
            lines += ['','分母取对照轨迹的窗口均方根；Fx、Fz 分别设置 0.2 N、0.5 N 归一化下限。']
        if sensitivity:
            v = sensitivity[-1]
            coarse,fine = v['outward_um_by_side']['plus']
            lines += ['', f"宽向加密短窗的共同末深度为 {v['depth_mm']:g} mm。正侧面的最大外鼓在 8 层、"
                      f"16 层下分别为 {coarse:.3f}、{fine:.3f} µm。"]
        temp = args.output/'comparison.md.tmp'
        temp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        temp.replace(args.output/'comparison.md')


def main():
    if sys.argv[1:2] == ['compare']:
        parser = argparse.ArgumentParser(description=compare.__doc__)
        for name in ('free','tied','output'):
            parser.add_argument('--'+name,type=Path,required=True)
        parser.add_argument('--refined',type=Path)
        compare(parser.parse_args(sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--mode',choices=('free','tied'),required=True)
    parser.add_argument('--level',type=int,choices=(2,3,4,5),required=True)
    parser.add_argument('--width-refinement',type=int,choices=(0,1),default=0)
    parser.add_argument('--target',type=float,default=.25)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--seconds',type=int,required=True)
    parser.add_argument('--attempt-seconds',type=int,required=True)
    args = parser.parse_args()
    with numerical_runtime(ipc_threads=1,blas_threads=1,physical_core_affinity=True,
                           linear_threads=args.threads) as runtime:
        run(args,runtime)


if __name__ == '__main__':
    main()
