"""Read-only replay of force-bearing material addresses and fields on audited P1 states."""
import argparse
import csv
import gzip
import hashlib
import inspect
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from prototype.contact_trace import audit_coverage, geometry_metadata
from prototype.material_case import make_problem, signature
from prototype.tip_contact import TipContactTracker
from tools.material_queue_control import active
from tools.summarize_intact_mechanisms import REFERENCE_SHA, depth_key

CLOSEOUT_SHA = 'b630f5f4f6be70c3d748702de9d32a1b610d2ec16619c167c84e6757275077e4'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def write_rows(path, records):
    if not records:
        return
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def csv_from_zip(package, name):
    with package.open(name) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8')))


def catalog(study, stage1):
    data = (study/'report/intact-stage2-mechanism-closeout-20261211.zip').read_bytes()
    if digest(data) != CLOSEOUT_SHA:
        raise ValueError('Unrecognized stage 2 closeout')
    with ZipFile(io.BytesIO(data)) as archive:
        cases = csv_from_zip(archive, 'case_summary.csv')
    prior = (stage1/'release/intact-R20-four-angles-dry-lub-1500um-20261210.zip').read_bytes()
    if digest(prior) != REFERENCE_SHA:
        raise ValueError('Unrecognized stage 1 reference release')
    with ZipFile(io.BytesIO(prior)) as archive:
        bindings = json.loads(archive.read('model_and_sources.json'))['case_source_sha256s']
    for case in cases:
        if case['source'] == 'stage1_release':
            case.update(bindings[case['case_id']])
    return {case['case_id']:case for case in cases}


def bound_case(case, study, stage1):
    name = case['case_id']
    base = active(study/name) if case['source'] == 'stage2' else stage1/name
    job, = json.loads((base/'queue_status.json').read_bytes())['jobs']
    folder = Path(job['output'])
    raw = (folder/'result.json').read_bytes()
    if job['case_id'] != name or digest(raw) != case['result_sha256']:
        raise ValueError('Wrong numerical result for ' + name)
    report = json.loads(raw)
    count, bound = audit_coverage(folder, report)
    if (bound['audit_sha256'] != case['audit_sha256'] or count != int(case['audited'])
            or count != len(report['steps']) or case['audit'] != 'completed'):
        raise ValueError('Incomplete authenticated prefix for ' + name)
    for i, proof in enumerate(bound['rows']):
        if (not proof['passed'] or not proof['trajectory_passed'] or proof['min_j'] <= 0
                or not 0 <= proof['residual_n'] <= (1e-6 if i == 0 else 1e-4)):
            raise ValueError(f'Unqualified state {name}/{i}')
    return folder, base/'exports'/name, report, bound['rows']


def load_state(folder, index, proof):
    raw = (folder/'states'/f'{index:04d}.npz').read_bytes()
    if digest(raw) != proof['checkpoint_sha256']:
        raise ValueError(f'Checkpoint identity mismatch at {index}')
    return np.load(io.BytesIO(raw), allow_pickle=False)


def construction(report):
    settings = report['settings']
    keys = inspect.signature(make_problem).parameters
    p = make_problem(**{k:v for k,v in settings.items() if k in keys})
    p.ipc.set_num_threads(1)
    # Producer versions encode tuples as JSON lists.
    if json.loads(json.dumps(signature(p))) != report['signature'] or p.mesh.quadrilaterals is not None:
        raise ValueError('Replay geometry, contact, material or history identity differs from the source')
    config, dhat, facets, _ = geometry_metadata(report)
    tracker = TipContactTracker(p.rest, p.mesh.triangles, p.n, config, dhat, facets,
                                report['resolved_model']['geometry']['landmarks'])
    return p, tracker


def identity(name, index, proof):
    return dict(case_id=name, index=index, depth_mm=proof['depth_mm'],
                checkpoint_sha256=proof['checkpoint_sha256'], accepted_record_sha256=proof['accepted_record_sha256'])


def tributaries(tracker):
    nodes = np.r_[tracker.edges[:,0], tracker.edges[-1,1]]
    if not np.array_equal(tracker.edges[:-1,1], tracker.edges[1:,0]):
        raise ValueError('Disconnected reference upper boundary')
    offsets = tracker.s[nodes] - tracker.origin
    bounds = np.r_[offsets[0], (offsets[:-1]+offsets[1:])*.5, offsets[-1]]
    return {int(node):i for i,node in enumerate(nodes)}, bounds


def footprint_stats(terms, ranks, bounds):
    """Positive-stencil center, actual witness span and union of FE nodal tributaries."""
    nodal = {}
    total = moment = 0.
    for t in terms:
        f, offset = t['fn_N'], t['S_minus_S0_mm']
        total += f
        moment += f*offset
        for node, w in zip(t['body_edge'], (1-t['edge_alpha'], t['edge_alpha'])):
            if w > 0:
                rank = ranks[node]
                load, first = nodal.get(rank, (0.,0.))
                nodal[rank] = load+w*f, first+w*f*offset
    components = []
    for k in sorted(nodal):
        load, first = nodal[k]
        if not components or k != components[-1][-1]+1:
            components.append([])
        components[-1].append(k)
    intervals = []
    for indices in components:
        load = sum(nodal[k][0] for k in indices)
        first = sum(nodal[k][1] for k in indices)
        intervals.append([bounds[indices[0]], bounds[indices[-1]+1], load, first/load])
    offsets = [t['S_minus_S0_mm'] for t in terms]
    return dict(center_mm=moment/total if total else None,
                fn_positive_N=total, active_nodes=len(nodal), component_count=len(intervals),
                width_mm=sum(b-a for a,b,_,_ in intervals),
                point_span_mm=max(offsets)-min(offsets) if offsets else None,
                components=compact(intervals))


def native_terms(p, tracker, x, step):
    """Keep signed closure of every tool stencil and positive witnesses on the original top."""
    coll = p.collisions(x)
    signed = np.zeros(2)
    terms = []
    off_top = 0
    for kind, stencils in (('EV',coll.ev_collisions),('VV',coll.vv_collisions)):
        for st in stencils:
            ids = np.asarray(st.vertex_ids(p.cmesh.edges,p.cmesh.faces))
            nodes = p.surface[ids[ids >= 0]]
            tool_mask = nodes >= p.n
            body, tool = nodes[~tool_mask], nodes[tool_mask]
            if not (len(tool) and len(body)):
                continue
            gradient = p.barrier.gradient(st,x[nodes].ravel()).reshape(-1,2)
            reaction = -gradient[tool_mask].sum(axis=0)
            signed += reaction
            if len(body) == 1 and int(body[0]) in tracker.top_node_edge:
                edge = tracker.top_node_edge[int(body[0])]
                u = float(body[0] == edge[1])
            elif len(body) == 2 and tuple(sorted(body)) in tracker.top_edge_map:
                edge = tracker.top_edge_map[tuple(sorted(body))]
                u = tracker._projection(x[tool[0]], *x[edge])
            else:
                off_top += 1
                continue
            body_point = (1-u)*x[edge[0]]+u*x[edge[1]]
            t = tracker._projection(body_point,*x[tool]) if len(tool)==2 else 0.
            tool_point = (1-t)*x[tool[0]]+t*x[tool[-1]]
            direction = tool_point-body_point
            gap = float(np.linalg.norm(direction))
            if gap <= 0:
                raise ValueError('Undefined contact normal')
            fn = float(reaction @ direction/gap)
            if fn <= 0:
                continue
            if not gap < p.dhat:
                raise ValueError('Positive barrier load outside activation distance')
            offset = float((1-u)*tracker.s[edge[0]]+u*tracker.s[edge[1]]-tracker.origin)
            part = tracker._blade_part(tool)
            at_pole = bool(np.linalg.norm(tool_point-x[tracker.tip_node]) <= tracker.tolerance)
            terms.append(dict(kind=kind, part=part, body_edge=list(map(int,edge)), edge_alpha=u,
                              tool_nodes=list(map(int,tool)), tool_alpha=t, S_minus_S0_mm=offset,
                              gap_mm=gap, fn_N=fn, at_pole=at_pole))
    ref = [step['reaction_normal_fx_n'],step['reaction_normal_fz_n']]
    np.testing.assert_allclose(signed,ref,rtol=2e-8,atol=2e-8)
    # The producer independently recorded positive nose terms. Check magnitudes
    # and reference addresses, including all contacts on disconnected arcs.
    saved = step['nose_native_candidates']
    expected = sorted((n['repulsive_term_n'],float((1-n['edge_alpha'])*tracker.s[n['edge_nodes'][0]]+
                       n['edge_alpha']*tracker.s[n['edge_nodes'][1]]-tracker.origin)) for n in saved)
    actual = sorted((t['fn_N'],t['S_minus_S0_mm']) for t in terms if t['part']=='nose')
    # At exact symmetry two stencils can exchange magnitude order within roundoff.
    key = lambda v: (round(v[1],10),round(v[0],10))
    np.testing.assert_allclose(sorted(actual,key=key),sorted(expected,key=key),rtol=2e-8,atol=2e-9)
    return terms, float(np.max(np.abs(signed-ref))), off_top


def replay_contact(case, study, stage1, dest, limit=None):
    folder, export, report, proof = bound_case(case,study,stage1)
    p, tracker = construction(report)
    ranks, bounds = tributaries(tracker)
    observations = json.loads((export/'independent_sa.json').read_bytes())
    if observations['result_sha256'] != case['result_sha256'] or len(observations['rows']) != len(proof):
        raise ValueError('Wrong independent SA source')
    records = []
    dest.mkdir(parents=True,exist_ok=True)
    # Stream the individual stencil witnesses to avoid keeping a large history in RAM.
    with gzip.open(dest/'positive_stencils.csv.gz.tmp','wt',encoding='utf-8',newline='') as stream:
        writer = None
        for i,row in enumerate(proof[:limit]):
            step, obs = report['steps'][i], observations['rows'][i]
            if any(obs[k] != row[k] for k in ('checkpoint_sha256','accepted_record_sha256','depth_mm')):
                raise ValueError('Band observations refer to another state')
            with load_state(folder,i,row) as state:
                if i == 0:
                    np.testing.assert_array_equal(state['reference_xy'],p.rest)
                    np.testing.assert_array_equal(state['triangles'],p.mesh.triangles)
                x = state['positions']
            terms, closure, off_top = native_terms(p,tracker,x,step)
            nose = [t for t in terms if t['part']=='nose']
            pole = sorted({round(t['S_minus_S0_mm'],12) for t in nose if t['at_pole']})
            wide = obs['observations']['wide']
            idx = identity(case['case_id'],i,row)
            item = dict(idx,Fz_N=row['reaction_fz_n'],Fy_N=row['reaction_x_n'],
                        native_normal_closure_N=closure,non_top_cross_stencils=off_top,
                        SA_pole_contact_mm=pole[0] if len(pole)==1 else None,
                        pole_contact_candidates_mm=compact(pole), wide_pole_mm=wide['pole_offset_mm'],
                        wide_candidates_mm=compact(wide['pole_candidates_mm']),
                        wide_nose_intervals_mm=compact(wide['nose_offset_intervals_mm']))
            for scope, group in (('nose',nose),('blade',terms)):
                item.update({scope+'_'+k:v for k,v in footprint_stats(group,ranks,bounds).items()})
            item['SA_contact_mm'] = item['nose_center_mm']
            records.append(item)
            for t in terms:
                out = dict(idx, **t)
                for k in ('body_edge','tool_nodes'):
                    out[k] = compact(out[k])
                if writer is None:
                    writer = csv.DictWriter(stream,fieldnames=list(out))
                    writer.writeheader()
                writer.writerow(out)
    write_rows(dest/'contact.csv.tmp',records)
    (dest/'positive_stencils.csv.gz.tmp').replace(dest/'positive_stencils.csv.gz')
    (dest/'contact.csv.tmp').replace(dest/'contact.csv')
    print(case['case_id'],len(records),'contact states',flush=True)


def replay_friction(case, study, stage1, dest, limit=None):
    """Native tangential kinematics on the same repulsive nose stencils as the footprint."""
    folder, _, report, proof = bound_case(case,study,stage1)
    p, tracker = construction(report)
    end = .7 if float(case['surface_um'])==1.25 else .9
    with gzip.open(dest/'positive_stencils.csv.gz','rt',newline='') as stream:
        from itertools import groupby
        by_index = {int(i):list(rows) for i,rows in groupby(csv.DictReader(stream),key=lambda r:r['index'])}
    histories = []
    for i,row in enumerate(proof[:limit]):
        if row['depth_mm']>end+1e-10:
            break
        step=report['steps'][i]
        weights={}
        for source in by_index.get(i,[]):
            if source['checkpoint_sha256']!=row['checkpoint_sha256']:
                raise ValueError('Wrong friction/contact checkpoint')
            if source['part']!='nose':
                continue
            tool,edge = json.loads(source['tool_nodes']),json.loads(source['body_edge'])
            if source['kind']=='EV' and len(tool)==1:
                body=edge
            else:
                u=float(source['edge_alpha'])
                if u not in (0.,1.):
                    raise ValueError('Body vertex did not map to an endpoint')
                body=[edge[int(u)]]
            key=(source['kind'],tuple(sorted(body+tool)))
            if key in weights:
                raise ValueError('Duplicate native nose stencil')
            weights[key]=float(source['fn_N'])
        with load_state(folder,i,row) as state:
            x=state['positions']
            du=x-state['previous_positions']
            dt=float(state['material_dt_s'])
        p.set_friction_dt(dt)
        threshold=p.friction_smoothing_mm/dt
        np.testing.assert_allclose(threshold,p.friction_velocity_mm_s,atol=1e-12,rtol=0)
        lag=p.lag(x)
        tool_force=np.zeros(2)
        work=nose_work=speed_moment=above=matched=0.
        seen=set()
        if lag is not None:
            for kind,stencils in (('EV',lag.ev_collisions),('VV',lag.vv_collisions)):
                for st in stencils:
                    ids=np.asarray(st.vertex_ids(p.cmesh.edges,p.cmesh.faces))
                    nodes=p.surface[ids[ids>=0]]
                    delta=du[nodes].ravel()
                    gradient=p.friction.gradient(st,delta).reshape(-1,2)
                    dw=float(gradient.ravel()@delta)
                    work+=dw
                    tool=nodes[nodes>=p.n]
                    tool_force-=gradient[nodes>=p.n].sum(axis=0)
                    if not len(tool) or tracker._blade_part(tool)!='nose':
                        continue
                    nose_work+=dw
                    key=(kind,tuple(sorted(nodes.tolist())))
                    if key not in weights:
                        continue
                    if key in seen:
                        raise ValueError('Duplicate lagged tangential stencil')
                    seen.add(key)
                    vt=float(np.linalg.norm(st.tangent_basis.T@st.relative_velocity(delta)))/dt
                    fn=weights[key]
                    matched+=fn
                    speed_moment+=fn*vt
                    if vt>=threshold:
                        above+=fn
        if seen!=weights.keys():
            raise ValueError('Missing native friction kinematics for positive nose contact')
        np.testing.assert_allclose(tool_force,[step['reaction_friction_fx_n'],step['reaction_friction_fz_n']],atol=2e-8,rtol=2e-8)
        np.testing.assert_allclose(work,step['friction_work_n_mm'],atol=1e-10,rtol=1e-8)
        np.testing.assert_allclose(nose_work,step['contact_accounting']['parts'].get('nose',{}).get('friction_work_n_mm',0.),atol=1e-10,rtol=1e-8)
        histories.append(dict(identity(case['case_id'],i,row),positive_nose_stencils=len(seen),
            positive_nose_load_N=matched,epsilon_v_mm_s=threshold,
            nose_fn_weighted_abs_vt_mm_s=speed_moment/matched if matched else None,
            nose_fn_fraction_above_epsilon=above/matched if matched else None,
            native_nose_friction_work_increment_Nmm=nose_work,native_all_friction_work_increment_Nmm=work))
    write_rows(dest/'friction.csv',histories)
    print(case['case_id'],len(histories),'native tangential states',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['contact','fields','friction'])
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--stage1',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--case',required=True)
    parser.add_argument('--limit',type=int,help='Read only this prefix for a separate smoke output')
    args = parser.parse_args()
    case = catalog(args.study,args.stage1)[args.case]
    if args.mode == 'contact':
        replay_contact(case,args.study,args.stage1,args.output/args.case,args.limit)
    elif args.mode == 'friction':
        replay_friction(case,args.study,args.stage1,args.output/args.case,args.limit)
    else:
        from tools.intact_surface_fields import replay_fields
        replay_fields(case,args.study,args.stage1,args.output/args.case,args.limit)


if __name__ == '__main__':
    main()
