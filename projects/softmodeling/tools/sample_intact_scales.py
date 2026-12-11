"""Finite physical-radius integrals at authenticated intact indentation states."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from mechanics.finite_strain import response
from prototype.contact_trace import audit_coverage
from tools.intact_surface_fields import reference_semidisk, reference_surface_mean, verify_energy
from tools.material_queue_control import active
from tools.replay_intact_drivers import (CLOSEOUT_SHA, bound_case, construction, digest, footprint_stats,
                                         identity, load_state, native_terms, tributaries, write_rows)
from tools.verify_intact_numerics import stored_stress


def case_source(study, name, legacy):
    if name in legacy:
        folder, _, report, proofs = bound_case(legacy[name],study,None)
        return folder,report,proofs,legacy[name]['audit_sha256']
    base = active(study/name)
    job, = json.loads((base/'queue_status.json').read_bytes())['jobs']
    manifest = json.loads((base/'manifest.json').read_bytes())
    entry, = manifest['jobs']
    folder = Path(job['output'])
    report = json.loads((folder/'result.json').read_bytes())
    if not report['source_sha256'] or any(manifest['source_sha256'].get(k) != v for k,v in report['source_sha256'].items()):
        raise ValueError('Producer fingerprint differs from the submitted manifest: '+name)
    count, auth = audit_coverage(folder,report)
    if (job['case_id'] != name or entry['case_id'] != name or report['case_id'] != name or
            not count or count != len(report['steps']) or report['resolved_model'] != entry['resolved_model'] or
            not all(row['passed'] and row['trajectory_passed'] and row['min_j'] > 0 and
                    0 <= row['residual_n'] <= (1e-6 if i==0 else 1e-4) for i,row in enumerate(auth['rows']))):
        raise ValueError('Unauthenticated accepted chain: '+name)
    return folder,report,auth['rows'],auth['audit_sha256']


def sample(folder, report, proofs, audit_sha, output):
    p,tracker = construction(report)
    n = report['case_id']
    tri, grad = p.mesh.triangles, p.mesh.bulk_data[1]
    vertices = p.mesh.local_sn[tri]
    bmin,bmax = vertices.min(axis=1),vertices.max(axis=1)
    edges = tracker.edges
    edge_s = tracker.s[edges]
    ref_len = np.diff(edge_s,axis=1).ravel()
    if np.any(ref_len <= 0):
        raise ValueError('Material boundary arclength must increase')
    ranks,bounds = tributaries(tracker)
    depths = np.array([row['depth_mm'] for row in proofs])
    requested = [.50,.70,.7205,.769]
    angle = int(report['settings']['angle'])
    if angle == 45:
        requested += [.773,.774,.826,.833]
    if angle == 57:
        requested += [.864,.874,.969,.971]
    selected = {i for i,d in enumerate(depths) if abs(d/.025-round(d/.025))<1e-8}
    selected.update([0,len(proofs)-1])
    queries = []
    for d in sorted(set(requested+[.72,.7225,.7675,.77,.8,.9])):
        exact = np.flatnonzero(abs(depths-d) < 1e-10)
        if len(exact):
            matches=[('exact',int(exact[0]))]
        elif depths[0] < d < depths[-1]:
            hi=int(np.searchsorted(depths,d))
            matches=[('lower',hi-1),('upper',hi)]
        else:
            matches=[('outside',None)]
        for mode,i in matches:
            queries.append(dict(case_id=n,requested_mm=d,match=mode,depth_mm=None if i is None else depths[i],
                                checkpoint_sha256='' if i is None else proofs[i]['checkpoint_sha256']))
            if i is not None:
                selected.add(i)
    settings=report['settings']
    tag=dict(condition='DRY' if '_DRY_' in n else 'LUB',angle_deg=angle,
             h_um=settings['surface_spacing']*1000,R_um=settings['tip_radius']*1000,
             d_act_um=settings['dhat']*1000)
    reactions, averages = [], []
    ge,bulk=p.material.moduli()
    gv=p.material.moduli(True)[0]
    max_stress_error=max_w_error=max_force_error=0.
    for i,(step,proof) in enumerate(zip(report['steps'],proofs)):
        ids=identity(n,i,proof)
        candidates=step['nose_native_candidates']
        weights=np.array([v['repulsive_term_n'] for v in candidates])
        if np.any(weights <= 0):
            raise ValueError('Invalid stored positive footprint')
        offsets=[(1-v['edge_alpha'])*tracker.s[v['edge_nodes'][0]]+v['edge_alpha']*tracker.s[v['edge_nodes'][1]]-tracker.origin for v in candidates]
        center=float(np.average(offsets,weights=weights)) if len(weights) else None
        observations=dict(Fz_N=proof['reaction_fz_n'],Fy_N=proof['reaction_x_n'],SA_contact_mm=center,
                          nose_positive_N=float(weights.sum()),nose_terms=len(weights))
        reactions.append(dict(ids,**tag,**observations))
        if i not in selected:
            continue
        with load_state(folder,i,proof) as state:
            x,prev,A=state['positions'],state['previous_material_metric'],state['material_metric']
            dt=float(state['material_dt_s'])
            if i==0:
                np.testing.assert_array_equal(state['reference_xy'],p.rest)
                np.testing.assert_array_equal(state['triangles'],tri)
        np.testing.assert_allclose(dt,(depths[i]-(depths[i-1] if i else p.start))/p.loading_rate,atol=1e-12)
        terms,err,_=native_terms(p,tracker,x,step)
        max_force_error=max(max_force_error,err)
        foot=footprint_stats([term for term in terms if term['part']=='nose'],ranks,bounds)
        if center is None:
            assert foot['center_mm'] is None
        else:
            np.testing.assert_allclose(foot['center_mm'],center,atol=1e-10)
        F=np.eye(2)+np.einsum('eai,eaJ->eiJ',(x[:p.n]-p.rest[:p.n])[tri],grad)
        np.testing.assert_allclose(np.min(np.linalg.det(F)),proof['min_j'],rtol=1e-7,atol=1e-9)
        stored=verify_energy(F,A,p,step['material']['stored_energy_n_mm'])
        stretch=np.linalg.norm(x[edges[:,1]]-x[edges[:,0]],axis=1)/ref_len
        poles=step['tip_contact']['nearest_projection_candidates']
        if not poles:
            raise ValueError('Geometric projection unavailable')
        neighborhoods=[]
        for branch,pole in enumerate(poles):
            sc=pole['reference_s_mm']
            for r_um in (25,50,100):
                cells,area=reference_semidisk(vertices,bmin,bmax,np.array([sc,p.config.height_mm]),r_um/1000)
                neighborhoods.append((branch,sc,r_um,cells,area))
        use=np.unique(np.concatenate([row[3] for row in neighborhoods]))
        q=response(F[use],prev[use],dt,p.material,tangent=False,kinematics='plane_strain')
        np.testing.assert_allclose(q['metric'],A[use],rtol=2e-8,atol=5e-10)
        np.testing.assert_allclose(q['energy'],stored[use],rtol=2e-8,atol=2e-10)
        j=q['J']; ft=F[use].transpose(0,2,1)
        sigma=q['P']@ft/j[:,None,None]
        zz=q['plane_stress_residual']/j
        sigma_check=stored_stress(F[use],A[use],ge,gv,bulk)@ft/j[:,None,None]
        zz_check=3*bulk*(j-1)-sigma_check.trace(axis1=1,axis2=2)
        np.testing.assert_allclose(sigma,sigma_check,rtol=2e-8,atol=2e-9)
        np.testing.assert_allclose(zz,zz_check,rtol=2e-8,atol=2e-9)
        max_w_error=max(max_w_error,float(np.max(abs(q['energy']-stored[use]))))
        max_stress_error=max(max_stress_error,float(np.max(abs(sigma-sigma_check))),float(np.max(abs(zz-zz_check))))
        principal=np.maximum(np.linalg.eigvalsh(sigma)[:,-1],zz)
        for branch,sc,r_um,cells,area in neighborhoods:
            pos=np.searchsorted(use,cells)
            averages.append(dict(ids,**tag,projection_branch=branch,n_projections=len(poles),pole_S_minus_S0_mm=sc-tracker.origin,
                r_um=r_um,ref_area_mm2=float(area.sum()),cells=len(cells),
                W_MPa=float(np.average(q['energy'][pos],weights=area)),
                sigma1_MPa=float(np.average(principal[pos],weights=area)),
                lambda_s=reference_surface_mean(edge_s,stretch,sc,r_um/1000),
                nose_components=foot['component_count'],nose_width_mm=foot['width_mm'],**observations))
    output.mkdir(parents=True,exist_ok=True)
    write_rows(output/'averages.csv',averages)
    write_rows(output/'forces.csv',reactions)
    write_rows(output/'coverage.csv',queries)
    summary=dict(case_id=n,**tag,audited=len(proofs),audited_mm=depths[-1],target_mm=report['target_mm'],
                 status=report['status'],result_sha256=digest((folder/'result.json').read_bytes()),
                 audit_sha256=audit_sha,max_stress_check_MPa=max_stress_error,max_energy_check_MPa=max_w_error,
                 max_normal_check_N=max_force_error,field_states=len(selected),min_J=min(p['min_j'] for p in proofs),
                 max_positive_residual_N=max(p['residual_n'] for p in proofs[1:]) if len(proofs)>1 else None,
                 preparation_residual_N=proofs[0]['residual_n'],rejected=len(report['rejected_load_attempts']))
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('cases',nargs='+')
    args=ap.parse_args()
    raw=(args.study/'report/intact-stage2-mechanism-closeout-20261211.zip').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CLOSEOUT_SHA:
        raise ValueError('Unrecognized parent case catalogue')
    with ZipFile(io.BytesIO(raw)) as z:
        legacy={r['case_id']:r for r in csv.DictReader(io.TextIOWrapper(z.open('case_summary.csv'))) if r['source']=='stage2'}
    for name in args.cases:
        folder,report,proofs,audit_sha=case_source(args.study,name,legacy)
        sample(folder,report,proofs,audit_sha,args.output/name)
        print(name,len(proofs),proofs[-1]['depth_mm'],flush=True)


if __name__=='__main__':
    main()
