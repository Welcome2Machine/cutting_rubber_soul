"""Surface and reference-area field extraction for the intact P1 mechanism comparisons."""
import csv
import json

import numpy as np

from mechanics.finite_strain import response
from tools.replay_intact_drivers import bound_case, compact, construction, identity, load_state, write_rows

EVENTS = {'lub_event':.7205, 'dry_event':.7690}
QUANTITIES = ('lambda_s','sigma1_MPa','p_MPa')


def sample_requests(depths, angle, end):
    wanted = {f'anchor_{d:g}':d for d in (.25,.5,.7,.9) if d <= end+1e-10}
    if angle == 33:
        wanted.update(EVENTS)
    definitions = []
    for label,d in wanted.items():
        ids = np.flatnonzero(abs(depths-d)<1e-10)
        if len(ids):
            definitions.append((label,d,'exact',int(ids[0])))
        elif depths[0] < d < depths[-1]:
            upper = int(np.searchsorted(depths,d))
            definitions.extend([(label,d,'lower',upper-1),(label,d,'upper',upper)])
        else:
            definitions.append((label,d,'outside',None))
    return definitions


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def disk_areas(vertices, center, radius):
    """Exact P1 triangle/disk intersection area from the oriented boundary integral."""
    q = vertices-center
    signed = np.zeros(len(q))
    for j in range(3):
        a, b = q[:,j], q[:,(j+1)%3]
        delta = b-a
        aa = np.einsum('ij,ij->i',delta,delta)
        ab = np.einsum('ij,ij->i',a,delta)
        cc = np.einsum('ij,ij->i',a,a)-radius**2
        discriminant = ab**2-aa*cc
        root = np.sqrt(np.maximum(discriminant,0))
        t1 = np.clip((-ab-root)/aa,0,1)
        t2 = np.clip((-ab+root)/aa,0,1)
        # A tangent is a legitimate split. A line missing the disk needs no split.
        t1[discriminant<0] = 0.
        t2[discriminant<0] = 0.
        edges = np.column_stack((np.zeros(len(q)),t1,t2,np.ones(len(q))))
        for k in range(3):
            u = a+edges[:,k,None]*delta
            v = a+edges[:,k+1,None]*delta
            mid = (u+v)*.5
            inside = np.einsum('ij,ij->i',mid,mid) <= radius**2
            area2 = cross(u,v)
            sector2 = radius**2*np.arctan2(area2,np.einsum('ij,ij->i',u,v))
            signed += .5*np.where(inside,area2,sector2)
    return abs(signed)


def surface_cells(tri, edges):
    lookup = {tuple(sorted(e)):i for i,e in enumerate(edges)}
    owner = np.full(len(edges),-1,dtype=int)
    for elem,nodes in enumerate(tri):
        for a,b in ((0,1),(1,2),(2,0)):
            index = lookup.get(tuple(sorted((nodes[a],nodes[b]))))
            if index is not None:
                if owner[index] != -1:
                    raise ValueError('Surface edge has two owning cells')
                owner[index] = elem
    if np.any(owner < 0):
        raise ValueError('Original surface edge has no owning cell')
    return owner


def peak_summary(values, lo, hi):
    """Keep the closures of ALL winning surface intervals, including ties."""
    valid = hi > lo+1e-13
    if not np.any(valid):
        return None, []
    peak = float(np.max(values[valid]))
    hit = valid & np.isclose(values,peak,rtol=1e-11,atol=1e-12)
    spans = []
    for a,b in zip(lo[hit],hi[hit]):
        if spans and a <= spans[-1][1]+1e-11:
            spans[-1][1] = max(spans[-1][1],b)
        else:
            spans.append([a,b])
    return peak, spans


def flank_intervals(offsets, x_relative):
    """Clip each current P1 surface segment at the laboratory blade centerline."""
    lo, hi = offsets.T
    a, b = x_relative.T
    left_lo, left_hi = lo.copy(), hi.copy()
    right_lo, right_hi = lo.copy(), hi.copy()
    left_hi[(a>=0)&(b>=0)] = lo[(a>=0)&(b>=0)]
    right_hi[(a<=0)&(b<=0)] = lo[(a<=0)&(b<=0)]
    # A full edge on the centerline belongs to the overall domain only.
    crossing = a*b < 0
    cut = np.zeros_like(a)
    cut[crossing] = lo[crossing] + (hi-lo)[crossing]*(-a[crossing])/(b-a)[crossing]
    rising = crossing & (a < 0)
    falling = crossing & (a > 0)
    left_hi[rising], right_lo[rising] = cut[rising], cut[rising]
    left_lo[falling], right_hi[falling] = cut[falling], cut[falling]
    return {'all':(lo,hi),'left':(left_lo,left_hi),'right':(right_lo,right_hi)}


def reference_semidisk(vertices, bmin, bmax, center, radius):
    """Clip a reference half disk on the original straight free surface."""
    ids = np.flatnonzero(np.all(bmin <= center+radius, axis=1) & np.all(bmax >= center-radius, axis=1))
    area = disk_areas(vertices[ids], center, radius)
    valid = area > 32*np.finfo(float).eps*radius**2
    ids, area = ids[valid], area[valid]
    np.testing.assert_allclose(area.sum(), np.pi*radius**2/2, rtol=2e-8, atol=1e-15)
    return ids, area


def reference_regions(vertices, bmin, bmax, centers, height, radius):
    result = []
    for label,branch,s in centers:
        for multiple in (2,5):
            ids, area = reference_semidisk(vertices,bmin,bmax,np.array([s,height]),multiple*radius)
            result.append((label,branch,s,multiple,ids,area))
    return result


def reference_surface_mean(edges_s, stretch, center, radius):
    """Integrate constant P1 tangential stretch over exactly 2r in reference arclength."""
    length = np.maximum(0., np.minimum(edges_s[:,1],center+radius)-np.maximum(edges_s[:,0],center-radius))
    np.testing.assert_allclose(length.sum(), 2*radius, rtol=1e-9, atol=1e-13)
    return float(length @ stretch / length.sum())


def verify_energy(F, metric, p, stored):
    """Independent all-cell stored energy at sampled depths for alpha=2 cases."""
    if p.material.alpha_eq != (2.,) or p.material.alpha_ov != (2.,):
        raise ValueError('This field comparison expects the requested alpha=2 materials')
    ge,bulk = p.material.moduli()
    gv = p.material.moduli(True)[0]
    J = np.linalg.det(F)
    scale = J**(-2/3)
    tr_equil = np.sum(F*F,axis=(1,2))+1.
    tr_branch = np.sum((F@metric[:,:2,:2])*F,axis=(1,2))+metric[:,2,2]
    density = .5*(ge*(scale*tr_equil-3)+gv*(scale*tr_branch-3)+bulk*(J-1)**2)
    total = float((p.mesh.bulk_data[0]*p.config.width_mm)@density)
    np.testing.assert_allclose(total,stored,rtol=2e-8,atol=1e-10)
    return density


def replay_fields(case,study,stage1,dest,limit=None):
    name = case['case_id']
    folder, export, report, proofs = bound_case(case,study,stage1)
    p, tracker = construction(report)
    dest.mkdir(parents=True,exist_ok=True)
    tri = p.mesh.triangles
    sn = p.mesh.local_sn
    grad = p.mesh.bulk_data[1]
    vertices = sn[tri]
    bmin,bmax = vertices.min(axis=1),vertices.max(axis=1)
    top = tracker.edges
    owners = surface_cells(tri,top)
    h, s0 = p.config.height_mm, tracker.origin
    ref_s = tracker.s[top]-s0
    ref_len = np.diff(ref_s,axis=1).ravel()
    radius = float(case['radius_um'])*1e-3
    np.testing.assert_allclose(tracker.metadata['tip_radius_mm'],radius,atol=1e-10)
    end = .7 if float(case['surface_um'])==1.25 else .9
    selected = [row for row in proofs if row['depth_mm']<=end+1e-10][:limit]
    depths = np.array([r['depth_mm'] for r in selected])
    requests = sample_requests(depths,int(case['angle_deg']),end)
    profile_ids = {i for _,_,_,i in requests if i is not None}
    with (export/'energy_balance.csv').open() as stream:
        energy_ledger = list(csv.DictReader(stream))
    if len(energy_ledger) != len(proofs):
        raise ValueError('Incomplete native energy export')
    histories, regions, profiles, peaks = [],[],[],[]
    work = friction = visc = tool_friction = 0.
    prev_depth, prev_fz = p.start, 0.
    for i,proof in enumerate(selected):
        step = report['steps'][i]
        mat = step['material']
        idx = identity(name,i,proof)
        depth = proof['depth_mm']
        ledger = energy_ledger[i]
        if (ledger['source_checkpoint_sha256']!=proof['checkpoint_sha256'] or
                ledger['accepted_record_sha256']!=proof['accepted_record_sha256']):
            raise ValueError('Energy ledger has a different accepted history')
        with load_state(folder,i,proof) as state:
            if i==0:
                np.testing.assert_array_equal(state['reference_xy'],p.rest)
                np.testing.assert_array_equal(state['triangles'],tri)
            x, previous_A, A = state['positions'],state['previous_material_metric'],state['material_metric']
            dt = float(state['material_dt_s'])
        np.testing.assert_allclose(dt,(depth-prev_depth)/p.loading_rate,atol=1e-12)
        F = np.eye(2)+np.einsum('eai,eaJ->eiJ',(x[:p.n]-p.rest[:p.n])[tri],grad)
        np.testing.assert_allclose(np.min(np.linalg.det(F)),proof['min_j'],rtol=1e-7,atol=1e-9)
        centers = [('fixed',0,s0)]
        nearest = step['tip_contact']['nearest_projection_candidates']
        for j,v in enumerate(nearest):
            centers.append(('pole_projection',j,v['reference_s_mm']))
        if not nearest:
            raise ValueError('Missing unfiltered pole projection for the sampling neighborhood')
        neighborhoods = reference_regions(vertices,bmin,bmax,centers,h,radius)
        needed = np.unique(np.concatenate([owners]+[v[-2] for v in neighborhoods]))
        q = response(F[needed],previous_A[needed],dt,p.material,tangent=False,kinematics='plane_strain')
        np.testing.assert_allclose(q['metric'],A[needed],rtol=2e-8,atol=5e-10)
        J = q['J']
        sigma = (q['P']@F[needed].transpose(0,2,1))/J[:,None,None]
        np.testing.assert_allclose(sigma[:,0,1],sigma[:,1,0],rtol=2e-8,atol=5e-10)
        inplane = np.linalg.eigvalsh(sigma)[:,-1]
        zz = q['plane_stress_residual']/J
        first = np.maximum(inplane,zz)
        pressure = -(sigma[:,0,0]+sigma[:,1,1]+zz)/3
        surface = np.searchsorted(needed,owners)
        stretch = np.linalg.norm(x[top[:,1]]-x[top[:,0]],axis=1)/ref_len
        quantities = (stretch,first[surface],pressure[surface])
        faces = flank_intervals(ref_s,x[top,0]-x[tracker.tip_node,0])
        domains = [('surface',0,None)]
        domains.extend(('near5R',branch,sc-s0) for label,branch,sc in centers if label=='pole_projection')
        for domain,branch,sc in domains:
            for side,(lo,hi) in faces.items():
                row = dict(idx,domain=domain,projection_branch=branch,side=side)
                if sc is not None:
                    lo,hi = np.maximum(lo,sc-5*radius),np.minimum(hi,sc+5*radius)
                for key,values in zip(QUANTITIES,quantities):
                    peak,spans = peak_summary(values,lo,hi)
                    row[key+'_max'] = peak
                    row[key+'_S_intervals_mm'] = compact(spans)
                peaks.append(row)
        for label,branch,sc,multiple,elems,area in neighborhoods:
            w = q['energy'][np.searchsorted(needed,elems)]
            best = np.isclose(w,w.max(),rtol=1e-11,atol=1e-12)
            regions.append(dict(idx,center=label,projection_branch=branch,center_S_minus_S0_mm=sc-s0,
                pole_band_status=step['tip_contact']['status'],multiple_R=multiple,radius_mm=multiple*radius,
                area_mm2=area.sum(),element_count=len(elems),W_mean_MPa=np.average(w,weights=area),
                W_max_MPa=w.max(),max_cells=compact(elems[best].tolist()),
                max_cell_ref_centroids_SN_mm=compact(vertices[elems[best]].mean(axis=1).tolist()),
                max_cell_intersect_areas_mm2=compact(area[best].tolist())))
        if i in profile_ids:
            density = verify_energy(F,A,p,mat['stored_energy_n_mm'])
            np.testing.assert_allclose(q['energy'],density[needed],rtol=2e-8,atol=2e-10)
            for e,(n0,n1) in enumerate(top):
                profiles.append(dict(idx,edge=e,node_a=n0,node_b=n1,element=owners[e],
                    S_a_minus_S0_mm=ref_s[e,0],S_b_minus_S0_mm=ref_s[e,1],
                    x_a_rel_pole_mm=x[n0,0]-x[tracker.tip_node,0],x_b_rel_pole_mm=x[n1,0]-x[tracker.tip_node,0],
                    z_a_mm=x[n0,1],z_b_mm=x[n1,1],lambda_s=stretch[e],sigma1_MPa=first[surface[e]],
                    sigma1_inplane_MPa=inplane[surface[e]],sigma_out_MPa=zz[surface[e]],p_MPa=pressure[surface[e]]))
        fz = proof['reaction_fz_n']
        dw = (depth-prev_depth)*.5*(prev_fz+fz)
        df, dv = step['friction_work_n_mm'],mat['viscous_dissipation_increment_n_mm']
        work += dw
        friction += df
        visc += dv
        parts = step['contact_accounting']['parts']
        tool_friction += sum(v['friction_work_n_mm'] for key,v in parts.items()
                             if key in ('nose','left_flank','right_flank','left_shank','right_shank','top_cap'))
        U,barrier = mat['stored_energy_n_mm'],step['barrier_energy_n_mm']
        defect = work-U-friction-visc-barrier
        for key,value in [('Fz_N',fz),('Fx_N',proof['reaction_x_n']),('increment_external_work_Nmm',dw),
                          ('external_work_Nmm',work),('stored_Nmm',U),('friction_Nmm',friction),
                          ('viscous_Nmm',visc),('barrier_Nmm',barrier),('cumulative_defect_Nmm',defect)]:
            np.testing.assert_allclose(float(ledger[key]),value,atol=1e-8,rtol=2e-8)
        histories.append(dict(idx,Fz_N=fz,Fy_N=proof['reaction_x_n'],dt_s=dt,dW_ext_Nmm=dw,
            W_ext_Nmm=work,dW_fric_Nmm=df,W_fric_Nmm=friction,W_fric_tool_Nmm=tool_friction,
            W_fric_other_Nmm=friction-tool_friction,U_el_Nmm=U,U_eq_Nmm=mat['equilibrium_energy_n_mm'],
            U_branch_Nmm=mat['overstress_energy_n_mm'],dD_vis_Nmm=dv,D_vis_Nmm=visc,
            barrier_Nmm=barrier,work_defect_Nmm=defect))
        prev_depth,prev_fz=depth,fz
    request_rows = []
    for label,target,relation,i in requests:
        idx = identity(name,i,proofs[i]) if i is not None else dict(case_id=name,index=None,depth_mm=None,
            checkpoint_sha256=None,accepted_record_sha256=None)
        request_rows.append(dict(idx,request=label,target_depth_mm=target,relation=relation))
    for filename,records in [('work.csv',histories),('regions.csv',regions),('peaks.csv',peaks),
                             ('surface.csv.gz',profiles),('requests.csv',request_rows)]:
        write_rows(dest/filename,records)
    print(name,len(histories),'field states',len(profiles),'sampled surface edges',flush=True)
