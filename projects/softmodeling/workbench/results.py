"""Portable intact-Maxwell results from accepted, audited saved states.

This is a read-only postprocessor, not a material update or loading solver.
The isochoric Ogden-Maxwell stress uses the COMMITTED inverse viscous metric.
Unsupported constitutive laws fail closed. An old source hash is provenance,
not grounds to discard a saved field whose explicit equation is supported here.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

SCHEMA_VERSION = "softcut-result/1"
FIELD_INFO = {
    "tensile_MPa": dict(label="Maximum principal tensile Cauchy stress", unit="MPa", association="element"),
    "green_max": dict(label="Maximum principal Green-Lagrange strain (3D plane strain)", unit="1", association="element"),
    "green_min": dict(label="Minimum principal Green-Lagrange strain (3D plane strain)", unit="1", association="element"),
    "J": dict(label="Deformation Jacobian", unit="1", association="element"),
    "displacement_mm": dict(label="Displacement magnitude from undeformed reference", unit="mm", association="node"),
}


def _digest(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def _material_parameters(material):
    mu, alpha = material.get("mu_eq", ()), material.get("alpha_eq", ())
    mv, av = material.get("mu_ov", ()), material.get("alpha_ov", ())
    if (material.get("viscous_flow") != "isochoric_maxwell"
            or material.get("volumetric") not in ("quadratic_j", "log_j")
            or len(mu)!=1 or len(alpha)!=1 or len(mv)!=len(av) or len(mv)>1):
        raise ValueError("Field export requires one equilibrium Ogden term and at most one isochoric Maxwell term")
    ae, ab = float(alpha[0]), float(av[0]) if av else 2.
    ge, gv = .5*float(mu[0])*ae, .5*float(mv[0])*ab if mv else 0.
    nu = float(material["poisson"])
    if (not np.isfinite([ge,gv,ae,ab,nu]).all() or not (1<=ae<=4 and 1<=ab<=4)
            or ge<=0 or (mv and gv<=0) or not 0<nu<.5):
        raise ValueError("Invalid saved Ogden material parameters")
    return ge, gv, 2*ge*(1+nu)/(3*(1-2*nu)), ae, ab


def saved_state_fields(reference, positions, triangles, metric, material, *, include_mechanics=False):
    """Return fields, stored energy density and area weights at native material points.

    For alpha=2, Cauchy stress = J^(-5/3) [Ge dev(FF^T) + Gv dev(F A F^T)]
                   + volumetric pressure I, with F33=1 and det(A)=1.
    Other exponents use the principal isochoric stretches at the same stored metric.
    Principal strains include the zero out-of-plane Green strain. Energy is per
    reference volume (N/mm²), integrated separately with reference area * width.
    """
    ge, gv, bulk, ae, av = _material_parameters(material)
    X, x, tri, A = (np.asarray(reference, dtype=float), np.asarray(positions, dtype=float),
                     np.asarray(triangles, dtype=int), np.asarray(metric, dtype=float))
    if X.ndim != 2 or X.shape[1] != 2 or x.shape != X.shape or not np.isfinite([X, x]).all():
        raise ValueError("Expected finite body reference and current xy arrays")
    if tri.ndim != 2 or tri.shape[1] not in (3,4) or not len(tri) or tri.min() < 0 or tri.max() >= len(X):
        raise ValueError("Invalid body cell indices")
    q4 = tri.shape[1] == 4
    count = len(tri)*(4 if q4 else 1)
    if A.shape != (count, 3, 3) or not np.isfinite(A).all():
        raise ValueError("Missing/invalid committed material metric")
    if (not np.allclose(A, A.transpose(0, 2, 1), atol=1e-12, rtol=1e-10)
            or np.min(np.linalg.eigvalsh(A)) <= 0 or np.max(np.abs(np.linalg.det(A) - 1)) > 1e-8):
        raise ValueError("Committed metric must be symmetric positive definite and isochoric")
    def edges(points):
        return np.stack((points[tri[:, 1]] - points[tri[:, 0]],
                         points[tri[:, 2]] - points[tri[:, 0]]), axis=-1)
    F = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    if q4:
        from prototype.quadrilateral import GAUSS, reference_data
        areas, grad = reference_data(X[tri], GAUSS)
        F[:, :2, :2] += np.einsum('eai,eaJ->eiJ', (x-X)[tri.repeat(4,axis=0)], grad)
    else:
        Dm = edges(X)
        areas = .5*np.linalg.det(Dm)
        if np.any(areas <= 0):
            raise ValueError("Non-positive reference element area")
        F[:, :2, :2] = edges(x) @ np.linalg.inv(Dm)
    J = np.linalg.det(F)
    if np.any(J <= 0):
        raise ValueError("Non-positive saved deformation Jacobian")
    B, Be = F @ F.transpose(0, 2, 1), F @ A @ F.transpose(0, 2, 1)
    def dev(tensor):
        return tensor - np.trace(tensor, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    if not gv and not np.array_equal(A,np.broadcast_to(np.eye(3), A.shape)):
        raise ValueError("Pure hyperelastic history must have the identity metric")
    if ae == av == 2.:
        stress = J[:, None, None]**(-5/3) * (ge * dev(B) + gv * dev(Be))
        energy = .5 * J**(-2/3) * (ge * np.trace(B, axis1=1, axis2=2)
                                  + gv * np.trace(Be, axis1=1, axis2=2)) - 1.5 * (ge + gv)
        if include_mechanics:
            nonequilibrium = .5*gv*(J**(-2/3)*np.trace(Be,axis1=1,axis2=2)-3)
    else:
        # sigma_iso = mu/J dev(Bbar^(alpha/2)), W_iso = mu/alpha (tr(Bbar^(alpha/2))-3).
        stress = np.zeros_like(B)
        energy = np.zeros_like(J)
        nonequilibrium = np.zeros_like(J)
        for shear,alpha,tensor,is_viscous in ((ge,ae,B,False),(gv,av,Be,True)):
            if shear==0:
                continue
            eigenvalues,axes = np.linalg.eigh(tensor)
            if np.any(eigenvalues<=0):
                raise ValueError("Committed Ogden branch needs positive squared stretches")
            powers = (J[:,None]**(-2/3)*eigenvalues)**(alpha/2)
            mu = 2*shear/alpha
            stress += (mu/J)[:,None,None]*dev((axes*powers[:,None,:])@axes.transpose(0,2,1))
            branch_energy = mu/alpha*(powers.sum(axis=1)-3)
            energy += branch_energy
            if is_viscous:
                nonequilibrium = branch_energy
    if material["volumetric"] == "quadratic_j":
        pressure = bulk * (J - 1)
        energy += .5 * bulk * (J - 1)**2
    else:
        pressure = .5 * bulk * (J - 1/J)
        energy += .25 * bulk * (J*J - 1 - 2*np.log(J))
    stress += pressure[:, None, None] * np.eye(3)
    strain = .5 * (F.transpose(0, 2, 1) @ F - np.eye(3))
    strain_eigenvalues = np.linalg.eigvalsh(strain)
    fields = dict(tensile_MPa=np.maximum(np.linalg.eigvalsh(stress)[:, -1], 0),
                  green_max=strain_eigenvalues[:, -1], green_min=strain_eigenvalues[:, 0],
                  J=J, displacement_mm=np.linalg.norm(x-X, axis=1))
    if include_mechanics:
        principal_stress, directions = np.linalg.eigh(stress)
        # Volumetric energy belongs entirely to the equilibrium branch.
        equilibrium = energy-nonequilibrium
        inplane, inplane_directions = np.linalg.eigh(stress[:, :2, :2])
        fields.update(F=F, cauchy_MPa=stress, principal_stress_MPa=principal_stress,
                      principal_directions=directions,
                      principal_stretch=np.sqrt(np.maximum(1+2*strain_eigenvalues, 0)),
                      inplane_tensile_MPa=np.maximum(inplane[:, -1], 0),
                      inplane_normal=inplane_directions[:, :, -1],
                      equilibrium_density_MPa=equilibrium,
                      nonequilibrium_density_MPa=nonequilibrium)
    if not all(np.isfinite(value).all() for value in fields.values()):
        raise ValueError("Non-finite reconstructed fields")
    return fields, energy, areas


def _qualified_prefix(report, audit):
    """Use the existing audit's continuous passed prefix; do not fill holes."""
    rows = audit.get("rows", []) if audit else []
    if audit and audit.get("history_chain_checks_passed") is False:
        return 0, "audit reports an invalid material/friction history chain"
    prefix, reason = 0, "audit absent or missing row"
    declared_prefix = audit.get("qualified_prefix_states") if audit else None
    for i, step in enumerate(report["steps"]):
        if declared_prefix is not None and i >= declared_prefix:
            reason = "end of explicitly qualified audit prefix"
            break
        if i >= len(rows):
            break
        row = rows[i]
        if not row.get("passed"):
            reason = "first failed audit row; later states are not a qualified history"
            break
        for key in ("depth_mm", "reaction_fz_n", "min_j", "residual_n"):
            if key not in row or not np.isclose(float(row[key]), float(step[key]), rtol=1e-8, atol=1e-8):
                raise ValueError(f"Audit/result mismatch at state {i}: {key}")
        if not isinstance(row.get("checkpoint_sha256"), str):
            raise ValueError(f"Audit row {i} has no checkpoint fingerprint")
        prefix += 1
    if prefix == len(report["steps"]):
        if audit.get("passed") is False:
            return 0, "audit failed outside per-state rows; no complete qualification"
        reason = None
    return prefix, reason


def _case_label(report):
    """Physical labels distinguish exported case folders across parameter sets."""
    signature = report.get("signature", {})
    config, material = signature.get("config", {}), signature.get("material", {})
    def shown(value):
        return "?" if value is None else f"{float(value):.4g}"
    angle = shown(config.get("inclination_deg"))
    ge, gv, _, ae, av = _material_parameters(material)
    shape = f" · α∞/αv={shown(ae)}/{shown(av)}" if (ae!=2. or av!=2.) else ""
    mu = shown(config.get("friction_coefficient"))
    radius = shown(report.get("settings", {}).get("tip_radius"))
    return f"{angle}° · G∞/Gv={shown(ge)}/{shown(gv)} MPa{shape} · μ={mu} · r={radius} mm"


def triangle_shape(points):
    """P1 triangle shape and conditioning, independent of volume change."""
    edges = np.roll(points, -1, axis=1) - points
    lengths = np.linalg.norm(edges, axis=2)
    matrix = np.stack((edges[:, 0], -edges[:, 2]), axis=2)
    twice_area = np.linalg.det(matrix)
    if np.any(twice_area <= 0):
        raise ValueError("Degenerate or inverted triangle in saved frame")
    cosine = -np.sum(edges * np.roll(edges, 1, axis=1), axis=2) / (lengths * np.roll(lengths, 1, axis=1))
    return dict(q=2*np.sqrt(3)*twice_area/(lengths**2).sum(axis=1),
                min_angle_deg=np.degrees(np.arccos(np.clip(cosine.max(axis=1), -1, 1))),
                edge_ratio=lengths.max(axis=1)/lengths.min(axis=1), cond_D=np.linalg.cond(matrix))


def cell_shape(points):
    if points.shape[1] == 3:
        return triangle_shape(points)
    edges = np.roll(points,-1,axis=1)-points
    prev = -np.roll(edges,1,axis=1)
    matrix = np.stack((edges,prev),axis=-1)
    lengths = np.linalg.norm(edges,axis=2)
    scale = lengths*np.roll(lengths,1,axis=1)
    scaled_j = np.linalg.det(matrix)/scale
    if scaled_j.min() <= 0:
        raise ValueError('Inverted or collapsed quadrilateral corner')
    cosine = np.sum(edges*prev,axis=2)/scale
    return dict(q=scaled_j.min(axis=1), min_angle_deg=np.degrees(np.arccos(cosine.clip(-1,1))).min(axis=1),
                edge_ratio=lengths.max(axis=1)/lengths.min(axis=1),cond_D=np.linalg.cond(matrix).max(axis=1))


def _region_quality(ids, fields, shape, centroids, areas, energy):
    J = fields['J'][ids]
    weights = areas[ids]
    order = np.argsort(J)
    cdf = np.cumsum(weights[order]) / weights.sum()
    stats = dict(elements=len(ids), J_min=float(J.min()), J_reference_area_mean=float(np.average(J, weights=weights)),
                 J_volume_p01_p05_p50=J[order[np.searchsorted(cdf, [.01, .05, .5])]].tolist())
    if 'corner_J_min' in shape:
        stats['Q4_corner_J_min'] = float(shape['corner_J_min'][ids].min())
    stored = weights @ energy[ids]
    stats['below_J'] = {}
    for threshold in (.9, .5, .2):
        low = J < threshold
        stats['below_J'][str(threshold)] = dict(reference_volume_fraction=float(weights[low].sum()/weights.sum()),
            stored_energy_fraction=float(weights[low] @ energy[ids][low]/stored) if stored > 0 else None)
    for name, values, extreme in [('J', fields['J'], np.argmin), ('q', shape['q'], np.argmin),
            ('min_angle_deg', shape['min_angle_deg'], np.argmin), ('edge_ratio', shape['edge_ratio'], np.argmax),
            ('cond_D_current', shape['cond_D'], np.argmax), ('cond_F_inplane', shape['cond_F'], np.argmax)]:
        j = int(ids[extreme(values[ids])])
        stats[name + '_extreme'] = dict(element=j, value=float(values[j]), reference_xy_mm=centroids[j].tolist())
    return stats


def export_case(source, output, *, max_frames=11, movie=False, audit_path=None, fps=8, trace_path=None,
                dense_roi=False, checkpoint=None):
    """Write curves.csv and a portable result.bundle.json, returning that bundle.

    Select actual saved frames, always including both qualified endpoints. All
    force rows are retained; rows beyond the audit's contiguous passed prefix
    have null public quantities. Raw source files remain unchanged. The existing
    audit is reused, not rerun, and selected checkpoint fingerprints are checked.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if source.is_file():
        source = source.parent
    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or not 2 <= max_frames <= 201:
        raise ValueError("max_frames must be an integer in [2, 201]")
    result_path = source / "result.json"
    result_bytes = result_path.read_bytes()
    report = json.loads(result_bytes)
    steps = report.get("steps", [])
    if report.get("schema") == "softcut-cohesive-result/1" or any("fracture" in step for step in steps):
        raise ValueError("Intact result export cannot consume a coupled fracture history; use its fracture report")
    if not steps:
        raise ValueError("No accepted steps in result.json")
    depths = np.asarray([s["depth_mm"] for s in steps], float)
    if not np.isfinite(depths).all() or np.any(np.diff(depths) <= 0):
        raise ValueError("Accepted depths must be finite and strictly increasing")
    if report.get("discretization", {}).get("element", "p1") not in ("p1","q4"):
        raise ValueError("Unknown saved displacement element")
    signature = report.get("signature", {})
    material = signature.get("material", {})
    _material_parameters(material)
    audit_path = Path(audit_path).resolve() if audit_path else source / "audit.json"
    audit_bytes = audit_path.read_bytes() if audit_path.is_file() else None
    audit = json.loads(audit_bytes) if audit_bytes is not None else None
    prefix, reason = _qualified_prefix(report, audit)
    if dense_roi:
        from prototype.contact_trace import audit_coverage, geometry_metadata
        from prototype.tip_contact import TipContactTracker
        authenticated, proof = audit_coverage(source, report, audit_path)
        if not authenticated or authenticated != prefix:
            raise ValueError('Dense replay requires an authenticated audit prefix: ' + str(proof.get('reason')))
        config, dhat, facets, _ = geometry_metadata(report)
    observations = steps
    tracking = report.get('tip_contact_tracking')
    if trace_path is not None:
        # Consume the common observer's output; presentation does not reconstruct
        # a second geometry or infer a different pole/footprint definition.
        trace = json.loads(Path(trace_path).read_bytes())
        if trace['source_result_sha256'] != hashlib.sha256(result_bytes).hexdigest():
            raise ValueError('Contact trace belongs to a different source result')
        prefix = min(prefix, trace['qualification']['qualified_states'])
        observations = trace['steps']
        if len(observations) < prefix:
            raise ValueError('Contact trace does not cover the qualified prefix')
        for i in range(prefix):
            if observations[i]['depth_mm'] != steps[i]['depth_mm'] or trace['source_checkpoints_sha256'].get(
                    f'states/{i:04d}.npz') != audit['rows'][i]['checkpoint_sha256']:
                raise ValueError('Contact trace checkpoint/depth mismatch')
        tracking = trace['tip_contact_tracking']
    selected = np.unique(np.linspace(0, prefix - 1, min(prefix, max_frames)).round().astype(int)) if prefix else []
    series = []
    for i, step in enumerate(steps):
        qualified = i < prefix
        def number(value):
            if not qualified or value is None:
                return None
            value = float(value)
            if not np.isfinite(value):
                raise ValueError(f"Non-finite accepted quantity at state {i}")
            return value
        raw_fz, raw_fy = step.get("reaction_fz_n"), step.get("reaction_x_n")
        if raw_fz is not None and not np.isfinite(raw_fz) or raw_fy is not None and not np.isfinite(raw_fy):
            raise ValueError(f"Non-finite force in source state {i}")
        fz, fy = number(raw_fz), number(raw_fy)
        observation = observations[i] if i < len(observations) else {}
        contact, mat = observation.get("tip_contact") or {}, step.get("material") or {}
        series.append(dict(depth_mm=float(step["depth_mm"]), qualified=qualified,
            qualification="audited_prefix" if qualified else "unqualified_masked",
            fz_N=fz, fy_N=fy, fyz_N=None if fz is None or fy is None else float(np.hypot(fz, fy)),
            raw_fz_N=raw_fz, raw_fy_N=raw_fy,
            raw_fyz_N=None if raw_fz is None or raw_fy is None else float(np.hypot(raw_fz, raw_fy)),
            time_s=number(mat.get("time_s")), residual_N=number(step.get("residual_n")),
            dt_s=number(mat.get("dt_s")),
            min_J=number(step.get("min_j")), stored_energy_Nmm=number(mat.get("stored_energy_n_mm")),
            equilibrium_energy_Nmm=number(mat.get("equilibrium_energy_n_mm")),
            overstress_energy_Nmm=number(mat.get("overstress_energy_n_mm")),
            viscous_dissipation_Nmm=number(mat.get("cumulative_viscous_dissipation_n_mm")),
            viscous_dissipation_increment_Nmm=number(mat.get("viscous_dissipation_increment_n_mm")),
            friction_work_increment_Nmm=number(step.get("friction_work_n_mm")),
            normal_fz_N=number(step.get("reaction_normal_fz_n")),
            friction_fz_N=number(step.get("reaction_friction_fz_n")),
            tip_contact_status=contact.get("status", "not_recorded") if qualified else "unqualified",
            contact_reference_offset_mm=number(contact.get("reference_offset_mm")) if contact.get("status") == "unique" else None,
            blade_contact_footprint=observation.get('blade_contact_footprint') if qualified else None,
            relative_motion=observation.get('relative_motion') if qualified else None,
            fixed_material=observation.get('fixed_material') if qualified else None))
    if signature.get('blade_landmarks') and prefix:
        anchors=(.25,.5,1.,1.5,2.)
        selected=np.unique(np.r_[selected,[i for i,d in enumerate(depths[:prefix])
            if any(abs(d-a)<1e-10 for a in anchors)]]).astype(int)
    if dense_roi:
        selected = range(prefix)
    frames, hashes, mesh = [], {}, None
    field_info = FIELD_INFO
    checks = []
    for index in selected:
        if checkpoint:
            checkpoint()
        index = int(index)
        path = source / "states" / f"{index:04d}.npz"
        sha = _digest(path)
        if sha != audit["rows"][index]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint fingerprint mismatch: {path.name}")
        hashes[path.relative_to(source).as_posix()] = sha
        with np.load(path, allow_pickle=False) as state:
            count = int(state["body_nodes"])
            reference, positions, tri = state["reference_xy"], state["positions"], state["triangles"]
            X, x = reference[:count], positions[:count]
            if not np.isclose(float(state["depth_mm"]), depths[index], rtol=0, atol=1e-12):
                raise ValueError("Saved state depth differs from accepted record")
            quads = state.get('quadrilaterals')
            cells = tri if quads is None else quads
            fields, energy, areas = saved_state_fields(X, x, cells, state["material_metric"], material)
            certified_min = fields['J'].min()
            if quads is not None:
                from prototype.quadrilateral import CORNERS, reference_data, view_triangles
                np.testing.assert_array_equal(tri, view_triangles(quads))
                if hashlib.sha256(quads.tobytes()).hexdigest() != signature.get('quadrilaterals_sha256'):
                    raise ValueError('Saved Q4 cells differ from the accepted signature')
                if mesh is None:
                    _, corner_grad = reference_data(X[quads], CORNERS)
                corner_F = np.eye(2) + np.einsum('eai,eaJ->eiJ',(x-X)[quads.repeat(4,axis=0)],corner_grad)
                corner_J = np.linalg.det(corner_F).reshape(-1,4)
                certified_min = corner_J.min()
                w = areas.reshape(-1,4)
                areas = w.sum(axis=1)
                energy = (w*energy.reshape(-1,4)).sum(axis=1)/areas
                for key in fields.keys()-{'displacement_mm'}:
                    fields[key] = (w*fields[key].reshape(-1,4)).sum(axis=1)/areas
            if mesh is None:
                base_X, base_tri = X, tri
                if dense_roi:
                    tracker = TipContactTracker(reference, tri, count, config, dhat, facets, signature.get('blade_landmarks'))
                    definition = tracker.fixed_material_definition()
                    centers = X[cells].mean(axis=1)
                    in_roi = ((np.abs(centers @ tracker.es - tracker.origin) <= .5) &
                              (centers @ tracker.en >= config['height_mm'] - .5))
                    elements = np.flatnonzero(in_roi)
                    if not elements.size:
                        raise ValueError('No triangles in the fixed reference surface region')
                    nodes, ids = np.unique(cells[elements].ravel(), return_inverse=True)
                    local_cells = ids.reshape(-1,cells.shape[1])
                    local_tri = view_triangles(local_cells) if quads is not None else local_cells
                    ref_shape = cell_shape(X[cells])
                    mesh = dict(reference_positions=X[nodes].tolist(), triangles=local_tri.tolist(),
                                node_ids=nodes.tolist(), element_ids=elements.tolist(),
                                reference_shape={k:v[elements].tolist() for k,v in ref_shape.items()})
                else:
                    local_cells = cells
                    mesh = dict(reference_positions=X.tolist(), triangles=tri.tolist())
                if quads is not None:
                    mesh.update(quadrilaterals=local_cells.tolist(),triangle_role='display only',
                                field_sampling='reference-area mean of four Gauss values per Q4; identical on both display faces')
            elif not np.array_equal(base_X, X) or not np.array_equal(base_tri, tri):
                raise ValueError("Selected states do not share an identical reference mesh")
            outline = report.get("blade_discretization", {}).get("outline_vertex_count")
            blade_count = len(state["positions"]) - count
            if outline is None:
                # Older unsubdivided outputs contain only a canonical polygon.
                if report.get("blade_discretization", {}).get("spacing_mm") is not None:
                    raise ValueError("Subdivided blade requires an explicit ordered outline count")
                outline = blade_count
            outline = int(outline)
            if outline < 3 or outline > blade_count:
                raise ValueError("Invalid blade outline count")
            blade = positions[count:count+outline].tolist()
            if dense_roi:
                sa = steps[index]['sliding_amount']
                dt = steps[index]['material']['dt_s']
                if not np.isclose(dt, float(state['material_dt_s']), atol=1e-13, rtol=0):
                    raise ValueError('Material dt differs from checkpoint')
                previous = state['previous_positions']
                fixed = tracker.fixed_material_motion(positions, definition)
                prior = steps[index-1]['sliding_amount']['S_tip_intervals_mm'] if index else []
                evidence = tracker.nose_support_evidence(sa, steps[index].get('nose_native_candidates', []),
                                                         positions, previous, dt, prior,
                                                         series[index-1]['nose_support'] if index else None)
                shape = cell_shape(x[cells])
                # Plane strain adds a third unit stretch. In-plane singular values
                # are computed separately for the in-plane condition number.
                if quads is not None:
                    shape['cond_F'] = np.linalg.cond(corner_F).reshape(-1,4).max(axis=1)
                    shape['corner_J_min'] = corner_J.min(axis=1)
                else:
                    D = np.stack((x[tri[:,1]]-x[tri[:,0]], x[tri[:,2]]-x[tri[:,0]]), axis=2)
                    if index == 0:
                        inv_ref = np.linalg.inv(np.stack((X[tri[:,1]]-X[tri[:,0]], X[tri[:,2]]-X[tri[:,0]]), axis=2))
                    shape['cond_F'] = np.linalg.cond(D @ inv_ref)
                series[index].update(state_id=index, state_file=f'states/{index:04d}.npz', state_sha256=sha,
                    fx_N=series[index]['fy_N'], SA_signed_mm=sa['SA_signed_mm'], sliding_amount=sa,
                    nose_support=evidence, fixed_material=fixed,
                    reference_surface_roi=_region_quality(elements, fields, shape, centers, areas, energy),
                    whole_body=_region_quality(np.arange(len(cells)), fields, shape, centers, areas, energy),
                    iterations=steps[index]['iterations'], load_step=steps[index]['load_step'],
                    contact_accounting=steps[index]['contact_accounting'], barrier_energy_Nmm=steps[index]['barrier_energy_n_mm'],
                    work=observations[index].get('work'), epsilon_u_mm=steps[index]['epsilon_u_mm'])
        if not np.isclose(certified_min, steps[index]["min_j"], atol=1e-10, rtol=1e-9):
            raise ValueError("Reconstructed minimum J differs from accepted state")
        width = float(signature["config"]["width_mm"])
        stored = float(width * (areas @ energy))
        expected = float(steps[index]["material"]["stored_energy_n_mm"])
        if not np.isclose(stored, expected, rtol=1e-8, atol=1e-9):
            raise ValueError("Committed-state stored energy does not reproduce accepted record")
        checks.append(dict(index=index, energy_difference_Nmm=stored-expected))
        if dense_roi:
            field_info = dict(J=FIELD_INFO['J'], max_stretch=dict(label='Maximum principal stretch (plane strain)',
                              unit='1', association='element'), displacement_mm=FIELD_INFO['displacement_mm'])
            fields = dict(J=fields['J'][elements], max_stretch=np.sqrt(1+2*fields['green_max'][elements]),
                          displacement_mm=fields['displacement_mm'][nodes])
            x = x[nodes].round(7)
            fields = {key: value.round(7) for key, value in fields.items()}
        if quads is not None:
            fields = {key:value if key=='displacement_mm' else value.repeat(2) for key,value in fields.items()}
        frames.append(dict(index=index, depth_mm=float(depths[index]), positions=x.tolist(), blade=blade,
                           fields={key: value.tolist() for key, value in fields.items()},
                           tip_contact=observations[index].get("tip_contact"),
                           blade_contact_footprint=observations[index].get('blade_contact_footprint'),
                           relative_motion=observations[index].get('relative_motion')))
    info = {key: dict(value, range=[min(min(f["fields"][key]) for f in frames),
                                  max(max(f["fields"][key]) for f in frames)])
            for key, value in field_info.items()} if frames else {}
    bundle = dict(schema_version=SCHEMA_VERSION, metadata=dict(
        name=_case_label(report), source=str(source), exported_utc=datetime.now(timezone.utc).isoformat(),
        result_sha256=hashlib.sha256(result_bytes).hexdigest(),
        audit_sha256=hashlib.sha256(audit_bytes).hexdigest() if audit_bytes is not None else None,
        source_sha256=report.get("source_sha256", {}), signature=signature,
        tip_contact_tracking=tracking,
        angle_deg=signature.get("config", {}).get("inclination_deg"),
        target_mm=report.get("target_mm"), completed=bool(report.get("completed")),
        qualification=dict(qualified_states=prefix, accepted_states=len(steps),
                           qualified_end_mm=float(depths[prefix-1]) if prefix else None,
                           complete_path_qualified=prefix == len(steps) and bool(report.get("completed")),
                           stop_reason=reason, audit_path=str(audit_path) if audit else None,
                           scope="Existing physical audit; selected saved-state SHA/J/energy rechecked. No new equilibrium/history solve."),
        coordinates=dict(positions="[y,z] mm; public y equals solver x, z upward", depth="vertical downward blade travel, mm",
                         fy_N="reaction_x_n: signed force on blade along laboratory horizontal (solver x)",
                         fz_N="reaction_fz_n: signed upward force on blade; positive indentation resistance",
                         fyz_N="sqrt(fy_N^2+fz_N^2); in-plane resultant, no third component",
                         raw_forces="raw_fz_N/raw_fy_N/raw_fyz_N preserve accepted-record values even outside qualified prefix; not certified",
                         force_zero="Raw simulated forces retained, including finite barrier preload at depth zero"),
        field_method="Direct stored Ogden stress from saved F and committed metric, F33=1; no return map, smoothing or history update",
        field_checks=checks, selected_checkpoints_sha256=hashes,
        animation="Selected accepted states only; uniform playback is not physical time; displacement scale 1",
        limitations=["Intact model: no crack prediction", "Computational qualification is not experimental calibration",
                     "Contact reference-material offset is not accumulated slip", "Extrema depend on mesh and tip discretization"],
        movie=dict(status="not_requested")), series=series, mesh=mesh, frames=frames, field_info=info)
    output.mkdir(parents=True, exist_ok=True)
    if dense_roi:
        bundle['metadata'].update(source=source.name, resolved_model=report['resolved_model'],
            reference_roi='Reference element centroids within ±0.5 mm of landing and 0.5 mm below top',
            display_precision='Coordinates (mm) and display scalars rounded to 7 decimal places. SA, quality and work use float64.',
            reference_extrema={k:dict(min=float(v.min()),max=float(v.max())) for k,v in ref_shape.items()},
            branch_rule='Indices are per frame. parent_indices are all overlapping previous reference bands. native_S_mm lists distinct repulsive stencil addresses inside each geometric band.',
            postprocess_sha256={p.name:_digest(p) for p in (Path(__file__), Path(__file__).parents[1]/'prototype/tip_contact.py')})
        bundle['metadata']['qualification']['audit_path'] = audit_path.name
    with (output / "curves.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0]))
        writer.writeheader()
        writer.writerows(series)
    if movie:
        partial_movie = output / "indentation.partial.mp4"
        try:
            render_movie(bundle, partial_movie, fps=fps)
            partial_movie.replace(output / "indentation.mp4")
            bundle["metadata"]["movie"] = dict(status="completed", file="indentation.mp4", fps=fps)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            partial_movie.unlink(missing_ok=True)
            bundle["metadata"]["movie"] = dict(status="failed", reason=str(error))
    if signature.get('blade_landmarks') and not dense_roi:
        from matplotlib.figure import Figure
        for frame in frames:
            depth=frame['depth_mm']
            if not any(abs(depth-a)<1e-10 for a in (.5,1.,1.5,2.)):continue
            fig=Figure(figsize=(11,4),layout='constrained')
            overview,detail=fig.subplots(1,2)
            xy=np.asarray(frame['positions'])
            knife=np.asarray(frame['blade'])
            pole=knife[signature['blade_landmarks']['pole_local']]
            for axes in (overview,detail):
                axes.tripcolor(*xy.T,mesh['triangles'],facecolors=frame['fields']['J'],
                               cmap='viridis',vmin=0,vmax=1.2)
                axes.fill(*knife.T,color='0.25')
                axes.set_aspect('equal');axes.set_xlabel('Laboratory x (mm)')
                axes.set_ylabel('Laboratory z (mm)')
            for k,set_limits in enumerate((overview.set_xlim,overview.set_ylim)):
                set_limits(xy[:,k].min()-.25,xy[:,k].max()+.25)
            detail.set_xlim(pole[0]-.45,pole[0]+.45)
            detail.set_ylim(pole[1]-.45,pole[1]+.45)
            fig.colorbar(detail.collections[0],ax=detail,label='J')
            fig.suptitle(f'Accepted vertical travel {depth:.3f} mm')
            fig.savefig(output/f'deformation_{depth:.3f}mm.png',dpi=150)
    _write_json(output / "result.bundle.json", bundle)
    return bundle


def render_movie(bundle, destination, *, field="tensile_MPa", fps=8):
    """MP4 of the actual selected frames, with one fixed, explicit field scale."""
    if not bundle.get("frames"):
        raise ValueError("No qualified frames available for a movie")
    if not isinstance(fps, int) or isinstance(fps, bool) or not 1 <= fps <= 60:
        raise ValueError("fps must be an integer in [1, 60]")
    info = bundle["field_info"].get(field)
    if info is None or info["association"] != "element":
        raise ValueError("Movie field must be an exported element scalar")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("FFmpeg is not on PATH; JSON/CSV export remains available")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import animation, colors, pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Polygon
    frames, triangles = bundle["frames"], np.asarray(bundle["mesh"]["triangles"], dtype=int)
    points = np.concatenate([np.asarray(frame["positions"]) for frame in frames])
    limits = [points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max()]
    lower, upper = info["range"]
    if upper == lower:
        upper = lower + max(1e-12, abs(lower)*1e-6)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    first_blade, last_blade = np.asarray(frames[0]["blade"]), np.asarray(frames[-1]["blade"])
    tip = first_blade[np.argmin(first_blade[:, 1])]
    contact_limits = [tip[0]-2., tip[0]+2., last_blade[:, 1].min()-1.5, tip[1]+.8]
    with plt.rc_context({"animation.ffmpeg_path": ffmpeg, "font.family": "DejaVu Sans"}):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained",
                                 gridspec_kw={"width_ratios": [.85, 1.3]})
        artists = []
        for ax, bounds, label in zip(axes, [limits, contact_limits], ["Whole specimen", "Contact region (fixed view)"]):
            body = PolyCollection([], cmap="viridis", norm=colors.Normalize(lower, upper),
                                  edgecolors="none", linewidths=0, antialiaseds=False)
            ax.add_collection(body)
            blade = Polygon(first_blade, color="#555c68")
            ax.add_patch(blade)
            ax.set(xlim=(bounds[0]-.1, bounds[1]+.1), ylim=(bounds[2]-.1, bounds[3]+.1),
                   aspect="equal", xlabel="Laboratory y (mm; solver x)", ylabel="Laboratory z (mm)", title=label)
            artists.append((body, blade))
        title = fig.suptitle("")
        fig.colorbar(body, ax=axes[1], label=f"{info['label']} ({info['unit']})")
        fig.supxlabel("Accepted sampled states; no displacement amplification or stress smoothing. Playback is not physical time.", fontsize=8)
        writer = animation.FFMpegWriter(fps=fps, codec="libx264", bitrate=2000,
                                        extra_args=["-pix_fmt", "yuv420p", "-threads", "2"])
        try:
            with writer.saving(fig, str(destination), dpi=120):
                for frame in frames:
                    for body, blade in artists:
                        body.set_verts(np.asarray(frame["positions"])[triangles])
                        body.set_array(np.asarray(frame["fields"][field]))
                        blade.set_xy(np.asarray(frame["blade"]))
                    title.set_text(f"Intact indentation | depth {frame['depth_mm']:.3f} mm")
                    writer.grab_frame(facecolor="white")
        finally:
            plt.close(fig)
    return destination
