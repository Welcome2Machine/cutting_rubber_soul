"""Finite-width intact indentation with three-component nodal motion.

The axes are laboratory horizontal, laboratory vertical and blade-edge direction.
Linear tetrahedra make the swept volume determinant cubic in time and the contact
boundary exactly piecewise planar. The tied-width control uses the same solid,
surface triangulation, quadrature, contact potential and friction as the free case.
"""
from dataclasses import replace
import time

import numpy as np
from scipy.sparse import coo_matrix

from mechanics.finite_strain import Material, spatial_response
from .geometry import GeometryOptions, rounded_outline, subdivide_blade
from .model_config import FEMConfig, local_to_lab
from .quadrilateral import graded_squares, view_triangles
from .ipc_reference import (BASELINE, IPCSolveTimeout, LoadStepFailure, bounded_friction_trial,
                            certify_loading_chord, solve_friction_balance, weighted_collisions)
from .pardiso import PardisoDirection
from .tip_contact import TipContactTracker


def _matrix_edges(points, cells):
    return (points[cells[:, 1:]] - points[cells[:, :1]]).transpose(0, 2, 1)


def extrude_solid(section, triangles, stations):
    """Split each triangular prism conformingly; the two halves are mirror meshes."""
    n = len(section)
    width = np.asarray(stations)
    if width.ndim != 1 or not np.all(np.diff(width) > 0) or not np.array_equal(width, -width[::-1]):
        raise ValueError('Width stations must be increasing and mirror symmetric')
    if np.count_nonzero(width == 0) != 1:
        raise ValueError('A material station at the midplane is required')
    X = np.column_stack((np.tile(section, (len(width), 1)), np.repeat(width, n)))
    i, j, k = np.sort(triangles, axis=1).T
    cells = []
    for layer in range(len(width)-1):
        a, b = (layer, layer+1) if width[layer] >= 0 else (layer+1, layer)
        near, far = a*n, b*n
        cells.extend([np.column_stack((near+i, near+j, near+k, far+k)),
                      np.column_stack((near+i, near+j, far+j, far+k)),
                      np.column_stack((near+i, far+i, far+j, far+k))])
    cells = np.concatenate(cells)
    maps = _matrix_edges(X, cells)
    swap = np.linalg.det(maps) < 0
    cells[swap] = cells[swap][:, [0, 2, 1, 3]]
    maps = _matrix_edges(X, cells)
    volume = np.linalg.det(maps) / 6
    if not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError('Degenerate reference tetrahedron')
    inverse = np.linalg.inv(maps)
    grad = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
    faces = cells[:, [1,2,3, 0,3,2, 0,1,3, 0,2,1]].reshape(-1,3)
    _, first, count = np.unique(np.sort(faces,axis=1), axis=0, return_index=True, return_counts=True)
    if count.max() != 2:
        raise ValueError('Nonmanifold specimen')
    return X, cells, grad, volume, faces[first[count == 1]]


def blade_skin(blade, edges, stations):
    """Extruded measured cross section; end caps lie outside both free faces."""
    n = len(blade)
    levels = np.r_[stations[0]-2., (stations[:-1]+stations[1:])/2, stations[-1]+2.]
    X = np.column_stack((np.tile(blade, (len(levels), 1)), np.repeat(levels, n)))
    a, b = edges.T
    faces = []
    for layer in range(len(levels)-1):
        lo, hi = layer*n, (layer+1)*n
        if levels[layer]+levels[layer+1] < 0:
            faces.extend((np.column_stack((lo+a,lo+b,hi+a)),np.column_stack((lo+b,hi+b,hi+a))))
        else:
            faces.extend((np.column_stack((lo+a,lo+b,hi+b)),np.column_stack((lo+a,hi+b,hi+a))))
    ids = np.full(len(a), len(X))
    last = (len(levels)-1)*n
    faces.extend((np.column_stack((b,a,ids)),np.column_stack((last+a,last+b,ids+1))))
    X = np.vstack((X, [*blade.mean(axis=0), levels[0]], [*blade.mean(axis=0),levels[-1]]))
    return X, np.concatenate(faces)


def determinant_fraction(F, D):
    """Conservative spatially exact Tet4 chord certificate using cubic Bernstein bounds.

    The four controls are the determinants with 0, 1, 2 or 3 endpoint columns,
    averaged over the choices of columns. All positive certifies the interval.
    Halving the proposed motion can only certify a shorter initial interval.
    """
    def triple(a, b, c):
        return np.einsum('ei,ei->e', a, np.cross(b,c))
    a,b,c = F.transpose(2,0,1)
    h,j,k = D.transpose(2,0,1)
    p0 = triple(a,b,c)
    if not np.isfinite(p0).all() or np.any(p0 <= 0):
        raise FloatingPointError('Nonpositive initial physical tetrahedron determinant')
    p1 = triple(h,b,c)+triple(a,j,c)+triple(a,b,k)
    p2 = triple(h,j,c)+triple(h,b,k)+triple(a,j,k)
    p3 = triple(h,j,k)
    alpha = 1.
    for _ in range(35):
        v1, v2, v3 = alpha*p1, alpha**2*p2, alpha**3*p3
        margin = 96*np.finfo(float).eps*(abs(p0)+abs(v1)+abs(v2)+abs(v3))
        low = np.minimum.reduce((p0,p0+v1/3,p0+2*v1/3+v2/3,p0+v1+v2+v3))
        if np.all(low > margin):
            return alpha
        alpha *= .5
    return 0.


class WidthProblem:
    def __init__(self, signature, settings, observation_gap, *, level, width_refinement, tied, threads):
        import ipctk
        self.ipc = ipctk
        self.ipc.set_num_threads(1)
        self.driver = PardisoDirection(threads=threads)
        self.config = FEMConfig(**signature['config'])
        cfg = self.config
        pars = dict(signature['material'])
        for key in ('mu_eq', 'alpha_eq', 'mu_ov', 'alpha_ov'):
            pars[key] = tuple(pars[key])
        self.material = Material(**pars)
        self.loading_rate = signature['loading_rate']
        self.dhat = signature['dhat']
        self.epsilon_v = signature['friction_regularization']['epsilon_v_mm_s']
        if (signature['contact_formulation'] != 'improved-max'
                or signature['friction_regularization']['mode'] != 'fixed_velocity'
                or settings['blade_shape'] != 'double' or not 0 < observation_gap < .01):
            raise ValueError('Unsupported source contact or blade configuration')
        self.start = -settings['preparation_clearance_mm']
        self.options = replace(GeometryOptions(), tip_radius_mm=settings['tip_radius'],
                               surface_spacing_mm=cfg.mesh_size_mm/3**level,
                               contact_layer_depth_mm=settings['contact_layer_depth'],
                               size_gradient=settings['size_gradient'])
        self.sn, quads = graded_squares(cfg, self.options, settings['fine_halfwidth'])
        self.triangles = view_triangles(quads)
        self.section = local_to_lab(self.sn, cfg)
        self.nsection = len(self.sn)
        half = cfg.width_mm/2*np.array([0., .60, .90, .975, 1.])
        for _ in range(width_refinement):
            half = np.sort(np.r_[half, (half[:-1]+half[1:])/2])
        self.stations = np.r_[-half[:0:-1], half]
        body,self.cells,self.grad,self.volumes,body_faces = extrude_solid(
            self.section, self.triangles, self.stations)
        if not np.isclose(self.volumes.sum(), cfg.length_mm*cfg.height_mm*cfg.width_mm, rtol=1e-12):
            raise ValueError('Volume of reconstructed specimen differs from measured dimensions')
        self.nbody = len(body)
        facets = settings['nose_facets']
        self.blade2, landmarks = rounded_outline(cfg, self.options, self.start, facets, settings['blade_shape'])
        self.blade2, edges = subdivide_blade(self.blade2, facets, settings['blade_spacing'])
        tool, tool_faces = blade_skin(self.blade2, edges, self.stations)
        self.reference = np.vstack((body, tool))
        faces = np.vstack((body_faces, tool_faces+self.nbody))
        self.surface_faces = faces
        self.surface, face_rev = np.unique(faces.ravel(), return_inverse=True)
        faces = face_rev.reshape(-1,3)
        surf_edges = np.unique(np.sort(faces[:, [0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        self.cmesh = ipctk.CollisionMesh(self.reference[self.surface], surf_edges, faces)
        self.cmesh.can_collide = ipctk.make_static_obstacle_filter(int(np.sum(self.surface < self.nbody)))
        if ipctk.has_intersections(self.cmesh, self.reference[self.surface]):
            raise ValueError('Reference surface mesh intersects')
        self.barrier = ipctk.BarrierPotential(self.dhat, BASELINE['barrier_stiffness_mpa'], True)
        self.tied = tied
        body_map = np.tile(np.arange(self.nsection), len(self.stations)) if tied else np.arange(self.nbody)
        self.tool_index = int(body_map.max()+1)
        self.node_map = np.r_[body_map, np.full(len(tool), self.tool_index, dtype=int)]
        self.nd = self.tool_index+1
        self.total = 3*self.nd
        self.surface_dofs = (3*self.node_map[self.surface,None]+np.arange(3)).ravel()
        self.dofs = (3*body_map[self.cells, None]+np.arange(3)).reshape(-1,12)
        self.height_ratio = self.sn[:,1]/cfg.height_mm
        if not tied:
            self.height_ratio = np.tile(self.height_ratio, len(self.stations))
        free = np.zeros((self.nd,3), dtype=bool)
        free[:-1,:] = (self.height_ratio > 1e-12)[:,None]
        if tied:
            free[:,2] = False
        self.free = np.flatnonzero(free.ravel())
        self.section_observer = TipContactTracker(np.vstack((self.section,self.blade2)),
            self.triangles,self.nsection,cfg,observation_gap,facets,landmarks)
        self.material_metric = np.tile(np.eye(3), (len(self.cells),1,1))
        self.previous_material_metric = self.material_metric
        self.material_dissipation = 0.
        self.material_dt = None
        self.friction_smoothing_mm = None
        self.friction = None
        self.previous = np.zeros((self.nd,3))
        self._accepted_predictor_history = []
        self.predictor = 'secant'
        self.stagnation_window = 30
        self.max_iterations = 100
        self.parent_chord_search = True
        self.force_tolerance_n = signature['physical_force_tolerance_n']
        self.preparation_force_tolerance_n = signature['preparation_force_tolerance_n']
        self.friction_globalization = 'model-error'
        self.linear_solver = 'pardiso'
        self.solver_diagnostics = False
        self.phase_seconds = {}
        self.linear_direction = self.driver.solve

    def expanded(self, y):
        return self.reference + y[self.node_map]

    def deformation(self, y):
        u = y[self.node_map[:self.nbody]][self.cells]
        return np.eye(3) + np.einsum('eai,eaJ->eiJ',u-u[:,:1],self.grad)

    def _record_phase(self, key, started):
        self.phase_seconds[key] = self.phase_seconds.get(key,0.) + time.perf_counter()-started

    def safe_step(self, y, dy):
        deadline = getattr(self, '_load_attempt_deadline', None)
        if deadline is not None and time.monotonic() >= deadline:
            raise IPCSolveTimeout('Spatial chord wall budget')
        F = self.deformation(y)
        du = dy[self.node_map[:self.nbody]][self.cells]
        D = np.einsum('eai,eaJ->eiJ',du-du[:,:1],self.grad)
        f = determinant_fraction(F,D)
        a = self.expanded(y)[self.surface]
        b = self.expanded(y+dy)[self.surface]
        ccd = float(self.ipc.compute_collision_free_stepsize(self.cmesh,a,b))
        if not np.isfinite(ccd) or not 0. <= ccd <= 1.:
            raise FloatingPointError('Invalid continuous surface collision bound')
        return min(f, ccd)

    def physical_chord_certificate(self, start, end):
        return certify_loading_chord(self.safe_step,start,end)

    def _ptc_trial(self, x, direction, maximum):
        return bounded_friction_trial(self,x,direction,maximum)

    def lag(self, y):
        sx = self.expanded(y)[self.surface]
        c = weighted_collisions(self.ipc,self.cmesh,sx,self.dhat)
        friction = self.ipc.TangentialCollisions()
        friction.build(self.cmesh,sx,c,self.barrier,self.config.friction_coefficient)
        return c, friction

    def _scatter_surface(self, mat):
        coo = mat.tocoo()
        return coo_matrix((coo.data,(self.surface_dofs[coo.row],self.surface_dofs[coo.col])),
                          shape=(self.total,self.total)).tocsc()

    def coupled_friction_tangent(self,y,lag,frozen):
        sx = self.expanded(y)[self.surface]
        ref = self.reference[self.surface]
        inc = (y-self.previous)[self.node_map[self.surface]]
        J = self.friction.force_jacobian(lag[1], self.cmesh, ref, sx-ref, inc, self.barrier,
                            self.ipc.TangentialPotential.DiffWRT.LAGGED_DISPLACEMENTS)
        return frozen-self._scatter_surface(J)

    def bulk(self,y,tangent):
        F = self.deformation(y)
        forces = np.empty((len(F),12))
        matrices = np.empty((len(F),12,12)) if tangent else None
        history = np.empty_like(self.material_metric)
        energy, loss, potential = 0., 0., 0.
        for start in range(0,len(F),2048):
            ix = slice(start,start+2048)
            q = spatial_response(F[ix],self.previous_material_metric[ix],self.material_dt,
                                 self.material,tangent=tangent)
            V = self.volumes[ix]
            g = self.grad[ix]
            forces[ix] = (V[:,None,None]*(g @ q['P'].transpose(0,2,1))).reshape(-1,12)
            history[ix] = q['metric']
            energy += V @ q['energy']
            loss += V @ q['viscous_rate']
            potential += V @ q['incremental_potential']
            if tangent:
                C = q['tangent'].reshape(-1,3,3,3,3)
                block = np.einsum('eaJ,eiJkL,ebL->eaibk',g,C,g,optimize=True)
                matrices[ix] = V[:,None,None]*block.reshape(-1,12,12)
        grad = np.bincount(self.dofs.ravel(),weights=forces.ravel(),minlength=self.total)
        return grad, matrices, dict(metric=history,stored=float(energy),loss=float(loss*self.material_dt),
                                     potential=float(potential),min_j=float(np.linalg.det(F).min()))

    def evaluate(self,y,lag,*,tangent=True,projected=False,with_metric=False):
        g, k, q = self.bulk(y,tangent)
        sx = self.expanded(y)[self.surface]
        delta = (y-self.previous)[self.node_map[self.surface]]
        c,fr = lag
        fg = self.friction.gradient(fr,self.cmesh,delta)
        cg = self.barrier.gradient(c,self.cmesh,sx) + fg
        g += np.bincount(self.surface_dofs,weights=cg,minlength=self.total)
        energy = q['potential']+self.barrier(c,self.cmesh,sx)+self.friction(fr,self.cmesh,delta)
        q['friction_work'] = float(fg @ delta.ravel())
        self.candidate = q
        if not tangent:
            return energy,g,None,q['min_j']
        rows = np.broadcast_to(self.dofs[:,:,None],k.shape).ravel()
        cols = np.broadcast_to(self.dofs[:,None,:],k.shape).ravel()
        matrix = coo_matrix((k.ravel(),(rows,cols)),shape=(self.total,self.total)).tocsc()
        native = self.ipc.PSDProjectionMethod.NONE
        contact = self.barrier.hessian(c,self.cmesh,sx,native)+self.friction.hessian(fr,self.cmesh,delta,native)
        H = matrix + self._scatter_surface(contact)
        if with_metric:
            # Elastic reference-state stiffness is PSD, including rigid motions.
            if not hasattr(self,'metric_stiffness'):
                shear,bulk = self.material.moduli()
                shear += self.material.moduli(True)[0]
                lam = bulk-2*shear/3
                ref = lam*np.einsum('eai,ebk->eaibk',self.grad,self.grad)
                ref += shear*np.einsum('eak,ebi->eaibk',self.grad,self.grad)
                ref += shear*np.einsum('eab,ik->eaibk',self.grad@self.grad.transpose(0,2,1),np.eye(3))
                ref *= self.volumes[:,None,None,None,None]
                self.metric_stiffness = coo_matrix((ref.ravel(),(rows,cols)),shape=H.shape).tocsc()
            clamp = self.ipc.PSDProjectionMethod.CLAMP
            projected_contact = self.barrier.hessian(c,self.cmesh,sx,clamp)+self.friction.hessian(fr,self.cmesh,delta,clamp)
            return energy,g,H,q['min_j'],self.metric_stiffness+self._scatter_surface(projected_contact)
        return energy,g,H,q['min_j']

    def certify(self,y,depth,parent,metric):
        self.previous = parent
        self.previous_material_metric = metric
        lag = self.lag(y)
        _, force, _, _ = self.evaluate(y,lag,tangent=False)
        q = self.candidate
        limit = self.preparation_force_tolerance_n if depth == 0 else self.force_tolerance_n
        norm = float(np.linalg.norm(force[self.free]))
        det_error = float(np.max(abs(np.linalg.det(q['metric'])-1)))
        sx = self.expanded(y)[self.surface]
        gap2 = lag[0].compute_minimum_distance(self.cmesh,sx)
        proof = self.physical_chord_certificate(parent,y)
        fixed = self.height_ratio == 0
        if (not np.isfinite(force).all() or not np.isfinite(norm) or norm > limit
                or not np.isfinite(q['min_j']) or q['min_j'] <= 0
                or not np.isfinite(q['metric']).all() or np.linalg.eigvalsh(q['metric']).min() <= 0
                or not np.isfinite(det_error) or det_error > 1e-8
                or not np.isfinite([q['loss'],q['friction_work'],q['stored']]).all()
                or q['loss'] < -1e-12 or q['friction_work'] < -1e-12
                or np.isnan(gap2) or gap2 <= 0 or self.ipc.has_intersections(self.cmesh,sx)
                or proof['safe_fraction'] != 1.
                or np.any(y[:-1][fixed] != 0) or (self.tied and np.any(y[:-1,2] != 0))
                or not np.array_equal(y[-1], [0.,self.start-depth,0.])):
            raise LoadStepFailure(f'Spatial acceptance rejected d={depth:g}, force={norm:g}, J={q["min_j"]:g}, chord={proof}')
        record = dict(depth_mm=float(depth),dt_s=self.material_dt,time_from_clearance_s=(depth-self.start)/self.loading_rate,
                      residual_n=norm,min_j=q['min_j'],physical_chord=proof,
                      minimum_distance_mm=float(np.sqrt(gap2)) if np.isfinite(gap2) else None,
                      reaction_xzw_n=(-force.reshape(-1,3)[-1]).tolist(),stored_n_mm=q['stored'],
                      viscous_loss_n_mm=q['loss'],friction_work_n_mm=q['friction_work'],
                      max_det_history_error=det_error,epsilon_u_mm=self.friction_smoothing_mm)
        return record,q['metric']

    def setup_time(self,dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Physical increment must have positive finite duration')
        self.material_dt = dt
        self.friction_smoothing_mm = self.epsilon_v*dt
        self.friction = self.ipc.FrictionPotential(self.friction_smoothing_mm)

    def step(self,x,old,depth,deadline):
        self.trial = x.copy()
        self.previous = x.copy()
        self.previous_material_metric = self.material_metric
        self.setup_time((depth-old)/self.loading_rate)
        self.parent_chord_reductions = 0
        self.phase_seconds = {}
        trial = x.copy()
        trial[:-1,1] -= (depth-old)*self.height_ratio
        trial[-1] = [0.,self.start-depth,0.]
        choices = [trial]
        if old == self.start:
            # At nominal first touch a gap of order dhat supplies a second
            # collision-free initial guess from the same stress-free parent.
            preparation = x.copy()
            normal_component = np.cos(np.deg2rad(self.config.inclination_deg))
            preparation[:-1,1] -= min(depth-old,self.dhat/normal_component)*self.height_ratio
            preparation[-1] = trial[-1]
            choices.append(preparation)
        if self.predictor == 'secant' and len(self._accepted_predictor_history) == 2:
            before,state = self._accepted_predictor_history[0]
            sec = x+(depth-old)/(old-before)*(x-state)
            for weight in (1.,.5,.25,.125):
                alt = trial.copy()
                alt.flat[self.free] += weight*(sec-trial).ravel()[self.free]
                choices.append(alt)
        best,score = None,np.inf
        for guess in choices:
            self.trial = guess.copy()
            if self.physical_chord_certificate(x,guess)['safe_fraction'] == 1.:
                force = self.evaluate(guess,self.lag(guess),tangent=False)[1]
                norm = np.linalg.norm(force[self.free])
                if norm < score:
                    best,score = guess,norm
        if best is None:
            raise LoadStepFailure('No safe spatial loading predictor')
        value,it = solve_friction_balance(self,best,depth,deadline)
        record,new = self.certify(value,depth,x,self.previous_material_metric)
        self.material_metric = new
        self.material_dissipation += record['viscous_loss_n_mm']
        self._accepted_predictor_history = (self._accepted_predictor_history+[(depth,value.copy())])[-2:]
        record['iterations'] = it
        return value,record

    def checkpoint_data(self):
        return dict(material_metric=self.material_metric,previous_material_metric=self.previous_material_metric,
                    dt_s=self.material_dt)
