"""Discrete adjoint of the accepted, fixed-depth P1 IPC trajectory.

For each step, g is the full host gradient, R = g[free], and Fz = -sum(g[blade_z]).
With history covector eta, solve K_ff.T lambda = L_u + future_u + H_u.T eta.
The full force seed w holds -lambda on free DOFs and -dL/dFz on blade z DOFs.
The remaining pullbacks are g_prev.T w, H_h.T eta + g_h.T w, and
H_theta.T eta + g_theta.T w. Derivatives are local to a smooth contact branch.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from mechanics.finite_strain import principal, response
from prototype.linear_solve import ReusedLUSolver
from .forward import material_for


def _transpose(a):
    return a.swapaxes(-1, -2)


def _pack(plane, zz):
    """Coordinates of a symmetric block-diagonal metric (one xy coordinate)."""
    return np.stack((plane[..., 0, 0], plane[..., 0, 1], plane[..., 1, 1], zz), axis=-1)


def _spectral_matrix(diagonal, off):
    out = np.empty((*diagonal.shape[:-1], 2, 2))
    out[..., 0, 0], out[..., 1, 1] = diagonal[..., 0], diagonal[..., 1]
    out[..., 0, 1] = out[..., 1, 0] = off
    return out


def _divided_difference(values, eig, limit):
    gap = eig[:, 0] - eig[:, 1]
    return np.divide(values[:, 0] - values[:, 1], gap, out=limit.copy(),
                     where=np.abs(gap) > 1e-8 * eig[:, 1])


def history_jacobians(F, old, new, dt, material):
    """Element-local H_F, H_h and P_h, with input direction before output.

    Differentiate the converged plane-strain isochoric return map. There are
    four F directions and four symmetric history directions per element.
    old and new are the host's accepted inverse Cv on either side of this step.
    """
    plane = old[:, :2, :2]
    new_plane = new[:, :2, :2]
    FA = F @ plane
    eig, basis = np.linalg.eigh(FA @ _transpose(F))
    coords = _transpose(basis) @ F
    elastic_b = np.concatenate((
        np.diagonal(coords @ new_plane @ _transpose(coords), axis1=1, axis2=2),
        new[:, 2, 2, None]), axis=1)
    # e - trial + mobility @ stress(e) = 0. In plane strain F33=1.
    _, stress, modulus = principal(.5 * np.log(elastic_b), material, over=True)
    shear, _ = material.moduli(over=True)
    mobility = dt * (np.eye(3) - np.ones((3, 3)) / 3) / (2 * shear * material.relaxation_s)
    change = np.linalg.inv(np.eye(3) + mobility @ modulus)

    dF = np.eye(4).reshape(4, 2, 2)
    dA = np.array([[[1., 0.], [0., 0.]], [[0., 1.], [1., 0.]],
                   [[0., 0.], [0., 1.]], [[0., 0.], [0., 0.]]])
    half = dF @ _transpose(FA)[:, None]
    db = np.concatenate((half + _transpose(half), F[:, None] @ dA @ _transpose(F)[:, None]), axis=1)
    db = _transpose(basis)[:, None] @ db @ basis[:, None]
    dtrial = np.zeros((len(F), 8, 3))
    dtrial[:, :, :2] = np.diagonal(db, axis1=2, axis2=3) / (2 * eig[:, None])
    dtrial[:, 7, 2] = .5 / old[:, 2, 2]
    de = dtrial @ _transpose(change)

    # Spectral rotation of B_elastic and of Kirchhoff stress. The analytic
    # repeated-eigenvalue limits also cover the undeformed far field.
    limit = elastic_b[:, 0] / eig[:, 0] * (change[:, 0, 0] - change[:, 0, 1])
    rotate_b = _divided_difference(elastic_b, eig, limit)
    diag_b = 2 * elastic_b[:, None] * de
    local_b = _spectral_matrix(diag_b[:, :, :2], rotate_b[:, None] * db[:, :, 0, 1])
    inverse = np.linalg.inv(F)
    pull = inverse @ basis
    dnew = pull[:, None] @ local_b @ _transpose(pull)[:, None]
    # H_plane = F^-1 B_elastic F^-T also contains two explicit F derivatives.
    transport = inverse[:, None] @ dF @ new_plane[:, None]
    dnew[:, :4] -= transport + _transpose(transport)
    dH = _pack(dnew, diag_b[:, :, 2])

    effective = modulus @ change
    limit = (effective[:, 0, 0] - effective[:, 0, 1]) / (2 * eig[:, 0])
    rotate_stress = _divided_difference(stress, eig, limit)
    diag_stress = de[:, 4:] @ _transpose(modulus)
    local_stress = _spectral_matrix(diag_stress[:, :, :2], rotate_stress[:, None] * db[:, 4:, 0, 1])
    dP_dh = basis[:, None] @ local_stress @ _transpose(pull)[:, None]
    return dH[:, :4], dH[:, 4:], dP_dh


def _grad_field(p, field):
    return np.einsum("eai,eaJ->eiJ", field[p.mesh.triangles], p.grad)


def _scatter_field(p, tensor):
    local = np.einsum("eiJ,eaJ->eai", tensor, p.grad)
    return np.bincount(p.dofs.ravel(), weights=local.ravel(), minlength=p.total)


@contextmanager
def _replay(p):
    saved = p.previous, p.previous_material_metric, p.material_dt
    try:
        yield
    finally:
        p.previous, p.previous_material_metric, p.material_dt = saved


def _parameter_partials(path, F, x, rel_step):
    """Central partials at fixed x, previous x and previous metric, no global solve."""
    p = path.problem
    old, dt, theta = p.previous_material_metric, p.material_dt, path.theta
    dP = np.empty((len(F), 3, 2, 2))
    dH = np.empty((len(F), 3, 4))
    for j in range(3):
        delta = rel_step * theta[j]
        values = []
        for sign in (-1., 1.):
            probe = theta.copy()
            probe[j] += sign * delta
            values.append(response(F, old, dt, material_for(p, probe), tangent=False,
                                   kinematics="plane_strain"))
        dP[:, j] = (values[1]["P"] - values[0]["P"]) / (2 * delta)
        dm = (values[1]["metric"] - values[0]["metric"]) / (2 * delta)
        dH[:, j] = _pack(dm[:, :2, :2], dm[:, 2, 2])

    # Only the contact residual has an explicit mu dependence. Rebuild the
    # native tangential stencils at +/-mu, including the direct blade reaction.
    delta = rel_step * theta[3]
    sx = x[p.surface]
    slip = (x - p.previous)[p.surface]
    normal = p.collisions(x)
    gradients = []
    for mu in (theta[3] - delta, theta[3] + delta):
        lag = p.ipc.TangentialCollisions()
        lag.build(p.cmesh, sx, normal, p.barrier, mu)
        gradients.append(p.friction.gradient(lag, p.cmesh, slip))
    return dP, dH, (gradients[1] - gradients[0]) / (2 * delta)


def _linearize(path, k, relative_step):
    """Rebuild this step on its original pre-step histories, inside _replay."""
    p = path.problem
    prev, cur = path.states[k:k+2]
    old_depth = path.depths[k-1] if k else p.start
    p.previous, p.previous_material_metric = prev.x, prev.metric
    p.material_dt = (path.depths[k] - old_depth) / p.loading_rate
    x = cur.x
    lag = p.lag(x)
    _, _, frozen, _ = p.evaluate(x, lag, projected=False)
    full = p.coupled_friction_tangent(x, lag, frozen)
    # Only the incremental slip depends on previous positions.
    prev_contact = -p.friction.hessian(lag, p.cmesh, (x-prev.x)[p.surface],
                                       p.ipc.PSDProjectionMethod.NONE)
    F = np.eye(2) + _grad_field(p, x[:p.n] - p.mesh.reference_xy)
    history = history_jacobians(F, prev.metric, cur.metric, p.material_dt, p.material)
    parameters = _parameter_partials(path, F, x, relative_step)
    return full, prev_contact, history, parameters


@dataclass(frozen=True)
class AdjointResult:
    loss: float
    gradient: np.ndarray
    seconds: float


def observation_pullback(path, force_seed, displacement_seed, *, relative_step=1e-5):
    """Differentiate a scalar contraction of the force and displacement trajectories."""
    if not 0 < relative_step < 1:
        raise ValueError("Parameter difference step must be relative and in (0,1)")
    if (force_seed.shape != path.forces.shape
            or displacement_seed.shape != path.displacements.shape):
        raise ValueError("Observation covectors must match their trajectories")
    p = path.problem
    volume = p.material_integration_weights()
    eta = np.zeros((len(volume), 4))
    carry = np.zeros(p.total)
    gradient = np.zeros(4)
    with _replay(p):
        for k in range(len(path.depths) - 1, -1, -1):
            full, prev_contact, (HF, Hh, Ph), (dP, dH, dmu) = _linearize(path, k, relative_step)
            K = full[p.free][:, p.free]

            weights = np.zeros(p.total)
            weights.reshape(-1, 2)[p.n:, 1] = -force_seed[k]
            rhs = carry + full.T @ weights
            rhs.reshape(-1, 2)[path.nodes] += displacement_seed[k]
            h_to_F = np.einsum("edo,eo->ed", HF, eta).reshape(-1, 2, 2)
            rhs += _scatter_field(p, h_to_F)
            lam, _ = ReusedLUSolver().solve(K.T, rhs[p.free])
            weights[p.free] = -lam
            stress_seed = volume[:, None, None] * _grad_field(p, weights.reshape(-1, 2))
            gradient[:3] += (np.einsum("ejab,eab->j", dP, stress_seed)
                             + np.einsum("ejo,eo->j", dH, eta))
            gradient[3] += weights[p.surface_dofs] @ dmu

            if k:
                carry.fill(0.)
                carry[p.surface_dofs] = prev_contact.T @ weights[p.surface_dofs]
                eta = (np.einsum("edo,eo->ed", Hh, eta)
                       + np.einsum("edij,eij->ed", Ph, stress_seed))
    return gradient


def adjoint(path, target, *, relative_step=1e-5):
    """Gradient in physical parameter order (G_inf, G_v, tau, mu)."""
    started = perf_counter()
    df, du = target.mismatch(path)
    gradient = observation_pullback(
        path, df / (df.size * target.force_scale ** 2),
        du / (du.size * target.displacement_scale ** 2), relative_step=relative_step)
    return AdjointResult(target.loss(path), gradient, perf_counter() - started)


def observation_jacobian(path, *, relative_step=1e-5):
    """Four tangent directions on the accepted tape for the optimizer's metric.

    This secondary scan requires one factorization per depth. The loss gradient
    supplied to L-BFGS-B always comes from the transpose/adjoint scan above.
    """
    if not 0 < relative_step < 1:
        raise ValueError("Parameter difference step must be relative and in (0,1)")
    p = path.problem
    volume = p.material_integration_weights()
    dx = np.zeros((4, p.total))
    dh = np.zeros((len(volume), 4, 4))  # element, parameter, history coordinate
    forces = np.empty((len(path.depths), 4))
    displacements = np.empty((*path.displacements.shape, 4))
    with _replay(p):
        for k in range(len(path.depths)):
            full, prev_contact, (HF, Hh, Ph), (dP, dH, dmu) = _linearize(path, k, relative_step)
            K = full[p.free][:, p.free]
            solver = ReusedLUSolver()
            stress = np.einsum("edab,ejd->ejab", Ph, dh)
            stress[:, :3] += dP
            dh = np.einsum("edo,ejd->ejo", Hh, dh)
            dh[:, :3] += dH
            for j in range(4):
                dr = _scatter_field(p, volume[:, None, None] * stress[:, j])
                dr[p.surface_dofs] += prev_contact @ dx[j, p.surface_dofs]
                if j == 3:
                    dr[p.surface_dofs] += dmu
                dx[j, p.free], _ = solver.solve(K, -dr[p.free])
                field = dx[j].reshape(-1, 2)
                dF = _grad_field(p, field).reshape(-1, 4)
                dh[:, j] += np.einsum("edo,ed->eo", HF, dF)
                dg = dr + full @ dx[j]
                forces[k, j] = -dg.reshape(-1, 2)[p.n:, 1].sum()
                displacements[k, :, :, j] = field[path.nodes]
    return forces, displacements
