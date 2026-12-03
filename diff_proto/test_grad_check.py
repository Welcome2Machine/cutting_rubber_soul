"""Real IPC solves. Run from the repository root with python -m diff_proto.test_grad_check."""
from dataclasses import replace

import numpy as np

from .adjoint import adjoint, observation_jacobian
from .forward import COARSE, NAMES, TRUTH, Targets, cpu_threads, forward


CHECK = replace(COARSE, tolerance_n=3e-10)
POINT = np.array(TRUTH) * [1.30, .83, 1.13, 1.20]
ONE = (.014,)
# Two short increments enter the regularized sticking range, then resume sliding.
SEVEN = (.014, .028, .042, .056, .058, .060, .074)


def contact_branches(path):
    """Active native VV/EV identities and their tangential smoothing branches."""
    p = path.problem
    signature = []
    ratios = []
    for prev, cur in zip(path.states, path.states[1:]):
        surface_delta = (cur.x - prev.x)[p.surface]
        lag = p.lag(cur.x)
        active = []
        for stencil in [*lag.vv_collisions, *lag.ev_collisions]:
            ids = tuple(stencil.vertex_ids(p.cmesh.edges, p.cmesh.faces)[:stencil.num_vertices()])
            velocity = stencil.relative_velocity(surface_delta[list(ids)].ravel())
            ratio = np.linalg.norm(stencil.tangent_basis.T @ velocity) / path.config.smoothing_mm
            active.append((ids, ratio < 1))
            ratios.append(ratio)
        signature.append(tuple(sorted(active)))
    return signature, np.asarray(ratios)


def check_path(depths):
    """A new independently equilibrated history for every +/- parameter probe."""
    target = Targets.from_path(forward(TRUTH, depths, CHECK))
    tape = forward(POINT, depths, CHECK)
    value = adjoint(tape, target)
    df, du = target.mismatch(tape)
    jf, ju = observation_jacobian(tape)
    contracted = (jf.T @ df / (df.size * target.force_scale ** 2)
                  + ju.reshape(-1, 4).T @ du.ravel() / (du.size * target.displacement_scale ** 2))
    np.testing.assert_allclose(contracted, value.gradient, rtol=1e-8, atol=1e-11)
    signature, ratios = contact_branches(tape)
    assert np.all(tape.friction_work > 0) and np.all(tape.forces > 0)
    assert np.any(ratios > 1)
    if len(depths) > 1:
        assert np.any((ratios > 0) & (ratios < 1))

    fd = np.empty(4)
    worst_residual = float(max(tape.residuals.max(), 0.))
    for j in range(4):
        eps = 2e-4 * POINT[j]
        losses = []
        for sign in (-1., 1.):
            theta = POINT.copy()
            theta[j] += sign * eps
            probe = forward(theta, depths, CHECK)
            assert contact_branches(probe)[0] == signature, "FD crossed a contact branch"
            losses.append(target.loss(probe))
            worst_residual = max(worst_residual, float(probe.residuals.max()))
        fd[j] = (losses[1] - losses[0]) / (2 * eps)
    # Each denominator is the magnitude of this parameter's own FD gradient.
    assert np.all(np.isfinite(fd)) and np.all(np.abs(fd) > 1e-10)
    errors = np.abs(value.gradient - fd) / np.abs(fd)
    print(f"\n{len(depths)} step(s), 33 deg, max residual {worst_residual:.3e} N, "
          f"sticking/sliding stencil occurrences {np.sum(ratios < 1)}/{np.sum(ratios >= 1)}")
    print("parameter       adjoint          path FD     relative error")
    for name, adj, ref, error in zip(NAMES, value.gradient, fd, errors):
        print(f"{name:8s}  {adj: .9e}  {ref: .9e}  {error: .3e}")
    assert worst_residual <= CHECK.tolerance_n
    assert np.all(errors < 1e-3), dict(zip(NAMES, errors))


def main():
    with cpu_threads():
        check_path(ONE)
        check_path(SEVEN)


if __name__ == "__main__":
    main()
