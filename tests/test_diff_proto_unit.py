"""Local element and coordinate derivatives only. No mesh or loading trajectory."""
import numpy as np

from mechanics.finite_strain import Material, response
from diff_proto.adjoint import history_jacobians
from diff_proto.demo_inverse import log_coordinates, physical_parameters
from diff_proto.forward import BULK, TRUTH


def test_local_history_at_repeated_and_distinct_stretches():
    """Rotation limits matter even at stress-free points far from the blade."""
    g, v, tau, _ = TRUTH
    mat = Material(mu_eq=(g,), alpha_eq=(2.,), mu_ov=(v,), alpha_ov=(2.,),
                   relaxation_s=tau, viscous_flow="isochoric_maxwell",
                   poisson=(3 * BULK - 2 * g) / (2 * (3 * BULK + g)))
    F = np.array([np.eye(2), 1.1 * np.eye(2), [[1.04, -.17], [.06, .91]]])
    old = np.tile(np.eye(3), (len(F), 1, 1))
    old[2, :2, :2] = [[1.12, .07], [.07, .92]]
    old[2, 2, 2] = 1 / np.linalg.det(old[2, :2, :2])
    dt, eps = .13, 2e-6

    def sample(f, h):
        return response(f, h, dt, mat, tangent=False, kinematics="plane_strain")

    HF, Hh, Ph = history_jacobians(F, old, sample(F, old)["metric"], dt, mat)
    rng = np.random.default_rng(230)
    dF = rng.normal(size=F.shape)
    dh = rng.normal(size=(len(F), 4))
    dA = np.zeros_like(old)
    rows, cols = [0, 0, 1, 2], [0, 1, 1, 2]
    dA[:, rows, cols] = dh
    dA[:, 1, 0] = dh[:, 1]
    def difference(df, da):
        plus = sample(F + eps * df, old + eps * da)
        minus = sample(F - eps * df, old - eps * da)
        return ((plus["metric"] - minus["metric"])[:, rows, cols] / (2 * eps),
                (plus["P"] - minus["P"]) / (2 * eps))

    metric_F, _ = difference(dF, 0.)
    metric_h, stress_h = difference(0., dA)
    for analytic, reference in (
        (np.einsum("edo,ed->eo", HF, dF.reshape(-1, 4)), metric_F),
        (np.einsum("edo,ed->eo", Hh, dh), metric_h),
        (np.einsum("edij,ed->eij", Ph, dh), stress_h),
    ):
        np.testing.assert_allclose(analytic, reference, rtol=2e-6, atol=4e-9)


def test_optimizer_log_coordinate_derivative():
    point = np.array(TRUTH) * [1.30, .83, 1.13, 1.20]
    time_scale = 1.07
    coordinates = log_coordinates(point, time_scale)
    theta, jac = physical_parameters(coordinates, time_scale)
    np.testing.assert_allclose(theta, point, rtol=1e-14)
    eps = 1e-5
    for column, direction in enumerate(np.eye(4)):
        plus, _ = physical_parameters(coordinates + eps * direction, time_scale)
        minus, _ = physical_parameters(coordinates - eps * direction, time_scale)
        numerical = (np.log(plus) - np.log(minus)) / (2 * eps)
        np.testing.assert_allclose(jac[:, column], numerical, atol=5e-11)
