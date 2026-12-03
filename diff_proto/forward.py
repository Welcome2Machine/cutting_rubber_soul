"""Fixed 33-degree experiment, accepted-state tape and paired observations.

Units are N, mm, MPa and s. Depth is the host's prescribed blade coordinate.
The first interval includes travel from the host's stress-free stand-off.
"""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, perf_counter
from types import FunctionType, MethodType
import json

import numpy as np
from threadpoolctl import threadpool_limits

from prototype.ipc_reference import BASELINE, IPCProblem, toolkit
from prototype.ipc_viscoelastic import ViscoelasticProblem


_BASE = json.loads((Path(__file__).resolve().parents[1] / "prototype" /
                    "intact_2mm_baseline.json").read_text(encoding="utf-8"))
NAMES = ("G_inf", "G_v", "tau", "mu")
TRUTH = tuple(_BASE[key] for key in
              ("equilibrium_shear_mpa", "maxwell_shear_mpa", "relaxation_s", "mu"))
BULK = _BASE["bulk_modulus_mpa"]
RATE = _BASE["loading_rate_mm_s"]


@dataclass(frozen=True)
class CoarseConfig:
    coarse_spacing: float = 1.25
    local_spacing: float = .5
    surface_spacing: float = .06
    fine_halfwidth: float = .65
    tip_radius: float = .08
    nose_facets: int = 12
    dhat: float = .012
    smoothing_mm: float = .001
    tolerance_n: float = 1e-9


COARSE = CoarseConfig()


@contextmanager
def cpu_threads():
    """Limit the native worker pools for one serial experiment, then restore."""
    ipc = toolkit()
    before = ipc.get_num_threads()
    ipc.set_num_threads(1)
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            yield
    finally:
        ipc.set_num_threads(before)


def _quiet_host_method(problem, method, tolerance):
    # The upstream PTC reads its tolerance from module globals and prints per
    # trial. Bind the original function with private settings on this instance.
    # Concurrent callers of the original host keep their own normal behavior.
    settings = dict(method.__globals__, BASELINE=dict(BASELINE, force_tolerance_n=tolerance),
                    print=lambda *args, **kwargs: None)
    local = FunctionType(method.__code__, settings, method.__name__,
                         method.__defaults__, method.__closure__)
    return MethodType(local, problem)


def make_problem(theta, config=COARSE):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (4,) or not np.isfinite(theta).all() or np.any(theta <= 0):
        raise ValueError("Expected four positive finite physical parameters")
    if not 0 < config.tolerance_n <= BASELINE["force_tolerance_n"]:
        raise ValueError("Choose a positive tolerance within the native acceptance limit")
    if not np.isfinite(config.smoothing_mm) or config.smoothing_mm <= 0:
        raise ValueError("Positive friction smoothing length required")
    problem = ViscoelasticProblem(
        case="oblique", inclination=33., mu=theta[3], shear_modulus=theta[0],
        maxwell_shear=theta[1], relaxation_s=theta[2], loading_rate=RATE,
        bulk_modulus=BULK, coarse_spacing=config.coarse_spacing,
        local_spacing=config.local_spacing, surface_spacing=config.surface_spacing,
        fine_halfwidth=config.fine_halfwidth, tip_radius=config.tip_radius,
        nose_facets=config.nose_facets, dhat=config.dhat, predictor="secant",
        friction_globalization="residual-merit", max_iterations=180)
    problem.friction = problem.ipc.FrictionPotential(config.smoothing_mm)
    problem.solve_friction = _quiet_host_method(problem, IPCProblem.solve_friction,
                                               config.tolerance_n)
    problem._loading_predictor = _quiet_host_method(problem, IPCProblem._loading_predictor,
                                                   config.tolerance_n)
    return problem


def material_for(problem, theta):
    """Use the host's alpha=2 parameterization with the reference bulk held fixed."""
    g_inf, g_v, tau, _ = theta
    poisson = (3 * BULK - 2 * g_inf) / (2 * (3 * BULK + g_inf))
    return replace(problem.material, mu_eq=(g_inf,), mu_ov=(g_v,),
                   poisson=poisson, relaxation_s=tau)


def near_tip_nodes(problem):
    sn = problem.mesh.local_sn
    tip = (problem.config.drop_s_mm, problem.config.height_mm)
    # Stable material IDs chosen in the reference configuration, in both axes.
    return np.argsort(np.sum((sn - tip) ** 2, axis=1), kind="stable")[:20]


@dataclass(frozen=True)
class State:
    x: np.ndarray
    metric: np.ndarray


@dataclass
class PathResult:
    problem: ViscoelasticProblem
    config: CoarseConfig
    theta: np.ndarray
    depths: np.ndarray
    states: list
    nodes: np.ndarray
    forces: np.ndarray
    displacements: np.ndarray
    residuals: np.ndarray
    friction_work: np.ndarray
    seconds: float


def forward(theta, depths, config=COARSE):
    """Call the original Newton/CCD/acceptance/commit path at each fixed depth."""
    started = perf_counter()
    p = make_problem(theta, config)
    depths = np.array(depths, dtype=float, copy=True)
    if (depths.ndim != 1 or not len(depths) or not np.isfinite(depths).all()
            or np.any(np.diff(np.r_[p.start, depths]) <= 0) or depths[-1] > 2.):
        raise ValueError("Depths must strictly increase from stand-off to at most 2 mm")
    nodes = near_tip_nodes(p)
    states = [State(p.rest, p.material_metric)]
    records = []
    old = p.start
    for depth in depths:
        x, record = p.step(states[-1].x, old, depth, monotonic() + 90.)
        if record["residual_n"] > config.tolerance_n:
            raise RuntimeError("Accepted force residual exceeds the requested tolerance")
        # The native step commits a new array on acceptance. These two arrays
        # are the only large quantities retained per step.
        states.append(State(x, p.material_metric))
        records.append(record)
        old = depth
    return PathResult(
        p, config, np.array(theta, dtype=float, copy=True), depths, states, nodes,
        np.array([r["reaction_fz_n"] for r in records]),
        np.array([s.x[nodes] - p.rest[nodes] for s in states[1:]]),
        np.array([r["residual_n"] for r in records]),
        np.array([r["friction_work_n_mm"] for r in records]), perf_counter() - started)


@dataclass(frozen=True)
class Targets:
    depths: np.ndarray
    nodes: np.ndarray
    forces: np.ndarray
    displacements: np.ndarray
    force_scale: float
    displacement_scale: float

    @classmethod
    def from_path(cls, path):
        force_scale = float(np.sqrt(np.mean(path.forces ** 2)))
        displacement_scale = float(np.sqrt(np.mean(path.displacements ** 2)))
        if min(force_scale, displacement_scale) <= 0:
            raise ValueError("Synthetic target requires nonzero force and displacement signals")
        return cls(path.depths.copy(), path.nodes.copy(), path.forces.copy(),
                   path.displacements.copy(), force_scale, displacement_scale)

    def mismatch(self, path):
        if (not np.array_equal(self.depths, path.depths)
                or not np.array_equal(self.nodes, path.nodes)
                or self.displacements.shape != path.displacements.shape
                or self.forces.shape != path.forces.shape):
            raise ValueError("Target depths, material nodes and observation shapes must agree")
        return path.forces - self.forces, path.displacements - self.displacements

    def loss(self, path):
        df, du = self.mismatch(path)
        return float(.5 * (np.mean((df / self.force_scale) ** 2)
                           + np.mean((du / self.displacement_scale) ** 2)))
