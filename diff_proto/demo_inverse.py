"""Fit the reference material to synthetic force and displacement observations."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .adjoint import adjoint, observation_jacobian
from .forward import NAMES, TRUTH, Targets, cpu_threads, forward


OUT = Path(__file__).resolve().parent / "out"
INITIAL_FACTORS = (1.40, .65, 1.45, .60)


def log_coordinates(theta, time_scale):
    """A one-to-one chart for log(theta) that separates total shear from its split."""
    g, v, tau, mu = theta
    retained = v * tau / (tau + time_scale)
    relaxed = v * time_scale / (tau + time_scale)
    return np.log([g + v, relaxed / (g + retained), g / retained, mu])


def physical_parameters(coords, time_scale):
    """Invert the log chart and return the exact d(log theta)/d(coords).

    The positive partition of G_v is a coordinate choice for the search. All
    stresses, histories and observations are evaluated by the native material.
    """
    total = np.exp(coords[0])
    drop, share = expit(coords[1:3])
    g = total * (1 - drop) * share
    retained = total * (1 - drop) * (1 - share)
    relaxed = total * drop
    v = retained + relaxed
    w = retained / v
    theta = np.array([g, v, time_scale * retained / relaxed, np.exp(coords[3])])
    jac = np.array([[1., -drop, 1-share, 0.], [1., 1-w-drop, -w*share, 0.],
                    [0., -1., -share, 0.], [0., 0., 0., 1.]])
    return theta, jac


def conditioning(tape, target, loss, chart_jacobian):
    """Gauss-Newton metric of every normalized observation, four columns wide."""
    df, du = observation_jacobian(tape)
    J = np.vstack((df / (target.force_scale * np.sqrt(tape.forces.size)),
                   du.reshape(-1, 4) / (target.displacement_scale * np.sqrt(tape.displacements.size))))
    _, singular, axes = np.linalg.svd((J * tape.theta) @ chart_jacobian, full_matrices=False)
    scale = np.maximum(singular, max(.10 * np.sqrt(2 * loss), 1e-10))
    return axes.T / scale, [(-.65*s, .65*s) for s in scale]


def save_iteration_table(history, destination):
    """Keep the same precision as the terminal table, including the initial row."""
    table = np.column_stack((np.arange(len(history)), history))
    np.savetxt(destination, table, delimiter=",",
               header="iteration,loss,G_inf_MPa,G_v_MPa,tau_s,mu", comments="",
               fmt=("%d", "%.6e", "%.7f", "%.7f", "%.7f", "%.7f"))


def convergence_plot(history, destination):
    # Plotting is the only use of the repository's existing Matplotlib dependency.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    table = np.asarray(history)
    it = np.arange(len(table))
    fig = Figure(figsize=(10, 4.3), layout="constrained")
    FigureCanvasAgg(fig)
    ax_loss, ax_par = fig.subplots(1, 2)
    ax_loss.semilogy(it, table[:, 0], ".-", color="#2c6495", lw=1.7)
    ax_loss.set(ylabel="Normalized squared-error loss", title="Observation misfit")
    colors = ("#236aa1", "#c15d14", "#158072", "#8b4c86")
    labels = (r"$G_\infty$", r"$G_v$", r"$\tau$", r"$\mu$")
    ax_par.axhline(1., color="#676767", lw=1, ls="--", label="Truth")
    for j, (label, color) in enumerate(zip(labels, colors)):
        ax_par.plot(it, table[:, j + 1] / TRUTH[j], ".-", color=color, label=label, lw=1.6)
    ax_par.legend(ncol=3, frameon=False, fontsize=9)
    ax_par.set(ylabel="Estimate / true value", title="Material and friction parameters")
    for ax in (ax_loss, ax_par):
        ax.set(xlabel="Accepted L-BFGS-B iteration", xlim=(0, max(1, it[-1])))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("33° oblique indentation  |  Synthetic parameter recovery", fontsize=13)
    fig.savefig(destination, dpi=160)


def run_demo(steps=20, depth_mm=.4, iterations=25):
    if steps < 1 or iterations < 1 or not 0 < depth_mm <= 2:
        raise ValueError("Positive step and iteration counts and depth in (0, 2] mm required")
    depths = np.arange(1, steps + 1) * (depth_mm / steps)
    initial = np.array(TRUTH) * INITIAL_FACTORS
    OUT.mkdir(exist_ok=True)
    with cpu_threads():
        synthetic = forward(TRUTH, depths)
        target = Targets.from_path(synthetic)
        np.savez_compressed(
            OUT / "demo_targets.npz", depth_mm=depths, node_ids=target.nodes,
            reference_xz_mm=synthetic.problem.rest[target.nodes],
            force_z_n=target.forces, displacement_xz_mm=target.displacements,
            parameter_names=NAMES, true_parameters=TRUTH)
        print(f"{steps} steps to {depth_mm:g} mm, {len(synthetic.problem.dofs)} P1 elements, "
              f"{len(target.nodes)} near-tip nodes, target forward {synthetic.seconds:.2f} s",
              flush=True)
        del synthetic
        timings = []
        cached = None

        def evaluate(theta):
            nonlocal cached
            if cached is None or not np.array_equal(theta, cached[0].theta):
                tape = forward(theta, depths)
                result = adjoint(tape, target)
                timings.append((tape.seconds, result.seconds))
                cached = tape, result
            return cached

        history = []

        def record(loss, theta):
            print(f"{len(history):4d}  {loss:13.6e} " +
                  " ".join(f"{v:11.7f}" for v in theta), flush=True)
            history.append((loss, *theta))

        print("iter           loss   G_inf/MPa     G_v/MPa       tau/s          mu", flush=True)
        estimates = initial.copy()
        record(evaluate(estimates)[1].loss, estimates)
        conditioning_seconds = 0.
        while len(history) - 1 < iterations:
            tape, current = evaluate(estimates)
            begin = perf_counter()
            time_scale = .5 * (depth_mm - tape.problem.start) / tape.problem.loading_rate
            center = log_coordinates(estimates, time_scale)
            _, chart_jacobian = physical_parameters(center, time_scale)
            transform, bounds = conditioning(tape, target, current.loss, chart_jacobian)
            conditioning_seconds += perf_counter() - begin

            def parameters(z):
                if not np.any(z):
                    return tape.theta, chart_jacobian
                return physical_parameters(center + transform @ z, time_scale)

            def objective(z):
                theta, jac = parameters(z)
                _, value = evaluate(theta)
                return value.loss, transform.T @ jac.T @ (theta * value.gradient)

            def callback(intermediate_result):
                record(intermediate_result.fun, parameters(intermediate_result.x)[0])

            # Refresh the local coordinate system after five accepted iterates.
            # The budget counts all accepted L-BFGS-B iterations across restarts.
            block = min(5, iterations - (len(history) - 1))
            result = minimize(objective, np.zeros(4), method="L-BFGS-B", jac=True,
                              bounds=bounds, callback=callback,
                              options=dict(maxiter=block, ftol=1e-17, gtol=1e-11, maxls=18))
            estimates, _ = parameters(result.x)
            if result.nit == 0 or result.fun < 1e-24 or result.status not in (0, 1):
                break

    save_iteration_table(history, OUT / "demo_iterations.csv")
    convergence_plot(history, OUT / "demo_convergence.png")
    fwd, rev = np.median(timings, axis=0)
    print(f"{len(history)-1} total iterations, {len(timings)} forward/adjoint pairs, "
          f"last L-BFGS-B status: {result.message}")
    print("truth   ", np.array(TRUTH))
    print("estimate", estimates)
    print("relative parameter error (%)", 100 * (estimates / TRUTH - 1))
    print(f"Median forward {fwd:.3f} s, adjoint {rev:.3f} s, "
          f"paired total {np.median(np.sum(timings, axis=1)):.3f} s")
    print(f"Four-column tangent scans for log-coordinate conditioning: {conditioning_seconds:.2f} s total")
    print(OUT / "demo_convergence.png")
    return estimates, np.asarray(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--depth-mm", type=float, default=.4)
    parser.add_argument("--iterations", type=int, default=25)
    args = parser.parse_args()
    run_demo(args.steps, args.depth_mm, args.iterations)
