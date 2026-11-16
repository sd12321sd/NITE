import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/tfim6-complex-mpl')
sys.dont_write_bytecode = True
import numpy as np
from scipy.integrate import solve_ivp
from h3_exponential import InitialExponentialChart
from nite_common import NITE_TIME_SCALE, load_problem
ROOT = Path(__file__).resolve().parent

def geometry(charts, theta):
    p = charts[0].parameters
    return (charts[0].geometry(theta[:p]), charts[1].geometry(theta[p:]))

def cost_from_theta(charts, objective, theta):
    p = charts[0].parameters
    return objective.data(charts[0].geometry(theta[:p], False), charts[1].geometry(theta[p:], False))[0]

def validate(charts, objective):
    p = charts[0].parameters
    zero = np.zeros(2 * p)
    rng = np.random.default_rng(12014)
    point = rng.normal(size=2 * p)
    point[:p] *= 0.5 / np.linalg.norm(point[:p])
    point[p:] *= 0.7 / np.linalg.norm(point[p:])
    jacobian_error = gradient_error = inverse_error = state_velocity_error = metric_error = 0.0
    for theta in (zero, point):
        ((psi0, j0, _), (psi1, j1, _)) = geometry(charts, theta)
        (_, g0, g1, _, _, _) = objective.data(psi0, psi1)
        gradient = np.r_[np.real(j0.conj().T @ g0), np.real(j1.conj().T @ g1)]
        numeric = np.zeros_like(gradient)
        step = 1e-06
        for j in range(2 * p):
            (plus, minus) = (theta.copy(), theta.copy())
            plus[j] += step
            minus[j] -= step
            numeric[j] = (cost_from_theta(charts, objective, plus) - cost_from_theta(charts, objective, minus)) / (2 * step)
        np.testing.assert_allclose(numeric, gradient, atol=2e-08, rtol=2e-06)
        gradient_error = max(gradient_error, float(np.max(abs(numeric - gradient))))
        full_metric = np.zeros((2 * p, 2 * p))
        velocities = []
        for (i, (chart, psi, jac, raw)) in enumerate(((charts[0], psi0, j0, g0), (charts[1], psi1, j1, g1))):
            coordinate = theta[i * p:(i + 1) * p]
            metric = chart.fs_metric(coordinate)
            full_metric[i * p:(i + 1) * p, i * p:(i + 1) * p] = metric
            (s2, h2, a, b) = chart.metric_components(coordinate)
            analytic = s2 * np.eye(p) + (1 - s2) * np.outer(a, a) + (h2 - s2) * np.outer(b, b)
            np.testing.assert_allclose(metric, analytic, atol=2e-14)
            metric_error = max(metric_error, float(np.max(abs(metric - analytic))))
            numeric_jacobian = np.empty_like(jac)
            for j in range(p):
                (plus, minus) = (coordinate.copy(), coordinate.copy())
                plus[j] += step
                minus[j] -= step
                numeric_jacobian[:, j] = (chart.geometry(plus, False) - chart.geometry(minus, False)) / (2 * step)
            np.testing.assert_allclose(numeric_jacobian, jac, atol=2e-09, rtol=2e-08)
            jacobian_error = max(jacobian_error, float(np.max(abs(numeric_jacobian - jac))))
            (velocity, fallback) = chart.natural_velocity(coordinate, gradient[i * p:(i + 1) * p], 1e-12)
            assert not fallback
            velocities.append(velocity)
            actual = jac @ velocity
            actual -= psi * np.vdot(psi, actual)
            expected = -raw + psi * np.vdot(psi, raw)
            np.testing.assert_allclose(actual, expected, atol=2e-12)
            state_velocity_error = max(state_velocity_error, float(np.linalg.norm(actual - expected)))
        dense_velocity = -np.linalg.solve(full_metric, gradient)
        np.testing.assert_allclose(np.r_[velocities[0], velocities[1]], dense_velocity, atol=2e-12, rtol=2e-11)
        inverse_error = max(inverse_error, float(np.max(abs(np.r_[velocities[0], velocities[1]] - dense_velocity))))
        if not np.any(theta):
            np.testing.assert_allclose(full_metric, np.eye(2 * p), atol=2e-14)
    return dict(parameters_per_state=p, total_real_parameters=2 * p, max_Jacobian_FD_error=jacobian_error, max_coupled_gradient_FD_error=gradient_error, full_FS_metric_analytic_error=metric_error, full_FS_inverse_error=inverse_error, projected_state_velocity_error=state_velocity_error, initial_product_FS_metric_is_identity=True)

def run(charts, objective, method, times, args):
    p = charts[0].parameters
    fallbacks = np.zeros(2, int)
    max_stage_radii = np.zeros(2)
    began = time.perf_counter()

    def rhs(t, theta):
        (left, right) = geometry(charts, theta)
        (psi0, j0, r0) = left
        (psi1, j1, r1) = right
        max_stage_radii[:] = np.maximum(max_stage_radii, [r0, r1])
        (_, g0, g1, _, _, _) = objective.data(psi0, psi1)
        grad0 = np.real(j0.conj().T @ g0)
        grad1 = np.real(j1.conj().T @ g1)
        if method == 'gd':
            return -np.r_[grad0, grad1]
        (v0, f0) = charts[0].natural_velocity(theta[:p], grad0, args.rcond)
        (v1, f1) = charts[1].natural_velocity(theta[p:], grad1, args.rcond)
        fallbacks[:] += np.asarray([f0, f1], int)
        return np.r_[v0, v1]
    solution = solve_ivp(rhs, (0.0, float(times[-1])), np.zeros(2 * p), method='RK45', t_eval=times, rtol=args.rtol, atol=args.atol)
    if not solution.success or len(solution.t) != len(times):
        raise RuntimeError(solution.message)
    coordinates = solution.y.T
    states0 = np.asarray([charts[0].geometry(q[:p], False) for q in coordinates])
    states1 = np.asarray([charts[1].geometry(q[p:], False) for q in coordinates])
    data = np.asarray([[v for (j, v) in enumerate(objective.data(a, b)) if j not in (1, 2)] for (a, b) in zip(states0, states1)])
    (costs, e0, e1, overlap) = data.T
    for states in (states0, states1):
        np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1.0, atol=2e-11)
    ground_basis = objective.vectors[:, objective.ground_mask]
    excited_basis = objective.vectors[:, objective.excited_mask]
    radii = np.column_stack((np.linalg.norm(coordinates[:, :p], axis=1), np.linalg.norm(coordinates[:, p:], axis=1)))
    metric_min = np.asarray([[min(1.0, *chart.metric_components(q[i * p:(i + 1) * p])[:2]) for (i, chart) in enumerate(charts)] for q in coordinates])
    return dict(time=times, coordinates=coordinates, states0=states0, states1=states1, cost=costs, cost_error=costs - objective.target, energy0=e0, energy1=e1, energy0_error=abs(e0 - objective.energies[0]), energy1_error=abs(e1 - objective.energies[1]), overlap2=overlap, ground_subspace_overlap=np.sum(abs(states0 @ ground_basis.conj()) ** 2, axis=1), first_excited_subspace_overlap=np.sum(abs(states1 @ excited_basis.conj()) ** 2, axis=1), radius=radii, minimum_metric_eigenvalue=metric_min, nfev=solution.nfev, singular_chart_pseudoinverse_calls=fallbacks, max_stage_radii=max_stage_radii, elapsed_seconds=time.perf_counter() - began)

def plots(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = (('cost_error', 'Cost error $C-C_\\star$'), ('energy0_error', 'Ground-state energy error'), ('energy1_error', 'First-excited energy error'), ('overlap2', 'State overlap $|\\langle\\psi_0|\\psi_1\\rangle|^2$'))
    methods = (('nite', 'NITE: full product FS metric', '#2468ac'), ('gd', 'GD: Euclidean coordinate metric', '#29935f'))
    count = len(results['gd']['cost_error'])
    for statistic in ('mean', 'mean_log'):
        (fig, axes) = plt.subplots(2, 2, figsize=(11.5, 7.5))
        for (ax, (key, title)) in zip(axes.flat, panels):
            for (method, label, color) in methods:
                if statistic == 'mean':
                    y = np.maximum(np.mean(results[method][key], axis=0), 1e-14)
                    ax.semilogy(NITE_TIME_SCALE * results[method]['time'], y, lw=2, color=color, label=label)
                else:
                    y = np.mean(np.log10(np.maximum(results[method][key], 1e-14)), axis=0)
                    ax.plot(NITE_TIME_SCALE * results[method]['time'], y, lw=2, color=color, label=label)
            ax.set_title(title)
            ax.set_xlabel('Time')
            ax.set_ylabel('Arithmetic mean' if statistic == 'mean' else 'Mean log10(error / overlap)')
            ax.grid(alpha=0.22)
            ax.legend(fontsize=8)
        fig.suptitle(f'H2 ground + first excited: initial-centered exponential coordinates ({count} runs)')
        fig.text(0.5, 0.015, 'Same Hamiltonian, energy weights, penalty, physical initial pairs and RK45 settings', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        filename = 'comparison' if statistic == 'mean' else 'comparison_mean_log'
        fig.savefig(output / (filename + '.png'), dpi=170)
        fig.savefig(output / (filename + '.pdf'))
        plt.close(fig)
    (fig, ax) = plt.subplots(figsize=(7.5, 4.6))
    for (method, label, color) in methods:
        offset = -0.1 if method == 'nite' else 0.1
        ax.scatter(np.arange(1, count + 1) + offset, np.maximum(results[method]['cost_error'][:, -1], 1e-14), s=50, color=color, label=label)
    ax.set_yscale('log')
    ax.set_xticks(np.arange(1, count + 1))
    ax.grid(alpha=0.22)
    ax.set_xlabel('Initial pair (trial)')
    ax.set_ylabel('Final cost error $C-C_\\star$')
    ax.set_title('H2: individual outcomes at T=' + str(NITE_TIME_SCALE * results['gd']['time'][-1]))
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output / 'run_endpoints.png', dpi=170)
    fig.savefig(output / 'run_endpoints.pdf')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=54321)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--time', type=float, default=120.0)
    parser.add_argument('--samples', type=int, default=401)
    parser.add_argument('--rtol', type=float, default=1e-08)
    parser.add_argument('--atol', type=float, default=1e-10)
    parser.add_argument('--rcond', type=float, default=1e-12)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    objective, source, _ = load_problem('h2')
    energies, eigenvectors = objective.energies, objective.vectors
    h = objective.h
    output = ROOT / f'results_h2_exponential_repeats{args.repeats}_T{args.time:g}'
    output.mkdir(exist_ok=True)
    np.save(output / 'h2_eigenvalues.npy', energies)
    np.save(output / 'h2_eigenstates.npy', eigenvectors)
    times = np.linspace(0.0, args.time, args.samples)
    rows = dict(gd=[], nite=[])
    (initials, bases) = ([], [])
    checks = None
    for i in range(args.repeats):
        rng = np.random.default_rng(args.seed + i)
        initial0 = rng.normal(size=len(h)) + 1j * rng.normal(size=len(h))
        initial1 = rng.normal(size=len(h)) + 1j * rng.normal(size=len(h))
        initial0 /= np.linalg.norm(initial0)
        initial1 /= np.linalg.norm(initial1)
        charts = [InitialExponentialChart(initial0), InitialExponentialChart(initial1)]
        initials.append([initial0, initial1])
        bases.append([chart.basis for chart in charts])
        if i == 0:
            checks = validate(charts, objective)
            print('VALIDATION: ' + json.dumps(checks), flush=True)
            if args.validate_only:
                return
        for method in ('gd', 'nite'):
            result = run(charts, objective, method, times, args)
            rows[method].append(result)
            np.savez_compressed(output / f'{method}_run{i + 1}.npz', **result)
            print(f"{method} run={i + 1}: cost error={result['cost_error'][-1]:.8g}, E0 error={result['energy0_error'][-1]:.8g}, E1 error={result['energy1_error'][-1]:.8g}, overlap2={result['overlap2'][-1]:.8g}, max radii={result['radius'].max(axis=0)}, nfev={result['nfev']}, elapsed={result['elapsed_seconds']:.2f}s, fallback={result['singular_chart_pseudoinverse_calls']}", flush=True)
    (results, summary) = ({}, {})
    for (method, records) in rows.items():
        results[method] = {key: np.asarray([r[key] for r in records]) for key in records[0]}
        results[method]['time'] = times
        np.savez_compressed(output / f'{method}.npz', **results[method])
        keys = ('cost', 'cost_error', 'energy0_error', 'energy1_error', 'overlap2', 'ground_subspace_overlap', 'first_excited_subspace_overlap')
        summary[method] = {f'mean_final_{key}': float(results[method][key][:, -1].mean()) for key in keys}
        summary[method].update(median_final_cost_error=float(np.median(results[method]['cost_error'][:, -1])), final_cost_error_by_run=results[method]['cost_error'][:, -1].tolist(), final_energy0_by_run=results[method]['energy0'][:, -1].tolist(), final_energy1_by_run=results[method]['energy1'][:, -1].tolist(), max_norm_error=max((float(np.max(abs(np.linalg.norm(results[method][key], axis=2) - 1))) for key in ('states0', 'states1'))), max_sampled_radii=results[method]['radius'].max(axis=(0, 1)).tolist(), max_stage_radii=results[method]['max_stage_radii'].max(axis=0).tolist(), min_sampled_FS_eigenvalue=float(results[method]['minimum_metric_eigenvalue'].min()), max_cost_increase=float(np.max(np.diff(results[method]['cost'], axis=1))), nfev=results[method]['nfev'].tolist(), elapsed_seconds=results[method]['elapsed_seconds'].tolist(), singular_chart_pseudoinverse_calls=results[method]['singular_chart_pseudoinverse_calls'].tolist())
    summary['NITE_lower_final_cost_run_count'] = int(np.count_nonzero(results['nite']['cost_error'][:, -1] < results['gd']['cost_error'][:, -1]))
    np.save(output / 'initial_complex_pairs.npy', np.asarray(initials))
    np.save(output / 'orthonormal_complements.npy', np.asarray(bases))
    config = dict(model='H2, STO-3G, bondlength 1.1', qubits=4, states=2, parameters_per_state=2 * (len(h) - 1), total_real_parameters=4 * (len(h) - 1), coefficients=dict(lam0=objective.lam0, lam1=objective.lam1, lam_p=objective.penalty), E0=float(energies[0]), E1=float(energies[1]), target=float(objective.target), first_excited_degeneracy=int(objective.excited_mask.sum()), repeats=args.repeats, seeds=list(range(args.seed, args.seed + args.repeats)), T=args.time, samples=args.samples, solver='RK45', rtol=args.rtol, atol=args.atol, rcond_at_coordinate_singularity=args.rcond, objective='1.2 <psi0|H|psi0> + <psi1|H|psi1> + 10 |<psi0|psi1>|^2', coordinates='Independent initial-centered exponential map for each of the two states', initialization='All 60 coordinates zero; Gaussian physical initial pairs for each recorded seed', gradient='Same correctly differentiated coupled cost; Re(J^dagger g_raw) with factor 2 once', GD='-gradient_theta', NITE='-G_FS^{-1} gradient_theta', metric='Exact full product FS metric G0 direct-sum G1, not a block approximation', normalization='Unit norm by construction; no post-update normalization or radius parameter', scaling='No metric rescaling or added ridge', basis='Original computational basis unchanged', Hamiltonian_source=source, validation=checks)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plots(results, output)
    print('SUMMARY: ' + json.dumps(summary), flush=True)
    print('OUTPUT: ' + str(output), flush=True)
if __name__ == '__main__':
    main()
