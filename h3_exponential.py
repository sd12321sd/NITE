import argparse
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
ROOT = Path(__file__).resolve().parent
from nite_common import NITE_TIME_SCALE, load_problem

class InitialExponentialChart:

    def __init__(self, initial):
        self.initial = np.asarray(initial, complex).copy()
        np.testing.assert_allclose(np.vdot(self.initial, self.initial), 1.0, atol=2e-14)
        self.dimension = len(initial)
        self.nw = self.dimension - 1
        self.parameters = 2 * self.nw
        (q, _) = np.linalg.qr(self.initial[:, None], mode='complete')
        self.basis = q[:, 1:]
        self.linear_jacobian = np.column_stack((self.basis, 1j * self.basis))

    def geometry(self, theta, derivative=True):
        radius = float(np.linalg.norm(theta))
        w = theta[:self.nw] + 1j * theta[self.nw:]
        tangent = self.basis @ w
        sinc = float(np.sinc(radius / np.pi))
        psi = np.cos(radius) * self.initial + sinc * tangent
        if not derivative:
            return psi
        if radius < 0.0001:
            r2 = radius ** 2
            sinc_derivative_over_r = -1.0 / 3.0 + r2 / 30.0 - r2 * r2 / 840.0
        else:
            sinc_derivative_over_r = (radius * np.cos(radius) - np.sin(radius)) / radius ** 3
        radial_term = -sinc * self.initial + sinc_derivative_over_r * tangent
        jacobian = sinc * self.linear_jacobian + np.outer(radial_term, theta)
        return (psi, jacobian, radius)

    def from_state(self, state):
        overlap = np.vdot(self.initial, state)
        psi = state * np.exp(-1j * np.angle(overlap)) if abs(overlap) > 1e-14 else state
        radius = float(np.arccos(np.clip(abs(overlap), 0.0, 1.0)))
        w = self.basis.conj().T @ psi / np.sinc(radius / np.pi)
        return np.r_[w.real, w.imag]

    def metric_components(self, theta):
        radius = float(np.linalg.norm(theta))
        if radius == 0.0:
            return (1.0, 1.0, np.zeros_like(theta), np.zeros_like(theta))
        radial = theta / radius
        phase_radial = np.r_[-theta[self.nw:], theta[:self.nw]] / radius
        transverse_weight = float(np.sinc(radius / np.pi) ** 2)
        phase_weight = float(np.sinc(2 * radius / np.pi) ** 2)
        return (transverse_weight, phase_weight, radial, phase_radial)

    def fs_metric(self, theta):
        (psi, jacobian, _) = self.geometry(theta)
        overlap = jacobian.conj().T @ psi
        metric = np.real(jacobian.conj().T @ jacobian - np.outer(overlap, overlap.conj()))
        return 0.5 * (metric + metric.T)

    def natural_velocity(self, theta, gradient, rcond):
        (transverse, phase, a, b) = self.metric_components(theta)
        if not np.any(theta):
            return (-gradient, False)
        radial_part = a * np.dot(a, gradient)
        phase_part = b * np.dot(b, gradient)
        transverse_part = gradient - radial_part - phase_part
        fallback = min(transverse, phase) <= 1e-28
        transverse_inverse = 1.0 / transverse if not fallback or transverse > rcond else 0.0
        phase_inverse = 1.0 / phase if not fallback or phase > rcond else 0.0
        return (-(radial_part + phase_inverse * phase_part + transverse_inverse * transverse_part), fallback)

def validate(chart, objective):
    np.testing.assert_allclose(chart.basis.conj().T @ chart.basis, np.eye(chart.nw), atol=2e-14)
    np.testing.assert_allclose(chart.basis.conj().T @ chart.initial, 0.0, atol=2e-14)
    zero = np.zeros(chart.parameters)
    np.testing.assert_allclose(chart.geometry(zero, False), chart.initial, atol=2e-14)
    np.testing.assert_allclose(chart.fs_metric(zero), np.eye(chart.parameters), atol=2e-14)
    rng = np.random.default_rng(12014)
    theta = rng.normal(size=chart.parameters)
    theta *= 0.8 / np.linalg.norm(theta)
    max_j_error = max_g_error = max_metric_error = max_state_error = max_inverse_error = 0.0
    for point in (zero, theta):
        (psi, jacobian, _) = chart.geometry(point)
        (_, raw, _, _) = objective.data(psi)
        gradient = np.real(jacobian.conj().T @ raw)
        numeric_jacobian = np.empty_like(jacobian)
        numeric_gradient = np.empty(chart.parameters)
        delta = 1e-06
        for j in range(chart.parameters):
            (plus, minus) = (point.copy(), point.copy())
            plus[j] += delta
            minus[j] -= delta
            (p, m) = (chart.geometry(plus, False), chart.geometry(minus, False))
            numeric_jacobian[:, j] = (p - m) / (2 * delta)
            numeric_gradient[j] = (objective.data(p)[0] - objective.data(m)[0]) / (2 * delta)
        np.testing.assert_allclose(numeric_jacobian, jacobian, atol=2e-09, rtol=2e-08)
        np.testing.assert_allclose(numeric_gradient, gradient, atol=2e-08, rtol=2e-06)
        full_metric = chart.fs_metric(point)
        (s2, h2, a, b) = chart.metric_components(point)
        analytic_metric = s2 * np.eye(chart.parameters) + (1 - s2) * np.outer(a, a) + (h2 - s2) * np.outer(b, b)
        np.testing.assert_allclose(full_metric, analytic_metric, atol=2e-14)
        (velocity, fallback) = chart.natural_velocity(point, gradient, 1e-12)
        assert not fallback
        dense_velocity = -np.linalg.solve(full_metric, gradient)
        np.testing.assert_allclose(velocity, dense_velocity, atol=2e-12, rtol=2e-11)
        physical = jacobian @ velocity
        physical -= psi * np.vdot(psi, physical)
        exact = -raw + psi * np.vdot(psi, raw)
        np.testing.assert_allclose(physical, exact, atol=2e-12)
        np.testing.assert_allclose(np.vdot(psi, psi), 1.0, atol=2e-14)
        max_j_error = max(max_j_error, float(np.max(abs(numeric_jacobian - jacobian))))
        max_g_error = max(max_g_error, float(np.max(abs(numeric_gradient - gradient))))
        max_metric_error = max(max_metric_error, float(np.max(abs(full_metric - analytic_metric))))
        max_state_error = max(max_state_error, float(np.linalg.norm(physical - exact)))
        max_inverse_error = max(max_inverse_error, float(np.max(abs(velocity - dense_velocity))))
    for j in range(chart.dimension):
        state = np.zeros(chart.dimension, complex)
        state[j] = 1.0
        psi = chart.geometry(chart.from_state(state), False)
        np.testing.assert_allclose(abs(np.vdot(psi, state)) ** 2, 1.0, atol=2e-13)
    state = chart.basis[:, 0]
    psi = chart.geometry(chart.from_state(state), False)
    np.testing.assert_allclose(abs(np.vdot(psi, state)) ** 2, 1.0, atol=2e-13)
    return dict(max_Jacobian_FD_error=max_j_error, max_gradient_FD_error=max_g_error, full_FS_analytic_error=max_metric_error, full_FS_inverse_error=max_inverse_error, natural_gradient_physical_flow_error=max_state_error, initial_FS_identity_error=float(np.max(abs(chart.fs_metric(zero) - np.eye(chart.parameters)))), basis_and_orthogonal_states_represented=True)

def run(chart, objective, method, times, args):
    fallbacks = 0
    max_stage_radius = 0.0
    began = time.perf_counter()

    def rhs(t, theta):
        nonlocal fallbacks, max_stage_radius
        (psi, jacobian, radius) = chart.geometry(theta)
        max_stage_radius = max(max_stage_radius, radius)
        (_, raw, _, _) = objective.data(psi)
        gradient = np.real(jacobian.conj().T @ raw)
        if method == 'gd':
            return -gradient
        (velocity, fallback) = chart.natural_velocity(theta, gradient, args.rcond)
        fallbacks += int(fallback)
        return velocity
    solution = solve_ivp(rhs, (0.0, float(times[-1])), np.zeros(chart.parameters), method='RK45', t_eval=times, rtol=args.rtol, atol=args.atol)
    if not solution.success or len(solution.t) != len(times):
        raise RuntimeError(solution.message)
    coordinates = solution.y.T
    states = np.asarray([chart.geometry(q, False) for q in coordinates])
    data = [objective.data(psi) for psi in states]
    radii = np.linalg.norm(coordinates, axis=1)
    minimum_metric_eigenvalues = np.asarray([min(1.0, *chart.metric_components(q)[:2]) for q in coordinates])
    np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1.0, atol=2e-11)
    return dict(coordinates=coordinates, states=states, time=times, variance=np.asarray([row[3] for row in data]), energy=np.asarray([row[2] for row in data]), radius=radii, minimum_metric_eigenvalue=minimum_metric_eigenvalues, nfev=solution.nfev, singular_chart_pseudoinverse_calls=fallbacks, max_stage_radius=max_stage_radius, elapsed_seconds=time.perf_counter() - began)

def plot(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (fig, axes) = plt.subplots(1, 2, figsize=(11, 4.4))
    for (method, label, color) in (('nite', 'NITE / QNG: full FS metric', '#2468ac'), ('gd', 'GD: Euclidean coordinate metric', '#29935f')):
        variance = np.maximum(results[method]['variance'], 1e-14)
        time = NITE_TIME_SCALE * results[method]['time']
        axes[0].plot(time, np.mean(np.log10(variance), axis=0), color=color, lw=2, label=label)
        axes[1].semilogy(time, np.mean(variance, axis=0), color=color, lw=2, label=label)
    axes[0].set_ylabel('Mean log10(variance)')
    axes[1].set_ylabel('Arithmetic mean variance')
    for ax in axes:
        ax.set_xlabel('Time')
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
    fig.suptitle('H3+ variance — initial-centered exponential coordinates (10 runs)')
    fig.text(0.5, 0.015, 'Same physical initial states, Hamiltonian, objective and RK45 settings; no metric rescaling', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(output / 'comparison.png', dpi=180)
    fig.savefig(output / 'comparison.pdf')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=54321)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--time', type=float, default=500.0)
    parser.add_argument('--samples', type=int, default=201)
    parser.add_argument('--rtol', type=float, default=1e-08)
    parser.add_argument('--atol', type=float, default=1e-10)
    parser.add_argument('--rcond', type=float, default=1e-12)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    (objective, source, _) = load_problem('h3')
    output = ROOT / f'results_h3_exponential_repeats{args.repeats}_T{args.time:g}'
    output.mkdir(exist_ok=True)
    times = np.linspace(0.0, args.time, args.samples)
    (initial_states, bases) = ([], [])
    records = dict(gd=[], nite=[])
    checks = None
    for i in range(args.repeats):
        rng = np.random.default_rng(args.seed + i)
        initial = rng.normal(size=len(objective.h)) + 1j * rng.normal(size=len(objective.h))
        initial /= np.linalg.norm(initial)
        chart = InitialExponentialChart(initial)
        initial_states.append(initial)
        bases.append(chart.basis)
        if i == 0:
            checks = validate(chart, objective)
            print('VALIDATION: ' + json.dumps(checks), flush=True)
            if args.validate_only:
                return
        for method in ('gd', 'nite'):
            record = run(chart, objective, method, times, args)
            records[method].append(record)
            np.savez_compressed(output / f'{method}_run{i + 1}.npz', **record)
            print(f"{method} run={i + 1}: variance={record['variance'][-1]:.8g}, energy={record['energy'][-1]:.9g}, max radius={record['radius'].max():.6f}, nfev={record['nfev']}, elapsed={record['elapsed_seconds']:.2f}s, fallback={record['singular_chart_pseudoinverse_calls']}", flush=True)
    (results, summary) = ({}, {})
    for (method, rows) in records.items():
        results[method] = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
        results[method]['time'] = times
        np.savez_compressed(output / f'{method}.npz', **results[method])
        final = results[method]['variance'][:, -1]
        summary[method] = dict(mean_final_variance=float(final.mean()), median_final_variance=float(np.median(final)), final_variance_by_run=final.tolist(), final_energy_by_run=results[method]['energy'][:, -1].tolist(), max_state_norm_error=float(np.max(abs(np.linalg.norm(results[method]['states'], axis=2) - 1))), max_radius=float(results[method]['radius'].max()), min_sampled_FS_eigenvalue=float(results[method]['minimum_metric_eigenvalue'].min()), max_variance_increase=float(np.max(np.diff(results[method]['variance'], axis=1))), nfev=results[method]['nfev'].tolist(), elapsed_seconds=results[method]['elapsed_seconds'].tolist(), singular_chart_pseudoinverse_calls=results[method]['singular_chart_pseudoinverse_calls'].tolist())
    summary['GD_lower_final_variance_run_count'] = int(np.count_nonzero(results['gd']['variance'][:, -1] < results['nite']['variance'][:, -1]))
    np.save(output / 'initial_complex_states.npy', np.asarray(initial_states))
    np.save(output / 'orthonormal_complements.npy', np.asarray(bases))
    config = dict(model='H3+ STO-3G, 6 qubits', dimension=len(objective.h), real_parameters=2 * (len(objective.h) - 1), repeats=args.repeats, seeds=list(range(args.seed, args.seed + args.repeats)), T=args.time, samples=args.samples, solver='RK45', rtol=args.rtol, atol=args.atol, rcond_at_coordinate_singularity=args.rcond, objective='Var(H), H3+ STO-3G Hamiltonian', coordinates='w in C^(D-1), psi=cos(||w||) psi0+sinc(||w||) B w, theta=(Re w, Im w)', initialization='theta0=0; Gaussian physical initial state for each recorded seed', gradient='Re(J^dagger g_raw), g_raw=2(H^2 psi-2 <H> H psi)', GD='-gradient_theta', NITE='-G_FS^{-1} gradient_theta; exact full metric, no rescaling or ridge', metric='Re(J^dagger J-J^dagger psi psi^dagger J); analytic full inverse validated against dense solve', coordinate_domain='Unrestricted coordinate ODE; no clipping or post-update normalization', coordinate_singularity='Chart is regular for ||w||<pi/2, not a globally nonsingular representation', Hamiltonian_source=source, validation=checks)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plot(results, output)
    print('SUMMARY: ' + json.dumps(summary), flush=True)
    print('OUTPUT: ' + str(output), flush=True)
if __name__ == '__main__':
    main()
