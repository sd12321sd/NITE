import argparse
import json
import os
from pathlib import Path
import sys
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/tfim6-complex-mpl')
sys.dont_write_bytecode = True
import numpy as np
from h3_exponential import InitialExponentialChart, load_problem, run, validate
from nite_common import NITE_TIME_SCALE
ROOT = Path(__file__).resolve().parent

def plot(results, output, maximum_qfi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (fig, axes) = plt.subplots(1, 2, figsize=(11, 4.4))
    for (method, label, color) in (('nite', 'NITE / QNG: full FS metric', '#2468ac'), ('gd', 'GD: Euclidean coordinate metric', '#29935f')):
        errors = np.maximum(maximum_qfi - results[method]['qfi'], 1e-14)
        time = NITE_TIME_SCALE * results[method]['time']
        axes[0].plot(time, np.mean(np.log10(errors), axis=0), color=color, lw=2, label=label)
        axes[1].semilogy(time, np.mean(errors, axis=0), color=color, lw=2, label=label)
    axes[0].set_ylabel('Mean log10(16 - QFI)')
    axes[1].set_ylabel('Arithmetic mean QFI error (16 - QFI)')
    for ax in axes:
        ax.set_xlabel('Time')
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
    repeats = results['gd']['qfi'].shape[0]
    fig.suptitle(f'4-qubit sensing — initial-centered exponential coordinates ({repeats} runs)')
    fig.text(0.5, 0.015, 'Same physical initial states, generator, objective and RK45 settings; no metric rescaling', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(output / 'comparison.png', dpi=180)
    fig.savefig(output / 'comparison.pdf')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=54321)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--time', type=float, default=0.5)
    parser.add_argument('--samples', type=int, default=201)
    parser.add_argument('--rtol', type=float, default=1e-08)
    parser.add_argument('--atol', type=float, default=1e-10)
    parser.add_argument('--rcond', type=float, default=1e-12)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    (objective, source, _) = load_problem('sensing')
    spectrum = np.linalg.eigvalsh(objective.h)
    maximum_qfi = float((spectrum[-1] - spectrum[0]) ** 2)
    np.testing.assert_allclose(maximum_qfi, 16.0, atol=1e-13)
    output = ROOT / f'results_sensing_exponential_repeats{args.repeats}_T{args.time:g}'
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
            record['qfi'] = 4 * record['variance']
            record['qfi_error'] = maximum_qfi - record['qfi']
            record['cost'] = -record['qfi']
            records[method].append(record)
            np.savez_compressed(output / f'{method}_run{i + 1}.npz', **record)
            print(f"{method} run={i + 1}: QFI={record['qfi'][-1]:.12g}, error={record['qfi_error'][-1]:.8g}, radius={record['radius'].max():.6f}, nfev={record['nfev']}, elapsed={record['elapsed_seconds']:.2f}s, fallback={record['singular_chart_pseudoinverse_calls']}", flush=True)
    (results, summary) = ({}, {})
    for (method, rows) in records.items():
        results[method] = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
        results[method]['time'] = times
        np.savez_compressed(output / f'{method}.npz', **results[method])
        final = results[method]['qfi_error'][:, -1]
        summary[method] = dict(mean_final_QFI=float(results[method]['qfi'][:, -1].mean()), mean_final_QFI_error=float(final.mean()), median_final_QFI_error=float(np.median(final)), final_QFI_by_run=results[method]['qfi'][:, -1].tolist(), final_QFI_error_by_run=final.tolist(), max_state_norm_error=float(np.max(abs(np.linalg.norm(results[method]['states'], axis=2) - 1))), max_radius=float(results[method]['radius'].max()), max_stage_radius=float(results[method]['max_stage_radius'].max()), min_sampled_FS_eigenvalue=float(results[method]['minimum_metric_eigenvalue'].min()), min_QFI_increase=float(np.min(np.diff(results[method]['qfi'], axis=1))), nfev=results[method]['nfev'].tolist(), elapsed_seconds=results[method]['elapsed_seconds'].tolist(), singular_chart_pseudoinverse_calls=results[method]['singular_chart_pseudoinverse_calls'].tolist())
    summary['maximum_QFI'] = maximum_qfi
    summary['NITE_higher_final_QFI_run_count'] = int(np.count_nonzero(results['nite']['qfi'][:, -1] > results['gd']['qfi'][:, -1]))
    np.save(output / 'initial_complex_states.npy', np.asarray(initial_states))
    np.save(output / 'orthonormal_complements.npy', np.asarray(bases))
    config = dict(model='4-qubit collective phase sensing', dimension=len(objective.h), real_parameters=2 * (len(objective.h) - 1), repeats=args.repeats, seeds=list(range(args.seed, args.seed + args.repeats)), T=args.time, samples=args.samples, solver='RK45', rtol=args.rtol, atol=args.atol, rcond_at_coordinate_singularity=args.rcond, generator='H = (1/2) sum_i Z_i, constructed analytically', objective='-QFI = -4 Var(H), same scale as sensing_diff.py', maximum_QFI=maximum_qfi, coordinates='w in C^(D-1), psi=cos(||w||) psi0+sinc(||w||) B w, theta=(Re w, Im w)', initialization='theta0=0; Gaussian physical initial state for each recorded seed', gradient='Re(J^dagger g_raw), g_raw=-8(H^2 psi-2 <H> H psi)', GD='-gradient_theta', NITE='-G_FS^{-1} gradient_theta; exact full metric, no rescaling or ridge', metric='Re(J^dagger J-J^dagger psi psi^dagger J); analytic full inverse checked against dense solve', coordinate_domain='Unrestricted coordinate ODE; no clipping or post-update normalization', coordinate_singularity='Chart is regular for ||w||<pi/2, not a globally nonsingular representation', generator_source=source, validation=checks)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plot(results, output, maximum_qfi)
    print('SUMMARY: ' + json.dumps(summary), flush=True)
    print('OUTPUT: ' + str(output), flush=True)
if __name__ == '__main__':
    main()
