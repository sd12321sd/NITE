from nite_common import resolve_h2_rate_directory, load_h2_rate_data
from pathlib import Path
import argparse
ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=None)
parser.add_argument('--analysis', type=Path, default=ROOT / 'analysis')
parser.add_argument('--output', type=Path, default=ROOT / 'figures')
args = parser.parse_args()
args.analysis.mkdir(parents=True, exist_ok=True)
args.output.mkdir(parents=True, exist_ok=True)
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
RESULT_DIR = resolve_h2_rate_directory(args.data)
OUT_TXT = args.analysis / 'per_run_degenerate_lambda_rate_comparison.txt'
OUT_CSV = args.analysis / 'per_run_degenerate_lambda_rate_comparison.csv'
OUT_PDF = args.output / 'per_run_degenerate_lambda_rate_comparison.pdf'
LAM0 = 1.2
LAM1 = 1.0
LAM_P = 10.0
ZERO_TOL = 1e-09
EPS = 1e-14

def build_pair_hessian(eigvals, target0, target1):
    dim = len(eigvals)
    entries = []
    index = {}
    for (state, target) in [(0, target0), (1, target1)]:
        for eig_index in range(dim):
            if eig_index == target:
                continue
            for part in ('re', 'im'):
                index[state, eig_index, part] = len(entries)
                entries.append((state, eig_index, part))
    hess = np.zeros((len(entries), len(entries)), dtype=float)
    for (coord, (state, eig_index, _part)) in enumerate(entries):
        lam = LAM0 if state == 0 else LAM1
        target = target0 if state == 0 else target1
        hess[coord, coord] += 2.0 * lam * (eigvals[eig_index] - eigvals[target])
    coeffs = {index[0, target1, 're']: 1.0 + 0j, index[0, target1, 'im']: 0.0 - 1j, index[1, target0, 're']: 1.0 + 0j, index[1, target0, 'im']: 0.0 + 1j}
    for (i, ci) in coeffs.items():
        for (j, cj) in coeffs.items():
            hess[i, j] += 2.0 * LAM_P * np.real(np.conj(ci) * cj)
    return 0.5 * (hess + hess.T)

def fit_rate(time, err, t_min, t_max):
    mask = (time >= t_min) & (time <= t_max) & np.isfinite(err) & (err > EPS)
    if np.count_nonzero(mask) < 3:
        return (np.nan, np.nan)
    y = np.log(err[mask])
    (slope, intercept) = np.polyfit(time[mask], y, 1)
    pred = slope * time[mask] + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return (-slope, r2)

def main():
    eigvals, time, cost_nite, runs = load_h2_rate_data(RESULT_DIR)
    cost_target = LAM0 * eigvals[0] + LAM1 * eigvals[1]
    cost_err = np.abs(cost_nite - cost_target)
    windows = [(0.0, 20.0), (10.0, 40.0), (20.0, 60.0), (40.0, 120.0)]
    rows = []
    for (_, row) in runs.iterrows():
        run = int(row['run'])
        target0 = int(row['nite_phi0_index'])
        target1 = int(row['nite_phi1_index'])
        hess = build_pair_hessian(eigvals, target0, target1)
        hess_eigs = np.linalg.eigvalsh(hess)
        positive = hess_eigs[hess_eigs > ZERO_TOL]
        lambda_perp = float(positive[0])
        zero_count = int(np.count_nonzero(np.abs(hess_eigs) <= ZERO_TOL))
        for (t_min, t_max) in windows:
            (rate, r2) = fit_rate(time, cost_err[run - 1], t_min, t_max)
            rows.append({'run': run, 'final_pair': f'({target0}, {target1})', 'zero_hessian_modes': zero_count, 'lambda_perp': lambda_perp, 'theory_lambda_perp': lambda_perp, 'fit_window': f'{t_min:g}-{t_max:g}', 'empirical_rate_from_ln_cost_error': rate, 'r2': r2, 'final_cost_error': float(cost_err[run - 1, -1]), 'final_cost': float(cost_nite[run - 1, -1])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    selected = df[df['fit_window'] == '40-120'].copy()
    with open(OUT_TXT, 'w', encoding='utf-8') as f:
        f.write('H2 no-magnetic-field per-run degenerate Hessian / NITE rate comparison\n')
        f.write('========================================================================\n\n')
        f.write('The first excited level is threefold degenerate: E1=E2=E3.\n')
        f.write('Therefore the minimizer set for phi1 is CP^2, giving 4 zero Hessian modes.\n')
        f.write('Rates are fitted from ln(|C(t)-C*|)=const-rate*t.\n\n')
        f.write(f'Cost target C*: {cost_target:.16f}\n')
        f.write('Low spectrum:\n')
        for (i, e) in enumerate(eigvals[:8]):
            f.write(f'  E[{i}] = {e:.16f}\n')
        f.write('\n')
        f.write('Primary comparison using fit window 40-120:\n')
        f.write(selected[['run', 'final_pair', 'zero_hessian_modes', 'lambda_perp', 'theory_lambda_perp', 'empirical_rate_from_ln_cost_error', 'r2', 'final_cost_error']].to_string(index=False))
        f.write('\n\nAll fit windows are saved in per_run_degenerate_lambda_rate_comparison.csv.\n')
    colors = plt.cm.tab10(np.linspace(0, 1, cost_err.shape[0]))
    (fig, axes) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    ax = axes[0]
    plot_mask = time <= 120.0
    for run in range(1, cost_err.shape[0] + 1):
        ax.semilogy(time[plot_mask], cost_err[run - 1, plot_mask] + EPS, color=colors[run - 1], label=f'run {run}')
    ref_rate = float(selected['theory_lambda_perp'].iloc[0])
    anchor_t = 40.0
    anchor_idx = int(np.argmin(np.abs(time - anchor_t)))
    anchor_val = np.median(cost_err[:, anchor_idx])
    ref = anchor_val * np.exp(-ref_rate * (time - time[anchor_idx]))
    ax.semilogy(time[plot_mask], ref[plot_mask] + EPS, 'k--', linewidth=1.4, label=f'decay rate $\\lambda_*={ref_rate:.5f}$')
    ax.set_xlabel('Time')
    ax.set_ylabel('$|C(t)-C^*|$')
    ax.set_title('NITE cost-error curves')
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    x = np.arange(1, len(selected) + 1)
    width = 0.38
    ax.bar(x - width / 2, selected['empirical_rate_from_ln_cost_error'], width, label='empirical rate')
    ax.bar(x + width / 2, selected['theory_lambda_perp'], width, label='$\\lambda_*$')
    ax.set_xticks(x)
    ax.set_xlabel('Run')
    ax.set_ylabel('Rate')
    ax.set_title('Rate comparison, fit window 40-120')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(open(OUT_TXT, encoding='utf-8').read())
    print(f'Wrote {OUT_CSV}')
    print(f'Wrote {OUT_PDF}')
if __name__ == '__main__':
    main()
