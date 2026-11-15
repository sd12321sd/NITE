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
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
RESULT_DIR = resolve_h2_rate_directory(args.data)
OUT_PDF = args.output / 'rate.pdf'
EPS = 1e-14

def panel_label(ax, label):
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, ha='left', va='bottom', fontsize=12, clip_on=False)

def main():
    eigvals, time, cost_nite, _ = load_h2_rate_data(RESULT_DIR)
    df = pd.read_csv(args.analysis / 'per_run_degenerate_lambda_rate_comparison.csv')
    cost_target = 1.2 * eigvals[0] + eigvals[1]
    cost_err = np.abs(cost_nite - cost_target)
    selected = df[df['fit_window'] == '40-120'].copy()
    theory_rate = float(selected['theory_lambda_perp'].iloc[0])
    colors = plt.cm.tab10(np.linspace(0, 1, cost_err.shape[0]))
    (fig, axes) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax = axes[0]
    log_cost_err = np.log10(cost_err + EPS)
    plot_mask = time <= 120.0
    for run in range(1, cost_err.shape[0] + 1):
        ax.plot(time[plot_mask], log_cost_err[run - 1, plot_mask], color=colors[run - 1], label=f'run {run}')
    (box_t0, box_t1) = (76.0, 116.0)
    box_y0 = np.log10(0.17)
    t_guide = np.linspace(box_t0, box_t1, 100)
    y_guide = box_y0 - theory_rate * (t_guide - box_t0) / np.log(10.0)
    ax.plot(t_guide, y_guide, 'k--', linewidth=1.8, zorder=5)
    y_top = box_y0 + 0.18
    y_bottom = y_guide[-1] - 0.18
    rect = patches.Rectangle((box_t0 - 2.4, y_bottom), box_t1 - box_t0 + 4.8, y_top - y_bottom, linewidth=0.9, edgecolor='black', facecolor='white', alpha=0.82, zorder=4)
    ax.add_patch(rect)
    ax.plot(t_guide, y_guide, 'k--', linewidth=1.8, zorder=6)
    ax.text(box_t0 + 2.0, y_bottom + 0.04, 'Decay rate\n' + f'$\\lambda_*={theory_rate:.5f}$', fontsize=7.5, va='bottom', zorder=7)
    ax.set_xlabel('Time')
    ax.set_ylabel('$\\log_{10}|C(t)-C^*|$')
    ax.set_title('NITE cost-error curves')
    ax.legend(fontsize=7, ncol=2, loc='lower left')
    panel_label(ax, '(a)')
    ax = axes[1]
    x = np.arange(1, len(selected) + 1)
    ax.plot(x, selected['empirical_rate_from_ln_cost_error'], 'o-', color='tab:blue', linewidth=1.8, markersize=4.5, label='empirical rate')
    ax.axhline(theory_rate, color='tab:orange', linewidth=2.0, label='$\\lambda_*$')
    ax.set_xticks(x)
    ax.set_xlabel('Run')
    ax.set_ylabel('Rate')
    ax.set_title('Rate comparison, fit window 40-120')
    ymax = 1.12 * max(theory_rate, float(selected['empirical_rate_from_ln_cost_error'].max()))
    ax.set_ylim(0.0, ymax)
    ax.legend()
    panel_label(ax, '(b)')
    fig.tight_layout()
    fig.savefig(OUT_PDF)
    plt.close(fig)
    print(f'Wrote {OUT_PDF}')
if __name__ == '__main__':
    main()
