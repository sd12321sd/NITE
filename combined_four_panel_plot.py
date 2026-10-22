from pathlib import Path
import argparse
ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--h2', type=Path, default=ROOT / 'results_h2_efficientsu2_penalty_ground_first_excited')
parser.add_argument('--h3', type=Path, default=ROOT / 'results_h3p_efficientsu2_repeat10')
parser.add_argument('--sensing', type=Path, default=ROOT / 'results_collective_magnetic_sensing_efficientsu2_gd_vs_qng')
parser.add_argument('--output', type=Path, default=ROOT / 'figures')
args = parser.parse_args()
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
h2_dir = args.h2
h3_dir = args.h3
qfi_dir = args.sensing
fig_dir = args.output
os.makedirs(fig_dir, exist_ok=True)
mpl.rcParams.update({'figure.figsize': (11.5, 8.0), 'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'legend.fontsize': 10, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.linewidth': 1.0, 'lines.linewidth': 2.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.minor.width': 0.8, 'ytick.minor.width': 0.8, 'xtick.major.size': 5, 'ytick.major.size': 5, 'xtick.minor.size': 3, 'ytick.minor.size': 3, 'legend.frameon': False, 'mathtext.fontset': 'cm', 'font.family': 'serif'})

def beautify_axis(ax):
    ax.minorticks_on()
    ax.tick_params(direction='in', which='both', top=True, right=True)
    ax.set_axisbelow(True)
    ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.15)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

def mean_std(arr):
    return (np.mean(arr, axis=0), np.std(arr, axis=0))

def plot_mean_std(ax, x, mean, std, label, linestyle='-', clip_lower=False):
    lower = mean - std
    if clip_lower:
        lower = np.maximum(lower, 0.0)
    upper = mean + std
    (line,) = ax.plot(x, mean, label=label, linestyle=linestyle)
    ax.fill_between(x, lower, upper, color=line.get_color(), alpha=0.2)
    return line

def panel_label(ax, label):
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, ha='left', va='bottom', fontsize=12, clip_on=False)
time_h2 = np.load(os.path.join(h2_dir, 'iterations.npy'))
energy0_nite_all = np.load(os.path.join(h2_dir, 'energy0_nite_all.npy'))
energy1_nite_all = np.load(os.path.join(h2_dir, 'energy1_nite_all.npy'))
energy0_gd_all = np.load(os.path.join(h2_dir, 'energy0_gd_all.npy'))
energy1_gd_all = np.load(os.path.join(h2_dir, 'energy1_gd_all.npy'))
h2_eigs = np.load(os.path.join(h2_dir, 'h2_eigenvalues.npy'))
E0_exact = h2_eigs[0]
E1_exact = h2_eigs[1]
(energy0_nite_mean, energy0_nite_std) = mean_std(energy0_nite_all)
(energy1_nite_mean, energy1_nite_std) = mean_std(energy1_nite_all)
(energy0_gd_mean, energy0_gd_std) = mean_std(energy0_gd_all)
(energy1_gd_mean, energy1_gd_std) = mean_std(energy1_gd_all)
time_h3 = np.load(os.path.join(h3_dir, 'iterations.npy'))
var_nite_all = np.load(os.path.join(h3_dir, 'variance_nite_all.npy'))
var_gd_all = np.load(os.path.join(h3_dir, 'variance_gd_all.npy'))
(var_nite_mean, var_nite_std) = mean_std(var_nite_all)
(var_gd_mean, var_gd_std) = mean_std(var_gd_all)
iters_qfi = np.load(os.path.join(qfi_dir, 'iterations.npy'))
qfi_gd_all = np.load(os.path.join(qfi_dir, 'qfi_gd_all.npy'))
qfi_qng_all = np.load(os.path.join(qfi_dir, 'qfi_qng_all.npy'))
(qfi_gd_mean, qfi_gd_std) = mean_std(qfi_gd_all)
(qfi_qng_mean, qfi_qng_std) = mean_std(qfi_qng_all)
qfi_target = 16.0
(fig, axes) = plt.subplots(2, 2)
(ax_a, ax_b, ax_c, ax_d) = axes.ravel()
plot_mean_std(ax_a, time_h3, var_nite_mean, var_nite_std, 'NITE', clip_lower=True)
plot_mean_std(ax_a, time_h3, var_gd_mean, var_gd_std, 'GD', linestyle='--', clip_lower=True)
ax_a.set_xlabel('Iteration')
ax_a.set_ylabel('$\\mathrm{Var}(H)$')
ax_a.legend(loc='best')
panel_label(ax_a, '(a)')
beautify_axis(ax_a)
plot_mean_std(ax_b, iters_qfi, qfi_qng_mean, qfi_qng_std, 'NITE', clip_lower=True)
plot_mean_std(ax_b, iters_qfi, qfi_gd_mean, qfi_gd_std, 'GD', linestyle='--', clip_lower=True)
ax_b.axhline(qfi_target, color='r', linestyle='-.', linewidth=1.2, label='QFI Upper Bound')
ax_b.set_xlabel('Iteration')
ax_b.set_ylabel('$F_Q\\!\\left[|\\phi_\\alpha\\rangle\\right]$')
ax_b.legend(loc='best')
panel_label(ax_b, '(b)')
beautify_axis(ax_b)
plot_mean_std(ax_c, time_h2, energy0_nite_mean, energy0_nite_std, 'NITE')
plot_mean_std(ax_c, time_h2, energy0_gd_mean, energy0_gd_std, 'GD', linestyle='--')
ax_c.axhline(E0_exact, color='r', linestyle='-.', linewidth=1.2, label='Exact $E_0$')
ax_c.set_xlabel('Iteration')
ax_c.set_ylabel('$E(\\phi_0)$')
ax_c.legend(loc='best')
panel_label(ax_c, '(c)')
beautify_axis(ax_c)
plot_mean_std(ax_d, time_h2, energy1_nite_mean, energy1_nite_std, 'NITE')
plot_mean_std(ax_d, time_h2, energy1_gd_mean, energy1_gd_std, 'GD', linestyle='--')
ax_d.axhline(E1_exact, color='r', linestyle='-.', linewidth=1.2, label='Exact $E_1$')
ax_d.set_xlabel('Iteration')
ax_d.set_ylabel('$E(\\phi_1)$')
ax_d.legend(loc='best')
panel_label(ax_d, '(d)')
beautify_axis(ax_d)
fig.tight_layout(w_pad=2.0, h_pad=2.0)
pdf_path = os.path.join(fig_dir, 'combined_picture.pdf')
fig.savefig(pdf_path)
plt.close(fig)
print('Saved:', pdf_path)
