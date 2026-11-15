import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from nite_common import NITE_TIME_SCALE, ROOT, resolve_result_directory

def draw_h2(directories, output, load_array, save_figure):
    import os
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    save_dir = str(directories['h2'])
    fig_dir = str(output)
    os.makedirs(fig_dir, exist_ok=True)
    mpl.rcParams.update({'figure.figsize': (6.0, 4.2), 'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'legend.fontsize': 11, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.linewidth': 1.0, 'lines.linewidth': 2.0, 'lines.markersize': 5.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.minor.width': 0.8, 'ytick.minor.width': 0.8, 'xtick.major.size': 5, 'ytick.major.size': 5, 'xtick.minor.size': 3, 'ytick.minor.size': 3, 'legend.frameon': False, 'axes.grid': False, 'mathtext.fontset': 'cm', 'font.family': 'serif'})
    time = load_array(os.path.join(save_dir, 'time.npy'))
    err0_nite_all = load_array(os.path.join(save_dir, 'energy0_error_nite_all.npy'))
    err1_nite_all = load_array(os.path.join(save_dir, 'energy1_error_nite_all.npy'))
    err0_gd_all = load_array(os.path.join(save_dir, 'energy0_error_gd_all.npy'))
    err1_gd_all = load_array(os.path.join(save_dir, 'energy1_error_gd_all.npy'))
    eps = 1e-14
    log_err0_nite = np.mean(np.log10(err0_nite_all + eps), axis=0)
    log_err1_nite = np.mean(np.log10(err1_nite_all + eps), axis=0)
    log_err0_gd = np.mean(np.log10(err0_gd_all + eps), axis=0)
    log_err1_gd = np.mean(np.log10(err1_gd_all + eps), axis=0)

    def beautify_axis(ax):
        ax.minorticks_on()
        ax.tick_params(direction='in', which='both', top=True, right=True)
        ax.set_axisbelow(True)
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3)
        ax.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.15)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
    fig, ax = plt.subplots()
    ax.plot(time, log_err0_nite, label='NITE', linestyle='-')
    ax.plot(time, log_err0_gd, label='GD', linestyle='--')
    ax.text(-0.08, 1.03, '(a)', transform=ax.transAxes, ha='left', va='bottom', fontsize=13)
    ax.set_xlabel('Time')
    ax.set_ylabel('$\\log_{10}|E(\\phi_0)-E_0|$')
    ax.legend(loc='best')
    beautify_axis(ax)
    fig.tight_layout()
    save_figure(fig, os.path.join(fig_dir, 'energy0_error_log.pdf'))
    plt.close('all')
    fig, ax = plt.subplots()
    ax.plot(time, log_err1_nite, label='NITE', linestyle='-')
    ax.plot(time, log_err1_gd, label='GD', linestyle='--')
    ax.text(-0.08, 1.03, '(b)', transform=ax.transAxes, ha='left', va='bottom', fontsize=13)
    ax.set_xlabel('Time')
    ax.set_ylabel('$\\log_{10}|E(\\phi_1)-E_1|$')
    ax.legend(loc='best')
    beautify_axis(ax)
    fig.tight_layout()
    save_figure(fig, os.path.join(fig_dir, 'energy1_error_log.pdf'))
    plt.close('all')
    print('Saved figures to:', fig_dir)

def draw_h3(directories, output, load_array, save_figure):
    import os
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    save_dir = str(directories['h3'])
    time = load_array(os.path.join(save_dir, 'time.npy'))
    err_nite_all = load_array(os.path.join(save_dir, 'variance_nite_all.npy'))
    err_gd_all = load_array(os.path.join(save_dir, 'variance_gd_all.npy'))
    eps = 1e-14
    log_err_nite_mean = np.mean(np.log10(err_nite_all + eps), axis=0)
    log_err_gd_mean = np.mean(np.log10(err_gd_all + eps), axis=0)
    mpl.rcParams.update({'figure.figsize': (6.0, 4.2), 'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'legend.fontsize': 11, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.linewidth': 1.0, 'lines.linewidth': 2.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.minor.width': 0.8, 'ytick.minor.width': 0.8, 'xtick.major.size': 5, 'ytick.major.size': 5, 'xtick.minor.size': 3, 'ytick.minor.size': 3, 'legend.frameon': False, 'mathtext.fontset': 'cm', 'font.family': 'serif'})

    def beautify_axis(ax):
        ax.minorticks_on()
        ax.tick_params(direction='in', which='both', top=True, right=True)
        ax.set_axisbelow(True)
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3)
        ax.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.15)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
    fig, ax = plt.subplots()
    ax.plot(time, log_err_nite_mean, label='NITE', linestyle='-')
    ax.plot(time, log_err_gd_mean, label='GD', linestyle='--')
    ax.set_xlabel('Time')
    ax.set_ylabel('$\\log_{10}\\mathrm{Var}(H)$')
    ax.legend(loc='best')
    beautify_axis(ax)
    fig.tight_layout()
    pdf_path = os.path.join(str(output), 'variance_log.pdf')
    save_figure(fig, pdf_path)
    plt.close('all')
    print('Saved:', pdf_path)

def draw_sensing(directories, output, load_array, save_figure):
    import os
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    save_dir = str(directories['sensing'])
    fig_dir = str(output)
    os.makedirs(fig_dir, exist_ok=True)
    time = load_array(os.path.join(save_dir, 'time.npy'))
    qfi_gd_all = load_array(os.path.join(save_dir, 'qfi_gd_all.npy'))
    qfi_qng_all = load_array(os.path.join(save_dir, 'qfi_qng_all.npy'))
    qfi_target = 16.0
    eps = 1e-14
    log_err_gd_mean = np.mean(np.log10(np.abs(qfi_target - qfi_gd_all) + eps), axis=0)
    log_err_qng_mean = np.mean(np.log10(np.abs(qfi_target - qfi_qng_all) + eps), axis=0)
    mpl.rcParams.update({'figure.figsize': (6.0, 4.2), 'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'legend.fontsize': 11, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.linewidth': 1.0, 'lines.linewidth': 2.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.minor.width': 0.8, 'ytick.minor.width': 0.8, 'xtick.major.size': 5, 'ytick.major.size': 5, 'xtick.minor.size': 3, 'ytick.minor.size': 3, 'legend.frameon': False, 'mathtext.fontset': 'cm', 'font.family': 'serif'})

    def beautify_axis(ax):
        ax.minorticks_on()
        ax.tick_params(direction='in', which='both', top=True, right=True)
        ax.set_axisbelow(True)
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3)
        ax.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.15)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
    fig, ax = plt.subplots()
    ax.plot(time, log_err_qng_mean, label='NITE', linestyle='-')
    ax.plot(time, log_err_gd_mean, label='GD', linestyle='--')
    ax.set_xlabel('Time')
    ax.set_ylabel('$\\log_{10}\\!\\left(16 - F_Q\\!\\left[|\\phi_\\alpha\\rangle\\right]\\right)$')
    ax.legend(loc='best')
    beautify_axis(ax)
    fig.tight_layout()
    pdf_path = os.path.join(fig_dir, 'qfi_error_log.pdf')
    save_figure(fig, pdf_path)
    plt.close('all')
    print('Saved:', pdf_path)

def draw_combined(directories, output, load_array, save_figure):
    import os
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    variance_dir = str(directories['h3'])
    qfi_dir = str(directories['sensing'])
    fig_dir = str(output)
    os.makedirs(fig_dir, exist_ok=True)
    mpl.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03, 'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13, 'legend.fontsize': 11, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.linewidth': 1.0, 'lines.linewidth': 2.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.minor.width': 0.8, 'ytick.minor.width': 0.8, 'xtick.major.size': 5, 'ytick.major.size': 5, 'xtick.minor.size': 3, 'ytick.minor.size': 3, 'legend.frameon': False, 'axes.grid': False, 'mathtext.fontset': 'cm', 'font.family': 'serif'})

    def beautify_axis(ax):
        ax.minorticks_on()
        ax.tick_params(direction='in', which='both', top=True, right=True)
        ax.set_axisbelow(True)
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.3)
        ax.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.15)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)

    def add_panel_label(ax, label):
        ax.text(-0.08, 1.03, f'({label})', transform=ax.transAxes, ha='left', va='bottom', fontsize=13, clip_on=False)
    time_variance = load_array(os.path.join(variance_dir, 'time.npy'))
    variance_nite_all = load_array(os.path.join(variance_dir, 'variance_nite_all.npy'))
    variance_gd_all = load_array(os.path.join(variance_dir, 'variance_gd_all.npy'))
    time_qfi = load_array(os.path.join(qfi_dir, 'time.npy'))
    qfi_gd_all = load_array(os.path.join(qfi_dir, 'qfi_gd_all.npy'))
    qfi_qng_all = load_array(os.path.join(qfi_dir, 'qfi_qng_all.npy'))
    eps = 1e-14
    log_variance_nite = np.mean(np.log10(variance_nite_all + eps), axis=0)
    log_variance_gd = np.mean(np.log10(variance_gd_all + eps), axis=0)
    qfi_target = 16.0
    log_qfi_error_qng = np.mean(np.log10(np.abs(qfi_target - qfi_qng_all) + eps), axis=0)
    log_qfi_error_gd = np.mean(np.log10(np.abs(qfi_target - qfi_gd_all) + eps), axis=0)
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12.0, 4.2))
    ax_a, ax_b = axes
    ax_a.plot(time_variance, log_variance_nite, label='NITE', linestyle='-')
    ax_a.plot(time_variance, log_variance_gd, label='GD', linestyle='--')
    ax_a.set_xlabel('Time')
    ax_a.set_ylabel('$\\log_{10}\\mathrm{Var}(H)$')
    ax_a.legend(loc='best')
    beautify_axis(ax_a)
    add_panel_label(ax_a, 'a')
    ax_b.plot(time_qfi, log_qfi_error_qng, label='NITE', linestyle='-')
    ax_b.plot(time_qfi, log_qfi_error_gd, label='GD', linestyle='--')
    ax_b.set_xlabel('Time')
    ax_b.set_ylabel('$\\log_{10}\\!\\left|16-F_Q\\!\\left[|\\phi_\\alpha\\rangle\\right]\\right|$')
    ax_b.legend(loc='best')
    beautify_axis(ax_b)
    add_panel_label(ax_b, 'b')
    fig.tight_layout(w_pad=2.5)
    pdf_path = os.path.join(fig_dir, 'variance_qfi_error_log_ab.pdf')
    save_figure(fig, pdf_path)
    plt.close('all')
    print('Saved:', pdf_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--h2', type=Path)
    parser.add_argument('--h3', type=Path)
    parser.add_argument('--sensing', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'figures')
    args = parser.parse_args()
    directories = {'h2': resolve_result_directory(args.h2, 'results_h2_exponential_repeats*_T*', ('nite.npz', 'gd.npz'), 'python h2_exponential.py --time 120 --samples 401'), 'h3': resolve_result_directory(args.h3, 'results_h3_exponential_repeats*_T*', ('nite.npz', 'gd.npz'), 'python h3_exponential.py'), 'sensing': resolve_result_directory(args.sensing, 'results_sensing_exponential_repeats*_T*', ('nite.npz', 'gd.npz'), 'python sensing_exponential.py')}
    arrays = {}
    for model, directory in directories.items():
        arrays[model] = {}
        for method in ('nite', 'gd'):
            with np.load(directory / f'{method}.npz') as archive:
                arrays[model][method] = {key: archive[key] for key in archive.files}
        np.testing.assert_array_equal(arrays[model]['nite']['time'], arrays[model]['gd']['time'])
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    def load_array(path):
        path = Path(path)
        model = next((model for model, directory in directories.items() if path.parent == directory), None)
        if model is None:
            raise ValueError(f'Unexpected input location: {path}')
        if path.name == 'time.npy':
            return NITE_TIME_SCALE * arrays[model]['nite']['time']
        for suffix, method in (('_nite_all.npy', 'nite'), ('_qng_all.npy', 'nite'), ('_gd_all.npy', 'gd')):
            if path.name.endswith(suffix):
                return arrays[model][method][path.name[:-len(suffix)]]
        raise ValueError(f'Unexpected input array: {path.name}')
    expected = {'energy0_error_log': [('h2', 'energy0_error')], 'energy1_error_log': [('h2', 'energy1_error')], 'variance_log': [('h3', 'variance')], 'qfi_error_log': [('sensing', 'qfi')], 'variance_qfi_error_log_ab': [('h3', 'variance'), ('sensing', 'qfi')]}
    exports = []

    def save_figure(fig, path, *positional, **keywords):
        path = Path(path)
        panels = []
        for ax, (model, key) in zip(fig.axes, expected[path.stem]):
            if len(ax.lines) != 2:
                raise ValueError(f'Unexpected curve count in {path.name}')
            for line, method in zip(ax.lines, ('nite', 'gd')):
                values = arrays[model][method][key]
                if key == 'qfi':
                    values = abs(16.0 - values)
                np.testing.assert_array_equal(line.get_xdata(), NITE_TIME_SCALE * arrays[model][method]['time'])
                np.testing.assert_array_equal(line.get_ydata(), np.mean(np.log10(values + 1e-14), axis=0))
            panels.append(dict(model=model, observable=key, final_NITE_log_mean=float(ax.lines[0].get_ydata()[-1]), final_GD_log_mean=float(ax.lines[1].get_ydata()[-1])))
        if path.stem in ('energy0_error_log', 'energy1_error_log'):
            fig.axes[0].set_xticks(np.arange(0, 241, 40))
        fig.savefig(path, *positional, **keywords)
        fig.savefig(path.with_suffix('.png'), *positional, **keywords)
        exports.append(dict(pdf=path.name, png=path.with_suffix('.png').name, panels=panels))
    mpl.rcdefaults()
    try:
        for draw in (draw_h2, draw_h3, draw_sensing, draw_combined):
            draw(directories, output, load_array, save_figure)
    finally:
        plt.close('all')
    manifest = dict(data_directories={model: str(directory) for model, directory in directories.items()}, data_times={model: float(NITE_TIME_SCALE * arrays[model]['nite']['time'][-1]) for model in directories}, raw_data_times={model: float(arrays[model]['nite']['time'][-1]) for model in directories}, time_scale=NITE_TIME_SCALE, log_statistics='mean(log10(error + 1e-14)) over runs; sensing error abs(16-QFI)', exports=exports)
    (output / 'plot_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'OUTPUT: {output}', flush=True)
if __name__ == '__main__':
    main()
