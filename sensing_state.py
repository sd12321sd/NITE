from nite_common import ROOT, load_circuit_dataset
import os
import numpy as onp
import pandas as pd
import matplotlib.pyplot as plt
import pennylane as qml
from pennylane import numpy as np
n_qubits = 4
n_layers = 2
dev = qml.device('default.qubit', wires=n_qubits)
print('Number of qubits =', n_qubits)
print('Ansatz layers =', n_layers)
qfi_target = float(n_qubits ** 2)
save_dir = ROOT / 'results_collective_magnetic_sensing_efficientsu2_gd_vs_qng'
os.makedirs(save_dir, exist_ok=True)

def probe_state(params):
    for l in range(n_layers):
        for i in range(n_qubits):
            qml.RY(params[l, i], wires=i)
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[2, 3])
coeffs = [0.5] * n_qubits
ops = [qml.PauliZ(i) for i in range(n_qubits)]
H = qml.Hamiltonian(coeffs, ops)
H2 = n_qubits / 4.0 * qml.Identity(0) + 0.5 * qml.PauliZ(0) @ qml.PauliZ(1) + 0.5 * qml.PauliZ(0) @ qml.PauliZ(2) + 0.5 * qml.PauliZ(0) @ qml.PauliZ(3) + 0.5 * qml.PauliZ(1) @ qml.PauliZ(2) + 0.5 * qml.PauliZ(1) @ qml.PauliZ(3) + 0.5 * qml.PauliZ(2) @ qml.PauliZ(3)

@qml.qnode(dev, interface='autograd')
def expval_H(params):
    probe_state(params)
    return qml.expval(H)

@qml.qnode(dev, interface='autograd')
def expval_H2(params):
    probe_state(params)
    return qml.expval(H2)

@qml.qnode(dev, interface='autograd')
def state_qnode(params):
    probe_state(params)
    return qml.state()

def qfi(params):
    mean_H = expval_H(params)
    mean_H2 = expval_H2(params)
    var_H = mean_H2 - mean_H ** 2
    return 4.0 * var_H

def cost_fn(params):
    return -qfi(params)

@qml.qnode(dev, interface='autograd')
def metric_qnode(params):
    probe_state(params)
    return qml.expval(qml.PauliZ(0))
metric_tensor_fn = qml.metric_tensor(metric_qnode, approx='block-diag')

def ghz_state(n):
    psi = onp.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0 / onp.sqrt(2.0)
    psi[-1] = 1.0 / onp.sqrt(2.0)
    return psi
GHZ = ghz_state(n_qubits)

def overlap_with_ghz(psi):
    return float(abs(onp.vdot(GHZ, psi)) ** 2)

def ghz_relative_phase(psi, tol=1e-10):
    a = psi[0]
    b = psi[-1]
    if abs(a) < tol or abs(b) < tol:
        return onp.nan
    return float(onp.angle(b / a))

def diagnostics(params):
    fq = float(qfi(params))
    mean_H = float(expval_H(params))
    mean_H2 = float(expval_H2(params))
    psi = onp.array(state_qnode(params), dtype=complex)
    ov_ghz = overlap_with_ghz(psi)
    phase_ghz = ghz_relative_phase(psi)
    return (fq, mean_H, mean_H2, psi, ov_ghz, phase_ghz)

def run_gd(params_init, steps=100, lr=0.05, verbose=False):
    params = np.array(params_init, requires_grad=True)
    qfi_hist = []
    meanH_hist = []
    meanH2_hist = []
    ghz_overlap_hist = []
    ghz_phase_hist = []
    param_hist = []
    if verbose:
        print('\nStart GD\n')
    (fq, mean_H, mean_H2, psi, ov_ghz, phase_ghz) = diagnostics(params)
    qfi_hist.append(fq)
    meanH_hist.append(mean_H)
    meanH2_hist.append(mean_H2)
    ghz_overlap_hist.append(ov_ghz)
    ghz_phase_hist.append(phase_ghz)
    param_hist.append(onp.array(params, dtype=float))
    if verbose:
        print(f'GD | iter 0 | F_Q={fq:.10f} | GHZ overlap^2={ov_ghz:.10f}')
    grad_fn = qml.grad(cost_fn)
    for i in range(1, steps + 1):
        g = grad_fn(params)
        params = np.array(params - lr * g, requires_grad=True)
        (fq, mean_H, mean_H2, psi, ov_ghz, phase_ghz) = diagnostics(params)
        qfi_hist.append(fq)
        meanH_hist.append(mean_H)
        meanH2_hist.append(mean_H2)
        ghz_overlap_hist.append(ov_ghz)
        ghz_phase_hist.append(phase_ghz)
        param_hist.append(onp.array(params, dtype=float))
        if verbose and (i % 10 == 0 or i == steps):
            print(f'GD | iter {i} | F_Q={fq:.10f} | GHZ overlap^2={ov_ghz:.10f}')
    final_psi = onp.array(state_qnode(params), dtype=complex)
    return (params, final_psi, onp.array(qfi_hist), onp.array(meanH_hist), onp.array(meanH2_hist), onp.array(ghz_overlap_hist), onp.array(ghz_phase_hist), onp.array(param_hist))

def run_qng(params_init, steps=100, lr=0.05, lam=0.001, verbose=False):
    params = np.array(params_init, requires_grad=True)
    qfi_hist = []
    meanH_hist = []
    meanH2_hist = []
    ghz_overlap_hist = []
    ghz_phase_hist = []
    param_hist = []
    if verbose:
        print('\nStart QNGD\n')
    (fq, mean_H, mean_H2, psi, ov_ghz, phase_ghz) = diagnostics(params)
    qfi_hist.append(fq)
    meanH_hist.append(mean_H)
    meanH2_hist.append(mean_H2)
    ghz_overlap_hist.append(ov_ghz)
    ghz_phase_hist.append(phase_ghz)
    param_hist.append(onp.array(params, dtype=float))
    if verbose:
        print(f'QNGD | iter 0 | F_Q={fq:.10f} | GHZ overlap^2={ov_ghz:.10f}')
    grad_fn = qml.grad(cost_fn)
    for i in range(1, steps + 1):
        g = grad_fn(params)
        g = onp.array(g, dtype=float)
        G = onp.array(metric_tensor_fn(params), dtype=float)
        num_params = params.size
        G = G.reshape(num_params, num_params)
        G = G + lam * onp.eye(num_params)
        g_vec = g.reshape(-1)
        try:
            delta = onp.linalg.solve(G, g_vec)
        except onp.linalg.LinAlgError:
            if verbose:
                print(f'[warn] singular metric at iter {i}, fallback to pinv')
            delta = onp.linalg.pinv(G) @ g_vec
        new_params = onp.array(params, dtype=float).reshape(-1) - lr * delta
        params = np.array(new_params.reshape(params.shape), requires_grad=True)
        (fq, mean_H, mean_H2, psi, ov_ghz, phase_ghz) = diagnostics(params)
        qfi_hist.append(fq)
        meanH_hist.append(mean_H)
        meanH2_hist.append(mean_H2)
        ghz_overlap_hist.append(ov_ghz)
        ghz_phase_hist.append(phase_ghz)
        param_hist.append(onp.array(params, dtype=float))
        if verbose and (i % 10 == 0 or i == steps):
            print(f'QNGD | iter {i} | F_Q={fq:.10f} | GHZ overlap^2={ov_ghz:.10f}')
    final_psi = onp.array(state_qnode(params), dtype=complex)
    return (params, final_psi, onp.array(qfi_hist), onp.array(meanH_hist), onp.array(meanH2_hist), onp.array(ghz_overlap_hist), onp.array(ghz_phase_hist), onp.array(param_hist))
n_repeats = 10
base_seed = 12345
steps = 100
lr_gd = 0.005
lr_qng = 0.005
lam_qng = 0.001
qfi_gd_all = []
qfi_qng_all = []
meanH_gd_all = []
meanH_qng_all = []
meanH2_gd_all = []
meanH2_qng_all = []
ghz_overlap_gd_all = []
ghz_overlap_qng_all = []
ghz_phase_gd_all = []
ghz_phase_qng_all = []
params_gd_all = []
params_qng_all = []
final_qfi_gd = []
final_qfi_qng = []
final_states_gd = []
final_states_qng = []
final_ghz_overlap_gd = []
final_ghz_overlap_qng = []
final_ghz_phase_gd = []
final_ghz_phase_qng = []
for run in range(n_repeats):
    rng = onp.random.default_rng(base_seed + run)
    params_init = np.array(rng.uniform(-0.3, 0.3, size=(n_layers, n_qubits)), requires_grad=True)
    print(f'\n================ Run {run + 1}/{n_repeats} ================')
    (params_gd, final_psi_gd, qfi_gd, meanH_gd, meanH2_gd, ghz_ov_gd, ghz_phase_gd, phist_gd) = run_gd(params_init, steps=steps, lr=lr_gd, verbose=False)
    (params_qng, final_psi_qng, qfi_qng, meanH_qng, meanH2_qng, ghz_ov_qng, ghz_phase_qng, phist_qng) = run_qng(params_init, steps=steps, lr=lr_qng, lam=lam_qng, verbose=False)
    qfi_gd_all.append(qfi_gd)
    qfi_qng_all.append(qfi_qng)
    meanH_gd_all.append(meanH_gd)
    meanH_qng_all.append(meanH_qng)
    meanH2_gd_all.append(meanH2_gd)
    meanH2_qng_all.append(meanH2_qng)
    ghz_overlap_gd_all.append(ghz_ov_gd)
    ghz_overlap_qng_all.append(ghz_ov_qng)
    ghz_phase_gd_all.append(ghz_phase_gd)
    ghz_phase_qng_all.append(ghz_phase_qng)
    params_gd_all.append(phist_gd)
    params_qng_all.append(phist_qng)
    final_qfi_gd.append(qfi_gd[-1])
    final_qfi_qng.append(qfi_qng[-1])
    final_states_gd.append(final_psi_gd)
    final_states_qng.append(final_psi_qng)
    final_ghz_overlap_gd.append(ghz_ov_gd[-1])
    final_ghz_overlap_qng.append(ghz_ov_qng[-1])
    final_ghz_phase_gd.append(ghz_phase_gd[-1])
    final_ghz_phase_qng.append(ghz_phase_qng[-1])
    print(f'GD   | final F_Q = {qfi_gd[-1]:.10f} | final GHZ overlap^2 = {ghz_ov_gd[-1]:.10f}')
    print(f'QNGD | final F_Q = {qfi_qng[-1]:.10f} | final GHZ overlap^2 = {ghz_ov_qng[-1]:.10f}')
qfi_gd_all = onp.array(qfi_gd_all)
qfi_qng_all = onp.array(qfi_qng_all)
meanH_gd_all = onp.array(meanH_gd_all)
meanH_qng_all = onp.array(meanH_qng_all)
meanH2_gd_all = onp.array(meanH2_gd_all)
meanH2_qng_all = onp.array(meanH2_qng_all)
ghz_overlap_gd_all = onp.array(ghz_overlap_gd_all)
ghz_overlap_qng_all = onp.array(ghz_overlap_qng_all)
ghz_phase_gd_all = onp.array(ghz_phase_gd_all)
ghz_phase_qng_all = onp.array(ghz_phase_qng_all)
params_gd_all = onp.array(params_gd_all)
params_qng_all = onp.array(params_qng_all)
final_qfi_gd = onp.array(final_qfi_gd)
final_qfi_qng = onp.array(final_qfi_qng)
final_states_gd = onp.array(final_states_gd)
final_states_qng = onp.array(final_states_qng)
final_ghz_overlap_gd = onp.array(final_ghz_overlap_gd)
final_ghz_overlap_qng = onp.array(final_ghz_overlap_qng)
final_ghz_phase_gd = onp.array(final_ghz_phase_gd)
final_ghz_phase_qng = onp.array(final_ghz_phase_qng)

def mean_std(x):
    return (onp.mean(x, axis=0), onp.std(x, axis=0))
iters = onp.arange(steps + 1)
eps = 1e-12
(qfi_gd_mean, qfi_gd_std) = mean_std(qfi_gd_all)
(qfi_qng_mean, qfi_qng_std) = mean_std(qfi_qng_all)
(meanH_gd_mean, meanH_gd_std) = mean_std(meanH_gd_all)
(meanH_qng_mean, meanH_qng_std) = mean_std(meanH_qng_all)
(meanH2_gd_mean, meanH2_gd_std) = mean_std(meanH2_gd_all)
(meanH2_qng_mean, meanH2_qng_std) = mean_std(meanH2_qng_all)
(ghz_overlap_gd_mean, ghz_overlap_gd_std) = mean_std(ghz_overlap_gd_all)
(ghz_overlap_qng_mean, ghz_overlap_qng_std) = mean_std(ghz_overlap_qng_all)
log_qfierr_gd_mean = onp.mean(onp.log10(onp.abs(qfi_target - qfi_gd_all) + eps), axis=0)
log_qfierr_qng_mean = onp.mean(onp.log10(onp.abs(qfi_target - qfi_qng_all) + eps), axis=0)
with open(os.path.join(save_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write(f'Number of qubits: {n_qubits}\n')
    f.write('Sensing model: collective magnetic-field phase sensing\n')
    f.write('Generator: H = (1/2) * sum_i Z_i\n')
    f.write(f'QFI target: {qfi_target}\n')
    f.write(f'Ansatz layers: {n_layers}\n')
    f.write(f'Number of repeats: {n_repeats}\n')
    f.write(f'Random seeds: {list(range(base_seed, base_seed + n_repeats))}\n')
    f.write(f'Steps: {steps}\n')
    f.write(f'GD learning rate: {lr_gd}\n')
    f.write(f'QNG learning rate: {lr_qng}\n')
    f.write(f'QNG lambda: {lam_qng}\n\n')
    f.write('Final F_Q mean/std:\n')
    f.write(f'GD   = {qfi_gd_mean[-1]} / {qfi_gd_std[-1]}\n')
    f.write(f'QNGD = {qfi_qng_mean[-1]} / {qfi_qng_std[-1]}\n\n')
    f.write('Final GHZ overlap^2 mean/std:\n')
    f.write(f'GD   = {onp.mean(final_ghz_overlap_gd)} / {onp.std(final_ghz_overlap_gd)}\n')
    f.write(f'QNGD = {onp.mean(final_ghz_overlap_qng)} / {onp.std(final_ghz_overlap_qng)}\n')
onp.save(os.path.join(save_dir, 'iterations.npy'), iters)
onp.save(os.path.join(save_dir, 'qfi_gd_all.npy'), qfi_gd_all)
onp.save(os.path.join(save_dir, 'qfi_qng_all.npy'), qfi_qng_all)
onp.save(os.path.join(save_dir, 'expH_gd_all.npy'), meanH_gd_all)
onp.save(os.path.join(save_dir, 'expH_qng_all.npy'), meanH_qng_all)
onp.save(os.path.join(save_dir, 'expH2_gd_all.npy'), meanH2_gd_all)
onp.save(os.path.join(save_dir, 'expH2_qng_all.npy'), meanH2_qng_all)
onp.save(os.path.join(save_dir, 'ghz_overlap_gd_all.npy'), ghz_overlap_gd_all)
onp.save(os.path.join(save_dir, 'ghz_overlap_qng_all.npy'), ghz_overlap_qng_all)
onp.save(os.path.join(save_dir, 'ghz_phase_gd_all.npy'), ghz_phase_gd_all)
onp.save(os.path.join(save_dir, 'ghz_phase_qng_all.npy'), ghz_phase_qng_all)
onp.save(os.path.join(save_dir, 'params_gd_all.npy'), params_gd_all)
onp.save(os.path.join(save_dir, 'params_qng_all.npy'), params_qng_all)
onp.save(os.path.join(save_dir, 'final_states_gd.npy'), final_states_gd)
onp.save(os.path.join(save_dir, 'final_states_qng.npy'), final_states_qng)
onp.save(os.path.join(save_dir, 'qfi_gd_mean.npy'), qfi_gd_mean)
onp.save(os.path.join(save_dir, 'qfi_gd_std.npy'), qfi_gd_std)
onp.save(os.path.join(save_dir, 'qfi_qng_mean.npy'), qfi_qng_mean)
onp.save(os.path.join(save_dir, 'qfi_qng_std.npy'), qfi_qng_std)
onp.save(os.path.join(save_dir, 'expH_gd_mean.npy'), meanH_gd_mean)
onp.save(os.path.join(save_dir, 'expH_gd_std.npy'), meanH_gd_std)
onp.save(os.path.join(save_dir, 'expH_qng_mean.npy'), meanH_qng_mean)
onp.save(os.path.join(save_dir, 'expH_qng_std.npy'), meanH_qng_std)
onp.save(os.path.join(save_dir, 'expH2_gd_mean.npy'), meanH2_gd_mean)
onp.save(os.path.join(save_dir, 'expH2_gd_std.npy'), meanH2_gd_std)
onp.save(os.path.join(save_dir, 'expH2_qng_mean.npy'), meanH2_qng_mean)
onp.save(os.path.join(save_dir, 'expH2_qng_std.npy'), meanH2_qng_std)
onp.save(os.path.join(save_dir, 'ghz_overlap_gd_mean.npy'), ghz_overlap_gd_mean)
onp.save(os.path.join(save_dir, 'ghz_overlap_gd_std.npy'), ghz_overlap_gd_std)
onp.save(os.path.join(save_dir, 'ghz_overlap_qng_mean.npy'), ghz_overlap_qng_mean)
onp.save(os.path.join(save_dir, 'ghz_overlap_qng_std.npy'), ghz_overlap_qng_std)
onp.save(os.path.join(save_dir, 'log10_qfi_error_gd_mean.npy'), log_qfierr_gd_mean)
onp.save(os.path.join(save_dir, 'log10_qfi_error_qng_mean.npy'), log_qfierr_qng_mean)
df_hist = pd.DataFrame({'iteration': iters, 'qfi_gd_mean': qfi_gd_mean, 'qfi_gd_std': qfi_gd_std, 'qfi_qng_mean': qfi_qng_mean, 'qfi_qng_std': qfi_qng_std, 'expH_gd_mean': meanH_gd_mean, 'expH_gd_std': meanH_gd_std, 'expH_qng_mean': meanH_qng_mean, 'expH_qng_std': meanH_qng_std, 'expH2_gd_mean': meanH2_gd_mean, 'expH2_gd_std': meanH2_gd_std, 'expH2_qng_mean': meanH2_qng_mean, 'expH2_qng_std': meanH2_qng_std, 'ghz_overlap_gd_mean': ghz_overlap_gd_mean, 'ghz_overlap_gd_std': ghz_overlap_gd_std, 'ghz_overlap_qng_mean': ghz_overlap_qng_mean, 'ghz_overlap_qng_std': ghz_overlap_qng_std, 'log10_qfi_error_gd_mean': log_qfierr_gd_mean, 'log10_qfi_error_qng_mean': log_qfierr_qng_mean})
df_hist.to_csv(os.path.join(save_dir, 'trajectory_mean_std.csv'), index=False)
df_runs = pd.DataFrame({'run': onp.arange(1, n_repeats + 1), 'gd_final_qfi': final_qfi_gd, 'gd_final_ghz_overlap2': final_ghz_overlap_gd, 'gd_final_ghz_phase': final_ghz_phase_gd, 'qng_final_qfi': final_qfi_qng, 'qng_final_ghz_overlap2': final_ghz_overlap_qng, 'qng_final_ghz_phase': final_ghz_phase_qng})
df_runs.to_csv(os.path.join(save_dir, 'run_summary.csv'), index=False)
plt.figure()
plt.plot(iters, qfi_gd_mean, label='GD')
plt.fill_between(iters, qfi_gd_mean - qfi_gd_std, qfi_gd_mean + qfi_gd_std, alpha=0.25)
plt.plot(iters, qfi_qng_mean, label='QNGD')
plt.fill_between(iters, qfi_qng_mean - qfi_qng_std, qfi_qng_mean + qfi_qng_std, alpha=0.25)
plt.axhline(qfi_target, linestyle='--', linewidth=1.0, label='Target $16$')
plt.xlabel('Iteration')
plt.ylabel('$F_Q$')
plt.title('Collective magnetic sensing $F_Q$ (mean $\\pm$ std)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'qfi_linear_mean_std.pdf'))
plt.close()
plt.figure()
plt.plot(iters, log_qfierr_gd_mean, label='GD')
plt.plot(iters, log_qfierr_qng_mean, label='QNGD')
plt.xlabel('Iteration')
plt.ylabel('Mean $\\log_{10}(16-F_Q)$')
plt.title('Collective magnetic sensing $\\log_{10}(16-F_Q)$')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'qfi_error_log_mean.pdf'))
plt.close()
plt.figure()
plt.plot(iters, ghz_overlap_gd_mean, label='GD')
plt.fill_between(iters, ghz_overlap_gd_mean - ghz_overlap_gd_std, ghz_overlap_gd_mean + ghz_overlap_gd_std, alpha=0.25)
plt.plot(iters, ghz_overlap_qng_mean, label='QNGD')
plt.fill_between(iters, ghz_overlap_qng_mean - ghz_overlap_qng_std, ghz_overlap_qng_mean + ghz_overlap_qng_std, alpha=0.25)
plt.xlabel('Iteration')
plt.ylabel('$|\\langle \\mathrm{GHZ}|\\psi\\rangle|^2$')
plt.title('GHZ overlap (mean $\\pm$ std)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'ghz_overlap_mean_std.pdf'))
plt.close()
print('\n================ Summary over runs ================')
print('Final F_Q mean/std:')
print('GD   =', qfi_gd_mean[-1], ', std =', qfi_gd_std[-1])
print('QNGD =', qfi_qng_mean[-1], ', std =', qfi_qng_std[-1])
print('\nFinal GHZ overlap^2 mean/std:')
print('GD   =', onp.mean(final_ghz_overlap_gd), ', std =', onp.std(final_ghz_overlap_gd))
print('QNGD =', onp.mean(final_ghz_overlap_qng), ', std =', onp.std(final_ghz_overlap_qng))
print('\nSaved files:')
print(os.path.join(save_dir, 'iterations.npy'))
print(os.path.join(save_dir, 'qfi_gd_all.npy'))
print(os.path.join(save_dir, 'qfi_qng_all.npy'))
print(os.path.join(save_dir, 'expH_gd_all.npy'))
print(os.path.join(save_dir, 'expH_qng_all.npy'))
print(os.path.join(save_dir, 'expH2_gd_all.npy'))
print(os.path.join(save_dir, 'expH2_qng_all.npy'))
print(os.path.join(save_dir, 'ghz_overlap_gd_all.npy'))
print(os.path.join(save_dir, 'ghz_overlap_qng_all.npy'))
print(os.path.join(save_dir, 'ghz_phase_gd_all.npy'))
print(os.path.join(save_dir, 'ghz_phase_qng_all.npy'))
print(os.path.join(save_dir, 'params_gd_all.npy'))
print(os.path.join(save_dir, 'params_qng_all.npy'))
print(os.path.join(save_dir, 'final_states_gd.npy'))
print(os.path.join(save_dir, 'final_states_qng.npy'))
print(os.path.join(save_dir, 'trajectory_mean_std.csv'))
print(os.path.join(save_dir, 'run_summary.csv'))
print(os.path.join(save_dir, 'summary.txt'))
print(os.path.join(save_dir, 'qfi_linear_mean_std.pdf'))
print(os.path.join(save_dir, 'qfi_error_log_mean.pdf'))
print(os.path.join(save_dir, 'ghz_overlap_mean_std.pdf'))
