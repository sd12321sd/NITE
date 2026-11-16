from nite_common import ROOT, load_circuit_dataset
import os
import numpy as onp
import pandas as pd
import matplotlib.pyplot as plt
import pennylane as qml
from pennylane import numpy as np
[dataset] = [load_circuit_dataset('h3')]
H = dataset.hamiltonian
wires = list(H.wires)
n_qubits = len(wires)
dim = 2 ** n_qubits
print('Number of qubits =', n_qubits)
print('Hilbert space dimension =', dim)
H_mat = onp.array(qml.matrix(H, wire_order=wires), dtype=complex)
H2_mat = H_mat @ H_mat
(eigvals, eigvecs) = onp.linalg.eigh(H_mat)
E0_exact = float(eigvals[0])
print('Number of eigenvalues =', len(eigvals))
print('Ground-state energy =', E0_exact)
n_layers = 8
n_params = n_layers * n_qubits * 2
print('Number of parameters =', n_params)
hf_state = getattr(dataset, 'hf_state', onp.zeros(n_qubits, dtype=int))
hf_state = onp.array(hf_state, dtype=int)
dev = qml.device('default.qubit', wires=n_qubits)

def circuit(theta):
    theta = np.reshape(theta, (n_layers, n_qubits, 2))
    qml.BasisState(hf_state, wires=wires)
    for l in range(n_layers):
        for q in range(n_qubits):
            qml.RY(theta[l, q, 0], wires=wires[q])
            qml.RZ(theta[l, q, 1], wires=wires[q])
        for q in range(n_qubits - 1):
            qml.CNOT(wires=[wires[q], wires[q + 1]])
        if n_qubits > 2:
            qml.CNOT(wires=[wires[-1], wires[0]])

@qml.qnode(dev, interface='autograd')
def state_qnode(theta):
    circuit(theta)
    return qml.state()

def theta_to_state(theta):
    psi = state_qnode(theta)
    norm = np.sqrt(np.real(np.sum(np.conj(psi) * psi)))
    return psi / norm

def energy(theta):
    psi = theta_to_state(theta)
    return np.real(np.sum(np.conj(psi) * (H_mat @ psi)))

def variance(theta):
    psi = theta_to_state(theta)
    e = energy(theta)
    e2 = np.real(np.sum(np.conj(psi) * (H2_mat @ psi)))
    return e2 - e ** 2
grad_fn = qml.grad(variance)

def state_jacobian(theta, eps=1e-06):
    theta_np = onp.array(theta, dtype=float)
    J = onp.zeros((dim, n_params), dtype=complex)
    for k in range(n_params):
        tp = theta_np.copy()
        tm = theta_np.copy()
        tp[k] += eps
        tm[k] -= eps
        J[:, k] = (theta_to_state(tp) - theta_to_state(tm)) / (2 * eps)
    return J

def metric(theta):
    psi = onp.array(theta_to_state(theta), dtype=complex)
    dpsi = state_jacobian(theta)
    G = onp.conj(dpsi).T @ dpsi
    v = onp.conj(dpsi).T @ psi
    G = G - onp.outer(v, onp.conj(v))
    G = onp.real(G)
    return 0.5 * (G + G.T)

def run_gd(theta0, steps=100, lr=0.1, verbose=False):
    theta = np.array(theta0, requires_grad=True)
    (var_hist, ene_hist) = ([], [])
    if verbose:
        print('\nStart GD\n')
    v = float(variance(theta))
    e = float(energy(theta))
    var_hist.append(v)
    ene_hist.append(e)
    if verbose:
        print(f'GD | iter 0 | var={v:.10f} | E={e:.10f}')
    for i in range(1, steps + 1):
        g = grad_fn(theta)
        theta = np.array(theta - lr * g, requires_grad=True)
        v = float(variance(theta))
        e = float(energy(theta))
        var_hist.append(v)
        ene_hist.append(e)
        if verbose and (i % 10 == 0 or i == steps):
            print(f'GD | iter {i} | var={v:.10f} | E={e:.10f}')
    return (theta, onp.array(var_hist), onp.array(ene_hist))

def run_nite(theta0, steps=100, lr=0.1, lam=1e-06, verbose=False):
    theta = np.array(theta0, requires_grad=True)
    (var_hist, ene_hist) = ([], [])
    if verbose:
        print('\nStart NITE\n')
    v = float(variance(theta))
    e = float(energy(theta))
    var_hist.append(v)
    ene_hist.append(e)
    if verbose:
        print(f'NITE | iter 0 | var={v:.10f} | E={e:.10f}')
    for i in range(1, steps + 1):
        g = onp.array(grad_fn(theta), dtype=float)
        G = metric(theta) + lam * onp.eye(n_params)
        try:
            delta = onp.linalg.solve(G, g)
        except onp.linalg.LinAlgError:
            if verbose:
                print(f'[warn] singular metric at iter {i}, fallback to pinv')
            delta = onp.linalg.pinv(G) @ g
        theta = np.array(theta - lr * delta, requires_grad=True)
        v = float(variance(theta))
        e = float(energy(theta))
        var_hist.append(v)
        ene_hist.append(e)
        if verbose and (i % 10 == 0 or i == steps):
            print(f'NITE | iter {i} | var={v:.10f} | E={e:.10f}')
    return (theta, onp.array(var_hist), onp.array(ene_hist))

def identify(theta):
    psi = onp.array(theta_to_state(theta), dtype=complex)
    overlaps = [abs(onp.vdot(eigvecs[:, i], psi)) ** 2 for i in range(dim)]
    return int(onp.argmax(overlaps))

def matched_overlap(theta, idx):
    psi = onp.array(theta_to_state(theta), dtype=complex)
    return abs(onp.vdot(eigvecs[:, idx], psi)) ** 2
n_repeats = 10
base_seed = 21345
steps = 100
lr_gd = 0.1
lr_nite = 0.1
lam_nite = 1e-06
var_gd_all = []
var_nite_all = []
ene_gd_all = []
ene_nite_all = []
err_gd_all = []
err_nite_all = []
final_idx_gd_all = []
final_idx_nite_all = []
final_overlap_gd_all = []
final_overlap_nite_all = []
final_state_gd_all = []
final_state_nite_all = []
for run in range(n_repeats):
    rng = onp.random.default_rng(base_seed + run)
    theta0 = np.array(rng.uniform(-2 * onp.pi, 2 * onp.pi, size=n_params), requires_grad=True)
    print(f'\n================ Run {run + 1}/{n_repeats} ================')
    (theta_gd, var_gd, ene_gd) = run_gd(theta0, steps=steps, lr=lr_gd, verbose=False)
    (theta_nite, var_nite, ene_nite) = run_nite(theta0, steps=steps, lr=lr_nite, lam=lam_nite, verbose=False)
    idx_gd = identify(theta_gd)
    idx_nite = identify(theta_nite)
    E_target_gd = eigvals[idx_gd]
    E_target_nite = eigvals[idx_nite]
    err_gd = onp.abs(ene_gd - E_target_gd)
    err_nite = onp.abs(ene_nite - E_target_nite)
    ov_gd = matched_overlap(theta_gd, idx_gd)
    ov_nite = matched_overlap(theta_nite, idx_nite)
    var_gd_all.append(var_gd)
    var_nite_all.append(var_nite)
    ene_gd_all.append(ene_gd)
    ene_nite_all.append(ene_nite)
    err_gd_all.append(err_gd)
    err_nite_all.append(err_nite)
    final_idx_gd_all.append(idx_gd)
    final_idx_nite_all.append(idx_nite)
    final_overlap_gd_all.append(ov_gd)
    final_overlap_nite_all.append(ov_nite)
    final_state_gd_all.append(onp.array(theta_to_state(theta_gd), dtype=complex))
    final_state_nite_all.append(onp.array(theta_to_state(theta_nite), dtype=complex))
    print(f'GD   | final variance = {var_gd[-1]:.10e} | final energy = {ene_gd[-1]:.10f} | eig idx = {idx_gd}')
    print(f'NITE | final variance = {var_nite[-1]:.10e} | final energy = {ene_nite[-1]:.10f} | eig idx = {idx_nite}')
var_gd_all = onp.array(var_gd_all)
var_nite_all = onp.array(var_nite_all)
ene_gd_all = onp.array(ene_gd_all)
ene_nite_all = onp.array(ene_nite_all)
err_gd_all = onp.array(err_gd_all)
err_nite_all = onp.array(err_nite_all)
final_idx_gd_all = onp.array(final_idx_gd_all)
final_idx_nite_all = onp.array(final_idx_nite_all)
final_overlap_gd_all = onp.array(final_overlap_gd_all)
final_overlap_nite_all = onp.array(final_overlap_nite_all)
final_state_gd_all = onp.array(final_state_gd_all)
final_state_nite_all = onp.array(final_state_nite_all)

def mean_std(x):
    return (onp.mean(x, axis=0), onp.std(x, axis=0))
(var_gd_mean, var_gd_std) = mean_std(var_gd_all)
(var_nite_mean, var_nite_std) = mean_std(var_nite_all)
(ene_gd_mean, ene_gd_std) = mean_std(ene_gd_all)
(ene_nite_mean, ene_nite_std) = mean_std(ene_nite_all)
(err_gd_mean, err_gd_std) = mean_std(err_gd_all)
(err_nite_mean, err_nite_std) = mean_std(err_nite_all)
eps = 1e-12
iters = onp.arange(steps + 1)
log_var_gd_mean = onp.mean(onp.log10(var_gd_all + eps), axis=0)
log_var_nite_mean = onp.mean(onp.log10(var_nite_all + eps), axis=0)
log_err_gd_mean = onp.mean(onp.log10(err_gd_all + eps), axis=0)
log_err_nite_mean = onp.mean(onp.log10(err_nite_all + eps), axis=0)
save_dir = ROOT / 'results_h3p_efficientsu2_repeat10'
os.makedirs(save_dir, exist_ok=True)
onp.save(os.path.join(save_dir, 'h3p_eigenvalues.npy'), eigvals)
onp.save(os.path.join(save_dir, 'h3p_eigenstates.npy'), eigvecs)
onp.savez(os.path.join(save_dir, 'h3p_spectrum.npz'), eigenvalues=eigvals, eigenstates=eigvecs)
onp.savez(os.path.join(save_dir, 'metadata.npz'), n_qubits=n_qubits, dim=dim, n_layers=n_layers, n_params=n_params, E0_exact=E0_exact, n_repeats=n_repeats, base_seed=base_seed, seeds=onp.arange(base_seed, base_seed + n_repeats), steps=steps, lr_gd=lr_gd, lr_nite=lr_nite, lam_nite=lam_nite)
df_spec = pd.DataFrame({'index': onp.arange(len(eigvals)), 'energy': eigvals})
df_spec.to_csv(os.path.join(save_dir, 'h3p_eigenvalues.csv'), index=False)
onp.save(os.path.join(save_dir, 'iterations.npy'), iters)
onp.save(os.path.join(save_dir, 'variance_gd_all.npy'), var_gd_all)
onp.save(os.path.join(save_dir, 'variance_nite_all.npy'), var_nite_all)
onp.save(os.path.join(save_dir, 'energy_gd_all.npy'), ene_gd_all)
onp.save(os.path.join(save_dir, 'energy_nite_all.npy'), ene_nite_all)
onp.save(os.path.join(save_dir, 'energy_error_gd_all.npy'), err_gd_all)
onp.save(os.path.join(save_dir, 'energy_error_nite_all.npy'), err_nite_all)
onp.save(os.path.join(save_dir, 'variance_gd_mean.npy'), var_gd_mean)
onp.save(os.path.join(save_dir, 'variance_gd_std.npy'), var_gd_std)
onp.save(os.path.join(save_dir, 'variance_nite_mean.npy'), var_nite_mean)
onp.save(os.path.join(save_dir, 'variance_nite_std.npy'), var_nite_std)
onp.save(os.path.join(save_dir, 'energy_gd_mean.npy'), ene_gd_mean)
onp.save(os.path.join(save_dir, 'energy_gd_std.npy'), ene_gd_std)
onp.save(os.path.join(save_dir, 'energy_nite_mean.npy'), ene_nite_mean)
onp.save(os.path.join(save_dir, 'energy_nite_std.npy'), ene_nite_std)
onp.save(os.path.join(save_dir, 'energy_error_gd_mean.npy'), err_gd_mean)
onp.save(os.path.join(save_dir, 'energy_error_gd_std.npy'), err_gd_std)
onp.save(os.path.join(save_dir, 'energy_error_nite_mean.npy'), err_nite_mean)
onp.save(os.path.join(save_dir, 'energy_error_nite_std.npy'), err_nite_std)
onp.save(os.path.join(save_dir, 'log10_variance_gd_mean.npy'), log_var_gd_mean)
onp.save(os.path.join(save_dir, 'log10_variance_nite_mean.npy'), log_var_nite_mean)
onp.save(os.path.join(save_dir, 'log10_energy_error_gd_mean.npy'), log_err_gd_mean)
onp.save(os.path.join(save_dir, 'log10_energy_error_nite_mean.npy'), log_err_nite_mean)
onp.save(os.path.join(save_dir, 'final_gd_states.npy'), final_state_gd_all)
onp.save(os.path.join(save_dir, 'final_nite_states.npy'), final_state_nite_all)
onp.save(os.path.join(save_dir, 'final_gd_indices.npy'), final_idx_gd_all)
onp.save(os.path.join(save_dir, 'final_nite_indices.npy'), final_idx_nite_all)
onp.save(os.path.join(save_dir, 'final_gd_overlaps.npy'), final_overlap_gd_all)
onp.save(os.path.join(save_dir, 'final_nite_overlaps.npy'), final_overlap_nite_all)
df_hist = pd.DataFrame({'iteration': iters, 'variance_gd_mean': var_gd_mean, 'variance_gd_std': var_gd_std, 'variance_nite_mean': var_nite_mean, 'variance_nite_std': var_nite_std, 'energy_gd_mean': ene_gd_mean, 'energy_gd_std': ene_gd_std, 'energy_nite_mean': ene_nite_mean, 'energy_nite_std': ene_nite_std, 'energy_error_gd_mean': err_gd_mean, 'energy_error_gd_std': err_gd_std, 'energy_error_nite_mean': err_nite_mean, 'energy_error_nite_std': err_nite_std, 'log10_variance_gd_mean': log_var_gd_mean, 'log10_variance_nite_mean': log_var_nite_mean, 'log10_energy_error_gd_mean': log_err_gd_mean, 'log10_energy_error_nite_mean': log_err_nite_mean})
df_hist.to_csv(os.path.join(save_dir, 'trajectory_mean_std.csv'), index=False)
df_runs = pd.DataFrame({'run': onp.arange(1, n_repeats + 1), 'gd_matched_eigenstate_index': final_idx_gd_all, 'gd_matched_eigenvalue': eigvals[final_idx_gd_all], 'gd_final_overlap': final_overlap_gd_all, 'gd_final_variance': var_gd_all[:, -1], 'gd_final_energy': ene_gd_all[:, -1], 'nite_matched_eigenstate_index': final_idx_nite_all, 'nite_matched_eigenvalue': eigvals[final_idx_nite_all], 'nite_final_overlap': final_overlap_nite_all, 'nite_final_variance': var_nite_all[:, -1], 'nite_final_energy': ene_nite_all[:, -1]})
df_runs.to_csv(os.path.join(save_dir, 'run_summary.csv'), index=False)
with open(os.path.join(save_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write(f'Number of qubits: {n_qubits}\n')
    f.write(f'Hilbert space dimension: {dim}\n')
    f.write(f'Number of layers: {n_layers}\n')
    f.write(f'Number of parameters: {n_params}\n')
    f.write(f'Ground-state energy: {E0_exact}\n')
    f.write(f'Number of repeats: {n_repeats}\n')
    f.write(f'Random seeds: {list(range(base_seed, base_seed + n_repeats))}\n')
    f.write(f'Steps: {steps}\n')
    f.write(f'GD learning rate: {lr_gd}\n')
    f.write(f'NITE learning rate: {lr_nite}\n')
    f.write(f'NITE ridge: {lam_nite}\n\n')
    f.write('GD final variance mean/std:\n')
    f.write(f'{var_gd_mean[-1]} / {var_gd_std[-1]}\n\n')
    f.write('NITE final variance mean/std:\n')
    f.write(f'{var_nite_mean[-1]} / {var_nite_std[-1]}\n\n')
    f.write('GD final energy mean/std:\n')
    f.write(f'{ene_gd_mean[-1]} / {ene_gd_std[-1]}\n\n')
    f.write('NITE final energy mean/std:\n')
    f.write(f'{ene_nite_mean[-1]} / {ene_nite_std[-1]}\n\n')
    f.write('Final eigenstate indices over runs:\n')
    f.write(f'GD   -> {final_idx_gd_all.tolist()}\n')
    f.write(f'NITE -> {final_idx_nite_all.tolist()}\n')
plt.figure()
plt.plot(iters, var_gd_mean, label='GD')
plt.fill_between(iters, onp.maximum(var_gd_mean - var_gd_std, 0.0), var_gd_mean + var_gd_std, alpha=0.25)
plt.plot(iters, var_nite_mean, label='NITE')
plt.fill_between(iters, onp.maximum(var_nite_mean - var_nite_std, 0.0), var_nite_mean + var_nite_std, alpha=0.25)
plt.xlabel('Iteration')
plt.ylabel('$\\mathrm{Var}$')
plt.title('H$_3^+$ EfficientSU2 variance (mean $\\pm$ std)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'variance_linear_mean_std.pdf'))
plt.close()
plt.figure()
plt.plot(iters, log_var_gd_mean, label='GD')
plt.plot(iters, log_var_nite_mean, label='NITE')
plt.xlabel('Iteration')
plt.ylabel('Mean $\\log_{10}(\\mathrm{Var})$')
plt.title('H$_3^+$ EfficientSU2 variance (log mean)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'variance_log_mean.pdf'))
plt.close()
plt.figure()
plt.plot(iters, ene_gd_mean, label='GD')
plt.fill_between(iters, ene_gd_mean - ene_gd_std, ene_gd_mean + ene_gd_std, alpha=0.25)
plt.plot(iters, ene_nite_mean, label='NITE')
plt.fill_between(iters, ene_nite_mean - ene_nite_std, ene_nite_mean + ene_nite_std, alpha=0.25)
plt.xlabel('Iteration')
plt.ylabel('$E$')
plt.title('H$_3^+$ EfficientSU2 energy (mean $\\pm$ std)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'energy_linear_mean_std.pdf'))
plt.close()
plt.figure()
plt.plot(iters, log_err_gd_mean, label='GD')
plt.plot(iters, log_err_nite_mean, label='NITE')
plt.xlabel('Iteration')
plt.ylabel('Mean $\\log_{10}|E - E^*|$')
plt.title('H$_3^+$ EfficientSU2 $|E - E^*|$ (log mean)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'energy_error_log_mean.pdf'))
plt.close()
print('\n================ Summary over runs ================')
print('GD final variance mean =', var_gd_mean[-1], ', std =', var_gd_std[-1])
print('NITE final variance mean =', var_nite_mean[-1], ', std =', var_nite_std[-1])
print('GD final energy mean =', ene_gd_mean[-1], ', std =', ene_gd_std[-1])
print('NITE final energy mean =', ene_nite_mean[-1], ', std =', ene_nite_std[-1])
print('\nFinal eigenstate indices over runs:')
print('GD   ->', final_idx_gd_all.tolist())
print('NITE ->', final_idx_nite_all.tolist())
print('\nSaved files:')
print(os.path.join(save_dir, 'h3p_eigenvalues.npy'))
print(os.path.join(save_dir, 'h3p_eigenstates.npy'))
print(os.path.join(save_dir, 'h3p_spectrum.npz'))
print(os.path.join(save_dir, 'h3p_eigenvalues.csv'))
print(os.path.join(save_dir, 'metadata.npz'))
print(os.path.join(save_dir, 'iterations.npy'))
print(os.path.join(save_dir, 'variance_gd_all.npy'))
print(os.path.join(save_dir, 'variance_nite_all.npy'))
print(os.path.join(save_dir, 'energy_gd_all.npy'))
print(os.path.join(save_dir, 'energy_nite_all.npy'))
print(os.path.join(save_dir, 'energy_error_gd_all.npy'))
print(os.path.join(save_dir, 'energy_error_nite_all.npy'))
print(os.path.join(save_dir, 'trajectory_mean_std.csv'))
print(os.path.join(save_dir, 'run_summary.csv'))
print(os.path.join(save_dir, 'summary.txt'))
print(os.path.join(save_dir, 'variance_linear_mean_std.pdf'))
print(os.path.join(save_dir, 'variance_log_mean.pdf'))
print(os.path.join(save_dir, 'energy_linear_mean_std.pdf'))
print(os.path.join(save_dir, 'energy_error_log_mean.pdf'))
