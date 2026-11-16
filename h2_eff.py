from nite_common import ROOT, load_circuit_dataset
import os
import numpy as onp
import pandas as pd
import matplotlib.pyplot as plt
import pennylane as qml
from pennylane import numpy as np
[dataset] = [load_circuit_dataset('h2')]
H = dataset.hamiltonian
wires = list(H.wires)
n_qubits = len(wires)
dim = 2 ** n_qubits
print('Number of qubits =', n_qubits)
print('Hilbert space dimension =', dim)
H_mat = onp.array(qml.matrix(H, wire_order=wires), dtype=complex)
(eigvals, eigvecs) = onp.linalg.eigh(H_mat)
E0_exact = float(eigvals[0])
E1_exact = float(eigvals[1])
gap01 = float(eigvals[1] - eigvals[0])
print('Exact ground energy         =', E0_exact)
print('Exact first excited energy  =', E1_exact)
print('Gap E1 - E0                 =', gap01)
n_layers = 4
n_params = n_layers * n_qubits * 2
print('Number of parameters per state =', n_params)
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

def energy_from_state(psi):
    return np.real(np.sum(np.conj(psi) * (H_mat @ psi)))

def overlap_abs2(psi0, psi1):
    ov = np.sum(np.conj(psi0) * psi1)
    return np.real(np.conj(ov) * ov)

def low_state_overlaps(theta):
    psi = onp.array(theta_to_state(theta), dtype=complex)
    ov0 = abs(onp.vdot(eigvecs[:, 0], psi)) ** 2
    ov1 = abs(onp.vdot(eigvecs[:, 1], psi)) ** 2
    return (ov0, ov1)

def identify(theta):
    psi = onp.array(theta_to_state(theta), dtype=complex)
    overlaps = [abs(onp.vdot(eigvecs[:, i], psi)) ** 2 for i in range(dim)]
    return int(onp.argmax(overlaps))
lam0 = 1.5
lam1 = 1.0
lam_p = 10.0
print('\nChosen lambdas:')
print('lam0 =', lam0)
print('lam1 =', lam1)
print('lam_p =', lam_p)

def total_cost(theta0, theta1):
    psi0 = theta_to_state(theta0)
    psi1 = theta_to_state(theta1)
    e0 = energy_from_state(psi0)
    e1 = energy_from_state(psi1)
    pen = overlap_abs2(psi0, psi1)
    return lam0 * e0 + lam1 * e1 + lam_p * pen
grad_fn = qml.grad(total_cost, argnum=[0, 1])

def diagnostics(theta0, theta1):
    psi0 = theta_to_state(theta0)
    psi1 = theta_to_state(theta1)
    e0 = float(energy_from_state(psi0))
    e1 = float(energy_from_state(psi1))
    pen = float(overlap_abs2(psi0, psi1))
    cost = float(lam0 * e0 + lam1 * e1 + lam_p * pen)
    return (cost, e0, e1, pen)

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

def run_gd(theta0_init, theta1_init, steps=100, lr=0.03, verbose=False):
    theta0 = np.array(theta0_init, requires_grad=True)
    theta1 = np.array(theta1_init, requires_grad=True)
    cost_hist = []
    e0_hist = []
    e1_hist = []
    pen_hist = []
    if verbose:
        print('\nStart GD\n')
    (cost, e0, e1, pen) = diagnostics(theta0, theta1)
    cost_hist.append(cost)
    e0_hist.append(e0)
    e1_hist.append(e1)
    pen_hist.append(pen)
    if verbose:
        print(f'GD | iter 0 | cost={cost:.10f} | E(phi0)={e0:.10f} | E(phi1)={e1:.10f} | overlap2={pen:.4e}')
    for i in range(1, steps + 1):
        (g0, g1) = grad_fn(theta0, theta1)
        theta0 = np.array(theta0 - lr * g0, requires_grad=True)
        theta1 = np.array(theta1 - lr * g1, requires_grad=True)
        (cost, e0, e1, pen) = diagnostics(theta0, theta1)
        cost_hist.append(cost)
        e0_hist.append(e0)
        e1_hist.append(e1)
        pen_hist.append(pen)
        if verbose and (i % 10 == 0 or i == steps):
            print(f'GD | iter {i} | cost={cost:.10f} | E(phi0)={e0:.10f} | E(phi1)={e1:.10f} | overlap2={pen:.4e}')
    return (theta0, theta1, onp.array(cost_hist), onp.array(e0_hist), onp.array(e1_hist), onp.array(pen_hist))

def run_nite(theta0_init, theta1_init, steps=100, lr=0.05, ridge=1e-06, verbose=False):
    theta0 = np.array(theta0_init, requires_grad=True)
    theta1 = np.array(theta1_init, requires_grad=True)
    cost_hist = []
    e0_hist = []
    e1_hist = []
    pen_hist = []
    if verbose:
        print('\nStart NITE\n')
    (cost, e0, e1, pen) = diagnostics(theta0, theta1)
    cost_hist.append(cost)
    e0_hist.append(e0)
    e1_hist.append(e1)
    pen_hist.append(pen)
    if verbose:
        print(f'NITE | iter 0 | cost={cost:.10f} | E(phi0)={e0:.10f} | E(phi1)={e1:.10f} | overlap2={pen:.4e}')
    for i in range(1, steps + 1):
        (g0, g1) = grad_fn(theta0, theta1)
        g0 = onp.array(g0, dtype=float)
        g1 = onp.array(g1, dtype=float)
        G0 = metric(theta0) + ridge * onp.eye(n_params)
        G1 = metric(theta1) + ridge * onp.eye(n_params)
        try:
            delta0 = onp.linalg.solve(G0, g0)
        except onp.linalg.LinAlgError:
            if verbose:
                print(f'[warn] singular metric for phi0 at iter {i}, fallback to pinv')
            delta0 = onp.linalg.pinv(G0) @ g0
        try:
            delta1 = onp.linalg.solve(G1, g1)
        except onp.linalg.LinAlgError:
            if verbose:
                print(f'[warn] singular metric for phi1 at iter {i}, fallback to pinv')
            delta1 = onp.linalg.pinv(G1) @ g1
        theta0 = np.array(theta0 - lr * delta0, requires_grad=True)
        theta1 = np.array(theta1 - lr * delta1, requires_grad=True)
        (cost, e0, e1, pen) = diagnostics(theta0, theta1)
        cost_hist.append(cost)
        e0_hist.append(e0)
        e1_hist.append(e1)
        pen_hist.append(pen)
        if verbose and (i % 10 == 0 or i == steps):
            print(f'NITE | iter {i} | cost={cost:.10f} | E(phi0)={e0:.10f} | E(phi1)={e1:.10f} | overlap2={pen:.4e}')
    return (theta0, theta1, onp.array(cost_hist), onp.array(e0_hist), onp.array(e1_hist), onp.array(pen_hist))
n_repeats = 10
base_seed = 54321
steps = 500
lr_gd = 0.05
lr_nite = 0.05
ridge_nite = 0.001
cost_gd_all = []
cost_nite_all = []
e0_gd_all = []
e0_nite_all = []
e1_gd_all = []
e1_nite_all = []
pen_gd_all = []
pen_nite_all = []
err0_gd_all = []
err0_nite_all = []
err1_gd_all = []
err1_nite_all = []
final_pair_gd_all = []
final_pair_nite_all = []
final_gd_phi0_overlap0 = []
final_gd_phi0_overlap1 = []
final_gd_phi1_overlap0 = []
final_gd_phi1_overlap1 = []
final_nite_phi0_overlap0 = []
final_nite_phi0_overlap1 = []
final_nite_phi1_overlap0 = []
final_nite_phi1_overlap1 = []
success_gd = 0
success_nite = 0
for run in range(n_repeats):
    rng = onp.random.default_rng(base_seed + run)
    theta0_init = np.array(rng.uniform(-2 * onp.pi, 2 * onp.pi, size=n_params), requires_grad=True)
    theta1_init = np.array(rng.uniform(-2 * onp.pi, 2 * onp.pi, size=n_params), requires_grad=True)
    print(f'\n================ Run {run + 1}/{n_repeats} ================')
    (theta0_gd, theta1_gd, cost_gd, e0_gd, e1_gd, pen_gd) = run_gd(theta0_init, theta1_init, steps=steps, lr=lr_gd, verbose=False)
    (theta0_nite, theta1_nite, cost_nite, e0_nite, e1_nite, pen_nite) = run_nite(theta0_init, theta1_init, steps=steps, lr=lr_nite, ridge=ridge_nite, verbose=False)
    idx0_gd = identify(theta0_gd)
    idx1_gd = identify(theta1_gd)
    idx0_nite = identify(theta0_nite)
    idx1_nite = identify(theta1_nite)
    final_pair_gd_all.append((idx0_gd, idx1_gd))
    final_pair_nite_all.append((idx0_nite, idx1_nite))
    err0_gd = onp.abs(e0_gd - E0_exact)
    err1_gd = onp.abs(e1_gd - E1_exact)
    err0_nite = onp.abs(e0_nite - E0_exact)
    err1_nite = onp.abs(e1_nite - E1_exact)
    cost_gd_all.append(cost_gd)
    cost_nite_all.append(cost_nite)
    e0_gd_all.append(e0_gd)
    e0_nite_all.append(e0_nite)
    e1_gd_all.append(e1_gd)
    e1_nite_all.append(e1_nite)
    pen_gd_all.append(pen_gd)
    pen_nite_all.append(pen_nite)
    err0_gd_all.append(err0_gd)
    err0_nite_all.append(err0_nite)
    err1_gd_all.append(err1_gd)
    err1_nite_all.append(err1_nite)
    if idx0_gd == 0 and idx1_gd == 1:
        success_gd += 1
    if idx0_nite == 0 and idx1_nite == 1:
        success_nite += 1
    (ov00_gd, ov01_gd) = low_state_overlaps(theta0_gd)
    (ov10_gd, ov11_gd) = low_state_overlaps(theta1_gd)
    (ov00_nite, ov01_nite) = low_state_overlaps(theta0_nite)
    (ov10_nite, ov11_nite) = low_state_overlaps(theta1_nite)
    final_gd_phi0_overlap0.append(ov00_gd)
    final_gd_phi0_overlap1.append(ov01_gd)
    final_gd_phi1_overlap0.append(ov10_gd)
    final_gd_phi1_overlap1.append(ov11_gd)
    final_nite_phi0_overlap0.append(ov00_nite)
    final_nite_phi0_overlap1.append(ov01_nite)
    final_nite_phi1_overlap0.append(ov10_nite)
    final_nite_phi1_overlap1.append(ov11_nite)
    print(f'GD   | final cost = {cost_gd[-1]:.10f} | final (idx0, idx1) = ({idx0_gd}, {idx1_gd}) | overlap2 = {pen_gd[-1]:.4e}')
    print(f'GD   | phi0 overlaps: ground = {ov00_gd:.6f}, first_exc = {ov01_gd:.6f}')
    print(f'GD   | phi1 overlaps: ground = {ov10_gd:.6f}, first_exc = {ov11_gd:.6f}')
    print(f'NITE | final cost = {cost_nite[-1]:.10f} | final (idx0, idx1) = ({idx0_nite}, {idx1_nite}) | overlap2 = {pen_nite[-1]:.4e}')
    print(f'NITE | phi0 overlaps: ground = {ov00_nite:.6f}, first_exc = {ov01_nite:.6f}')
    print(f'NITE | phi1 overlaps: ground = {ov10_nite:.6f}, first_exc = {ov11_nite:.6f}')
cost_gd_all = onp.array(cost_gd_all)
cost_nite_all = onp.array(cost_nite_all)
e0_gd_all = onp.array(e0_gd_all)
e0_nite_all = onp.array(e0_nite_all)
e1_gd_all = onp.array(e1_gd_all)
e1_nite_all = onp.array(e1_nite_all)
pen_gd_all = onp.array(pen_gd_all)
pen_nite_all = onp.array(pen_nite_all)
err0_gd_all = onp.array(err0_gd_all)
err0_nite_all = onp.array(err0_nite_all)
err1_gd_all = onp.array(err1_gd_all)
err1_nite_all = onp.array(err1_nite_all)
final_gd_phi0_overlap0 = onp.array(final_gd_phi0_overlap0)
final_gd_phi0_overlap1 = onp.array(final_gd_phi0_overlap1)
final_gd_phi1_overlap0 = onp.array(final_gd_phi1_overlap0)
final_gd_phi1_overlap1 = onp.array(final_gd_phi1_overlap1)
final_nite_phi0_overlap0 = onp.array(final_nite_phi0_overlap0)
final_nite_phi0_overlap1 = onp.array(final_nite_phi0_overlap1)
final_nite_phi1_overlap0 = onp.array(final_nite_phi1_overlap0)
final_nite_phi1_overlap1 = onp.array(final_nite_phi1_overlap1)

def mean_std(x):
    return (onp.mean(x, axis=0), onp.std(x, axis=0))
(cost_gd_mean, cost_gd_std) = mean_std(cost_gd_all)
(cost_nite_mean, cost_nite_std) = mean_std(cost_nite_all)
(e0_gd_mean, e0_gd_std) = mean_std(e0_gd_all)
(e0_nite_mean, e0_nite_std) = mean_std(e0_nite_all)
(e1_gd_mean, e1_gd_std) = mean_std(e1_gd_all)
(e1_nite_mean, e1_nite_std) = mean_std(e1_nite_all)
(pen_gd_mean, pen_gd_std) = mean_std(pen_gd_all)
(pen_nite_mean, pen_nite_std) = mean_std(pen_nite_all)
(err0_gd_mean, err0_gd_std) = mean_std(err0_gd_all)
(err0_nite_mean, err0_nite_std) = mean_std(err0_nite_all)
(err1_gd_mean, err1_gd_std) = mean_std(err1_gd_all)
(err1_nite_mean, err1_nite_std) = mean_std(err1_nite_all)
eps = 1e-12
iters = onp.arange(steps + 1)
cost_target = lam0 * E0_exact + lam1 * E1_exact
log_costerr_gd_mean = onp.mean(onp.log10(onp.abs(cost_gd_all - cost_target) + eps), axis=0)
log_costerr_nite_mean = onp.mean(onp.log10(onp.abs(cost_nite_all - cost_target) + eps), axis=0)
log_pen_gd_mean = onp.mean(onp.log10(pen_gd_all + eps), axis=0)
log_pen_nite_mean = onp.mean(onp.log10(pen_nite_all + eps), axis=0)
log_err0_gd_mean = onp.mean(onp.log10(err0_gd_all + eps), axis=0)
log_err0_nite_mean = onp.mean(onp.log10(err0_nite_all + eps), axis=0)
log_err1_gd_mean = onp.mean(onp.log10(err1_gd_all + eps), axis=0)
log_err1_nite_mean = onp.mean(onp.log10(err1_nite_all + eps), axis=0)
save_dir = ROOT / 'results_h2_efficientsu2_penalty_ground_first_excited'
os.makedirs(save_dir, exist_ok=True)
onp.save(os.path.join(save_dir, 'h2_eigenvalues.npy'), eigvals)
onp.save(os.path.join(save_dir, 'h2_eigenstates.npy'), eigvecs)
onp.savez(os.path.join(save_dir, 'h2_spectrum.npz'), eigenvalues=eigvals, eigenstates=eigvecs)
df_spec = pd.DataFrame({'index': onp.arange(len(eigvals)), 'energy': eigvals})
df_spec.to_csv(os.path.join(save_dir, 'h2_eigenvalues.csv'), index=False)
onp.save(os.path.join(save_dir, 'iterations.npy'), iters)
onp.save(os.path.join(save_dir, 'cost_gd_all.npy'), cost_gd_all)
onp.save(os.path.join(save_dir, 'cost_nite_all.npy'), cost_nite_all)
onp.save(os.path.join(save_dir, 'energy0_gd_all.npy'), e0_gd_all)
onp.save(os.path.join(save_dir, 'energy0_nite_all.npy'), e0_nite_all)
onp.save(os.path.join(save_dir, 'energy1_gd_all.npy'), e1_gd_all)
onp.save(os.path.join(save_dir, 'energy1_nite_all.npy'), e1_nite_all)
onp.save(os.path.join(save_dir, 'overlap2_gd_all.npy'), pen_gd_all)
onp.save(os.path.join(save_dir, 'overlap2_nite_all.npy'), pen_nite_all)
onp.save(os.path.join(save_dir, 'energy0_error_gd_all.npy'), err0_gd_all)
onp.save(os.path.join(save_dir, 'energy0_error_nite_all.npy'), err0_nite_all)
onp.save(os.path.join(save_dir, 'energy1_error_gd_all.npy'), err1_gd_all)
onp.save(os.path.join(save_dir, 'energy1_error_nite_all.npy'), err1_nite_all)
onp.save(os.path.join(save_dir, 'cost_gd_mean.npy'), cost_gd_mean)
onp.save(os.path.join(save_dir, 'cost_gd_std.npy'), cost_gd_std)
onp.save(os.path.join(save_dir, 'cost_nite_mean.npy'), cost_nite_mean)
onp.save(os.path.join(save_dir, 'cost_nite_std.npy'), cost_nite_std)
onp.save(os.path.join(save_dir, 'energy0_gd_mean.npy'), e0_gd_mean)
onp.save(os.path.join(save_dir, 'energy0_gd_std.npy'), e0_gd_std)
onp.save(os.path.join(save_dir, 'energy0_nite_mean.npy'), e0_nite_mean)
onp.save(os.path.join(save_dir, 'energy0_nite_std.npy'), e0_nite_std)
onp.save(os.path.join(save_dir, 'energy1_gd_mean.npy'), e1_gd_mean)
onp.save(os.path.join(save_dir, 'energy1_gd_std.npy'), e1_gd_std)
onp.save(os.path.join(save_dir, 'energy1_nite_mean.npy'), e1_nite_mean)
onp.save(os.path.join(save_dir, 'energy1_nite_std.npy'), e1_nite_std)
onp.save(os.path.join(save_dir, 'overlap2_gd_mean.npy'), pen_gd_mean)
onp.save(os.path.join(save_dir, 'overlap2_gd_std.npy'), pen_gd_std)
onp.save(os.path.join(save_dir, 'overlap2_nite_mean.npy'), pen_nite_mean)
onp.save(os.path.join(save_dir, 'overlap2_nite_std.npy'), pen_nite_std)
onp.save(os.path.join(save_dir, 'energy0_error_gd_mean.npy'), err0_gd_mean)
onp.save(os.path.join(save_dir, 'energy0_error_gd_std.npy'), err0_gd_std)
onp.save(os.path.join(save_dir, 'energy0_error_nite_mean.npy'), err0_nite_mean)
onp.save(os.path.join(save_dir, 'energy0_error_nite_std.npy'), err0_nite_std)
onp.save(os.path.join(save_dir, 'energy1_error_gd_mean.npy'), err1_gd_mean)
onp.save(os.path.join(save_dir, 'energy1_error_gd_std.npy'), err1_gd_std)
onp.save(os.path.join(save_dir, 'energy1_error_nite_mean.npy'), err1_nite_mean)
onp.save(os.path.join(save_dir, 'energy1_error_nite_std.npy'), err1_nite_std)
df_hist = pd.DataFrame({'iteration': iters, 'cost_gd_mean': cost_gd_mean, 'cost_gd_std': cost_gd_std, 'cost_nite_mean': cost_nite_mean, 'cost_nite_std': cost_nite_std, 'log10_cost_error_gd_mean': log_costerr_gd_mean, 'log10_cost_error_nite_mean': log_costerr_nite_mean, 'energy0_gd_mean': e0_gd_mean, 'energy0_gd_std': e0_gd_std, 'energy0_nite_mean': e0_nite_mean, 'energy0_nite_std': e0_nite_std, 'energy1_gd_mean': e1_gd_mean, 'energy1_gd_std': e1_gd_std, 'energy1_nite_mean': e1_nite_mean, 'energy1_nite_std': e1_nite_std, 'overlap2_gd_mean': pen_gd_mean, 'overlap2_gd_std': pen_gd_std, 'overlap2_nite_mean': pen_nite_mean, 'overlap2_nite_std': pen_nite_std, 'energy0_error_gd_mean': err0_gd_mean, 'energy0_error_gd_std': err0_gd_std, 'energy0_error_nite_mean': err0_nite_mean, 'energy0_error_nite_std': err0_nite_std, 'energy1_error_gd_mean': err1_gd_mean, 'energy1_error_gd_std': err1_gd_std, 'energy1_error_nite_mean': err1_nite_mean, 'energy1_error_nite_std': err1_nite_std, 'log10_overlap2_gd_mean': log_pen_gd_mean, 'log10_overlap2_nite_mean': log_pen_nite_mean, 'log10_energy0_error_gd_mean': log_err0_gd_mean, 'log10_energy0_error_nite_mean': log_err0_nite_mean, 'log10_energy1_error_gd_mean': log_err1_gd_mean, 'log10_energy1_error_nite_mean': log_err1_nite_mean})
df_hist.to_csv(os.path.join(save_dir, 'trajectory_mean_std.csv'), index=False)
df_runs = pd.DataFrame({'run': onp.arange(1, n_repeats + 1), 'gd_phi0_index': [p[0] for p in final_pair_gd_all], 'gd_phi1_index': [p[1] for p in final_pair_gd_all], 'gd_phi0_overlap_ground': final_gd_phi0_overlap0, 'gd_phi0_overlap_first_exc': final_gd_phi0_overlap1, 'gd_phi1_overlap_ground': final_gd_phi1_overlap0, 'gd_phi1_overlap_first_exc': final_gd_phi1_overlap1, 'gd_final_cost': cost_gd_all[:, -1], 'gd_final_Ephi0': e0_gd_all[:, -1], 'gd_final_Ephi1': e1_gd_all[:, -1], 'gd_final_overlap2': pen_gd_all[:, -1], 'nite_phi0_index': [p[0] for p in final_pair_nite_all], 'nite_phi1_index': [p[1] for p in final_pair_nite_all], 'nite_phi0_overlap_ground': final_nite_phi0_overlap0, 'nite_phi0_overlap_first_exc': final_nite_phi0_overlap1, 'nite_phi1_overlap_ground': final_nite_phi1_overlap0, 'nite_phi1_overlap_first_exc': final_nite_phi1_overlap1, 'nite_final_cost': cost_nite_all[:, -1], 'nite_final_Ephi0': e0_nite_all[:, -1], 'nite_final_Ephi1': e1_nite_all[:, -1], 'nite_final_overlap2': pen_nite_all[:, -1]})
df_runs.to_csv(os.path.join(save_dir, 'run_summary.csv'), index=False)
with open(os.path.join(save_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
    f.write(f'Number of qubits: {n_qubits}\n')
    f.write(f'Hilbert space dimension: {dim}\n')
    f.write(f'Number of layers: {n_layers}\n')
    f.write(f'Number of parameters per state: {n_params}\n')
    f.write(f'Ground-state energy: {E0_exact}\n')
    f.write(f'First excited-state energy: {E1_exact}\n')
    f.write(f'Gap E1-E0: {gap01}\n')
    f.write(f'Number of repeats: {n_repeats}\n')
    f.write(f'Random seeds: {list(range(base_seed, base_seed + n_repeats))}\n')
    f.write(f'Steps: {steps}\n')
    f.write(f'GD learning rate: {lr_gd}\n')
    f.write(f'NITE learning rate: {lr_nite}\n')
    f.write(f'NITE ridge: {ridge_nite}\n')
    f.write(f'lam0 = {lam0}\n')
    f.write(f'lam1 = {lam1}\n')
    f.write(f'lam_p = {lam_p}\n')
    f.write(f'cost_target = {cost_target}\n\n')
    f.write('Final cost mean/std:\n')
    f.write(f'GD   = {cost_gd_mean[-1]} / {cost_gd_std[-1]}\n')
    f.write(f'NITE = {cost_nite_mean[-1]} / {cost_nite_std[-1]}\n\n')
    f.write('Final overlap^2 mean/std:\n')
    f.write(f'GD   = {pen_gd_mean[-1]} / {pen_gd_std[-1]}\n')
    f.write(f'NITE = {pen_nite_mean[-1]} / {pen_nite_std[-1]}\n\n')
    f.write('Final E(phi0) mean/std:\n')
    f.write(f'GD   = {e0_gd_mean[-1]} / {e0_gd_std[-1]}\n')
    f.write(f'NITE = {e0_nite_mean[-1]} / {e0_nite_std[-1]}\n\n')
    f.write('Final E(phi1) mean/std:\n')
    f.write(f'GD   = {e1_gd_mean[-1]} / {e1_gd_std[-1]}\n')
    f.write(f'NITE = {e1_nite_mean[-1]} / {e1_nite_std[-1]}\n\n')
    f.write('Final eigenstate index pairs over runs:\n')
    f.write(f'GD   -> {final_pair_gd_all}\n')
    f.write(f'NITE -> {final_pair_nite_all}\n\n')
    f.write('Success rate (phi0 -> ground, phi1 -> first excited):\n')
    f.write(f'GD   : {success_gd}/{n_repeats}\n')
    f.write(f'NITE : {success_nite}/{n_repeats}\n')
plt.figure()
plt.plot(iters, cost_gd_mean, label='GD')
plt.fill_between(iters, cost_gd_mean - cost_gd_std, cost_gd_mean + cost_gd_std, alpha=0.25)
plt.plot(iters, cost_nite_mean, label='NITE')
plt.fill_between(iters, cost_nite_mean - cost_nite_std, cost_nite_mean + cost_nite_std, alpha=0.25)
plt.xlabel('Iteration')
plt.ylabel('$C$')
plt.title('H$_2$ EfficientSU2 cost (mean $\\pm$ std)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'cost_linear_mean_std.pdf'))
plt.close()
plt.figure()
plt.plot(iters, log_costerr_gd_mean, label='GD')
plt.plot(iters, log_costerr_nite_mean, label='NITE')
plt.xlabel('Iteration')
plt.ylabel('Mean $\\log_{10}|C - C^*|$')
plt.title('H$_2$ EfficientSU2 $|C - C^*|$ (log mean)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'cost_error_log_mean.pdf'))
plt.close()
plt.figure()
plt.plot(iters, pen_gd_mean, label='GD')
plt.fill_between(iters, pen_gd_mean - pen_gd_std, pen_gd_mean + pen_gd_std, alpha=0.25)
plt.plot(iters, pen_nite_mean, label='NITE')
plt.fill_between(iters, pen_nite_mean - pen_nite_std, pen_nite_mean + pen_nite_std, alpha=0.25)
plt.xlabel('Iteration')
plt.ylabel('$|\\langle \\phi_0 | \\phi_1 \\rangle|^2$')
plt.title('H$_2$ EfficientSU2 $|\\langle \\phi_0 | \\phi_1 \\rangle|^2$ (mean $\\pm$ std)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'overlap2_mean_std.pdf'))
plt.close()
plt.figure()
plt.plot(iters, log_pen_gd_mean, label='GD')
plt.plot(iters, log_pen_nite_mean, label='NITE')
plt.xlabel('Iteration')
plt.ylabel('Mean $\\log_{10} |\\langle \\phi_0 | \\phi_1 \\rangle|^2$')
plt.title('H$_2$ EfficientSU2 $|\\langle \\phi_0 | \\phi_1 \\rangle|^2$ (log mean)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'overlap2_log_mean.pdf'))
plt.close()
plt.figure()
plt.plot(iters, e0_gd_mean, label='GD')
plt.fill_between(iters, e0_gd_mean - e0_gd_std, e0_gd_mean + e0_gd_std, alpha=0.25)
plt.plot(iters, e0_nite_mean, label='NITE')
plt.fill_between(iters, e0_nite_mean - e0_nite_std, e0_nite_mean + e0_nite_std, alpha=0.25)
plt.axhline(E0_exact, linestyle='--', linewidth=1.0, label='Exact $E_0$')
plt.xlabel('Iteration')
plt.ylabel('$E(\\phi_0)$')
plt.title('H$_2$ EfficientSU2 $E(\\phi_0)$ (target: ground state)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'energy_phi0_mean_std.pdf'))
plt.close()
plt.figure()
plt.plot(iters, e1_gd_mean, label='GD')
plt.fill_between(iters, e1_gd_mean - e1_gd_std, e1_gd_mean + e1_gd_std, alpha=0.25)
plt.plot(iters, e1_nite_mean, label='NITE')
plt.fill_between(iters, e1_nite_mean - e1_nite_std, e1_nite_mean + e1_nite_std, alpha=0.25)
plt.axhline(E1_exact, linestyle='--', linewidth=1.0, label='Exact $E_1$')
plt.xlabel('Iteration')
plt.ylabel('$E(\\phi_1)$')
plt.title('H$_2$ EfficientSU2 $E(\\phi_1)$ (target: first excited state)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'energy_phi1_mean_std.pdf'))
plt.close()
plt.figure()
plt.plot(iters, log_err0_gd_mean, label='GD')
plt.plot(iters, log_err0_nite_mean, label='NITE')
plt.xlabel('Iteration')
plt.ylabel('Mean $\\log_{10}|E(\\phi_0)-E_0|$')
plt.title('H$_2$ EfficientSU2 $|E(\\phi_0)-E_0|$ (log mean)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'phi0_energy_error_log_mean.pdf'))
plt.close()
plt.figure()
plt.plot(iters, log_err1_gd_mean, label='GD')
plt.plot(iters, log_err1_nite_mean, label='NITE')
plt.xlabel('Iteration')
plt.ylabel('Mean $\\log_{10}|E(\\phi_1)-E_1|$')
plt.title('H$_2$ EfficientSU2 $|E(\\phi_1)-E_1|$ (log mean)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'phi1_energy_error_log_mean.pdf'))
plt.close()
print('\n================ Summary over runs ================')
print('Final cost mean/std:')
print('GD   =', cost_gd_mean[-1], ', std =', cost_gd_std[-1])
print('NITE =', cost_nite_mean[-1], ', std =', cost_nite_std[-1])
print('\nFinal overlap^2 mean/std:')
print('GD   =', pen_gd_mean[-1], ', std =', pen_gd_std[-1])
print('NITE =', pen_nite_mean[-1], ', std =', pen_nite_std[-1])
print('\nFinal energies mean/std:')
print('GD   phi0 =', e0_gd_mean[-1], ', std =', e0_gd_std[-1])
print('GD   phi1 =', e1_gd_mean[-1], ', std =', e1_gd_std[-1])
print('NITE phi0 =', e0_nite_mean[-1], ', std =', e0_nite_std[-1])
print('NITE phi1 =', e1_nite_mean[-1], ', std =', e1_nite_std[-1])
print('\nTarget exact energies:')
print('E0 =', E0_exact)
print('E1 =', E1_exact)
print('\nFinal eigenstate index pairs over runs:')
print('GD   ->', final_pair_gd_all)
print('NITE ->', final_pair_nite_all)
print('\nSuccess rate (phi0 -> ground, phi1 -> first excited):')
print(f'GD   : {success_gd}/{n_repeats}')
print(f'NITE : {success_nite}/{n_repeats}')
print('\nSaved files:')
print(os.path.join(save_dir, 'h2_eigenvalues.npy'))
print(os.path.join(save_dir, 'h2_eigenstates.npy'))
print(os.path.join(save_dir, 'h2_spectrum.npz'))
print(os.path.join(save_dir, 'h2_eigenvalues.csv'))
print(os.path.join(save_dir, 'iterations.npy'))
print(os.path.join(save_dir, 'cost_gd_all.npy'))
print(os.path.join(save_dir, 'cost_nite_all.npy'))
print(os.path.join(save_dir, 'energy0_gd_all.npy'))
print(os.path.join(save_dir, 'energy0_nite_all.npy'))
print(os.path.join(save_dir, 'energy1_gd_all.npy'))
print(os.path.join(save_dir, 'energy1_nite_all.npy'))
print(os.path.join(save_dir, 'overlap2_gd_all.npy'))
print(os.path.join(save_dir, 'overlap2_nite_all.npy'))
print(os.path.join(save_dir, 'trajectory_mean_std.csv'))
print(os.path.join(save_dir, 'run_summary.csv'))
print(os.path.join(save_dir, 'summary.txt'))
print(os.path.join(save_dir, 'cost_linear_mean_std.pdf'))
print(os.path.join(save_dir, 'cost_error_log_mean.pdf'))
print(os.path.join(save_dir, 'overlap2_mean_std.pdf'))
print(os.path.join(save_dir, 'overlap2_log_mean.pdf'))
print(os.path.join(save_dir, 'energy_phi0_mean_std.pdf'))
print(os.path.join(save_dir, 'energy_phi1_mean_std.pdf'))
print(os.path.join(save_dir, 'phi0_energy_error_log_mean.pdf'))
print(os.path.join(save_dir, 'phi1_energy_error_log_mean.pdf'))
