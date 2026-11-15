from pathlib import Path
from functools import lru_cache
import json
import os
import numpy as np
ROOT = Path(__file__).resolve().parent
NITE_TIME_SCALE = 2.0

class Objective:

    def __init__(self, hamiltonian, scale, name):
        self.h = np.asarray(hamiltonian, dtype=complex)
        self.h2 = self.h @ self.h
        self.scale = scale
        self.name = name

    def data(self, psi):
        acted = self.h @ psi
        energy = float(np.vdot(psi, acted).real)
        second = float(np.vdot(acted, acted).real)
        variance = second - energy ** 2
        raw = 2 * self.scale * (self.h2 @ psi - 2 * energy * acted)
        return (self.scale * variance, raw, energy, variance)

class PenaltyObjective:

    def __init__(self, h, lam0=1.2, lam1=1.0, penalty=10.0):
        self.h = h
        (self.lam0, self.lam1, self.penalty) = (lam0, lam1, penalty)
        (self.energies, self.vectors) = np.linalg.eigh(h)
        self.target = lam0 * self.energies[0] + lam1 * self.energies[1]
        self.ground_mask = np.isclose(self.energies, self.energies[0], atol=1e-10, rtol=0.0)
        self.excited_mask = np.isclose(self.energies, self.energies[1], atol=1e-10, rtol=0.0)

    def data(self, psi0, psi1):
        (acted0, acted1) = (self.h @ psi0, self.h @ psi1)
        (e0, e1) = (float(np.vdot(psi0, acted0).real), float(np.vdot(psi1, acted1).real))
        overlap = np.vdot(psi0, psi1)
        squared = float(abs(overlap) ** 2)
        cost = self.lam0 * e0 + self.lam1 * e1 + self.penalty * squared
        g0 = 2 * (self.lam0 * acted0 + self.penalty * overlap.conjugate() * psi1)
        g1 = 2 * (self.lam1 * acted1 + self.penalty * overlap * psi0)
        return (cost, g0, g1, e0, e1, squared)

@lru_cache(maxsize=None)
def load_circuit_dataset(model):
    import pennylane as qml
    settings = {'h2': ('H2', 1.1), 'h3': ('H3+', 0.874)}
    if model not in settings:
        raise ValueError(model)
    molecule, bondlength = settings[model]
    cache = Path(os.environ.get('NITE_DATASET_DIR', str(Path.home() / '.cache' / 'nite' / 'datasets'))).expanduser()
    filename = cache / 'qchem' / molecule / 'STO-3G' / str(bondlength) / f'{molecule}_STO-3G_{bondlength}.h5'
    if filename.is_file():
        return qml.data.Dataset.open(filename, mode='r')
    dataset, = qml.data.load('qchem', molname=molecule, basis='STO-3G', bondlength=bondlength, attributes=['hamiltonian', 'hf_state'], folder_path=cache)
    return dataset

def load_problem(model):
    if model in ('h2', 'h3'):
        import pennylane as qml
        dataset = load_circuit_dataset(model)
        h = np.asarray(qml.matrix(dataset.hamiltonian, wire_order=list(dataset.hamiltonian.wires)), dtype=complex)
        if model == 'h2':
            return PenaltyObjective(h), 'PennyLane qchem: H2, STO-3G, bondlength=1.1', 120.0
        return Objective(h, 1.0, 'H3+ variance'), 'PennyLane qchem: H3+, STO-3G, bondlength=0.874', 500.0
    if model == 'sensing':
        n_qubits = 4
        indices = np.arange(2 ** n_qubits)
        occupations = sum((indices >> bit) & 1 for bit in range(n_qubits))
        h = np.diag(n_qubits / 2.0 - occupations).astype(complex)
        return Objective(h, -4.0, 'Sensing negative QFI'), 'H = (1/2) sum_i Z_i, constructed analytically', 0.5
    raise ValueError(model)

def resolve_result_directory(explicit, pattern, required, command):
    if explicit is not None:
        directory = Path(explicit).expanduser().resolve()
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {', '.join(missing)} in {directory}. Generate results with: {command}")
        return directory
    candidates = [directory for directory in ROOT.glob(pattern) if directory.is_dir() and all((directory / name).is_file() for name in required)]
    if not candidates:
        raise FileNotFoundError(f'No completed results matching {pattern} in {ROOT}. Run: {command}')
    return max(candidates, key=lambda directory: max((directory / name).stat().st_mtime_ns for name in required))

def resolve_h2_rate_directory(explicit):
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    return resolve_result_directory(None, 'results_h2_exponential_repeats*_T*', ('nite.npz', 'config.json'), 'python h2_exponential.py')

def load_h2_rate_data(directory):
    import pandas as pd
    directory = Path(directory)
    if not (directory / 'nite.npz').is_file():
        required = ('h2_eigenvalues.npy', 'time.npy', 'cost_nite_all.npy', 'run_summary.csv')
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing rate-analysis inputs in {directory}: {', '.join(missing)}. Run: python h2_exponential.py")
        return np.load(directory / required[0]), NITE_TIME_SCALE * np.load(directory / required[1]), np.load(directory / required[2]), pd.read_csv(directory / required[3])
    spectrum = directory / 'h2_eigenvalues.npy'
    vectors_path = directory / 'h2_eigenstates.npy'
    if spectrum.is_file() and vectors_path.is_file():
        eigvals = np.load(spectrum)
        eigvecs = np.load(vectors_path)
    else:
        objective, _, _ = load_problem('h2')
        eigvals, eigvecs = objective.energies, objective.vectors
    config = directory / 'config.json'
    if config.is_file():
        coefficients = json.loads(config.read_text()).get('coefficients', {})
        expected = {'lam0': 1.2, 'lam1': 1.0, 'lam_p': 10.0}
        for key, value in expected.items():
            if key in coefficients and not np.isclose(coefficients[key], value, rtol=0.0, atol=1e-12):
                raise ValueError(f'Rate analysis requires {key}={value}; input has {coefficients[key]}.')
    with np.load(directory / 'nite.npz') as record:
        time = NITE_TIME_SCALE * record['time']
        cost = record['cost']
        states0 = record['states0'][:, -1]
        states1 = record['states1'][:, -1]
    targets0 = np.argmax(abs(states0 @ eigvecs.conj()) ** 2, axis=1)
    targets1 = np.argmax(abs(states1 @ eigvecs.conj()) ** 2, axis=1)
    if np.any(targets0 == targets1):
        raise ValueError('Some final states are closest to the same eigenvector. Extend the H2 evolution before comparing local rates.')
    runs = pd.DataFrame({'run': np.arange(1, len(cost) + 1), 'nite_phi0_index': targets0, 'nite_phi1_index': targets1})
    return eigvals, time, cost, runs
