"""Reference quantities of a system Hamiltonian H_S.

- E0: ground-state energy (sets the excess energy eps = (<H_S> - E0) / J);
- Delta_sp: spectral gap above the ground-state manifold (fidelity bound
  1 - Tr(P0 rho) <= E_S(rho) / Delta_sp, paper 1 Eq. 26);
- ||H_S|| = max |E|: spectral norm, sets the width omega_M,max ~ ||H_S|| of the
  meter-splitting distribution (paper 1, Sec. III A).

Two independent routes that share only the ``SpinHamiltonian`` definition:
exact diagonalization of the sparse matrix from ``exact.system_hamiltonian`` (small N)
and DMRG with tenpy on qubit sites without conserved charges. Their agreement checks
the model construction of both backends.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import eigsh
from tenpy.algorithms import dmrg
from tenpy.networks.mps import MPS

from .exact import system_hamiltonian
from .models import SpinHamiltonian, tenpy_qubit_model

DENSE_ED_MAX_DIM = 1024  # full dense diagonalization up to N = 10 qubits

# ----------------------------------------------------------------------------------------
# Exact diagonalization
# ----------------------------------------------------------------------------------------


def ed_lowest_energies(H: SpinHamiltonian, k: int) -> np.ndarray:
    """The k lowest eigenvalues of H_S, sorted (dense for 2**N <= 1024, else Lanczos)."""
    Hs = system_hamiltonian(H)
    if Hs.shape[0] <= DENSE_ED_MAX_DIM:
        return np.linalg.eigvalsh(Hs.toarray())[:k]
    return np.sort(eigsh(Hs, k=k, which="SA", return_eigenvectors=False))


def ed_spectral_norm(H: SpinHamiltonian) -> float:
    """||H_S|| = max(|E_min|, |E_max|)."""
    Hs = system_hamiltonian(H)
    if Hs.shape[0] <= DENSE_ED_MAX_DIM:
        E = np.linalg.eigvalsh(Hs.toarray())
        return float(max(abs(E[0]), abs(E[-1])))
    e_min = eigsh(Hs, k=1, which="SA", return_eigenvectors=False)[0]
    e_max = eigsh(Hs, k=1, which="LA", return_eigenvectors=False)[0]
    return float(max(abs(e_min), abs(e_max)))


def spectral_gap(energies: np.ndarray, degeneracy_tol: float) -> float:
    """Gap between E0 and the first level above the ground-state manifold.

    Levels within ``degeneracy_tol`` of E0 count as ground states.
    """
    E = np.sort(np.asarray(energies))
    above = E[E > E[0] + degeneracy_tol]
    if above.size == 0:
        raise ValueError("no level above the ground-state manifold among the given energies")
    return float(above[0] - E[0])


def ed_ground_space(H: SpinHamiltonian, degeneracy_tol: float) -> tuple[float, np.ndarray, float]:
    """(E0, P0, Delta_sp) by dense diagonalization; P0 projects on the ground-state manifold."""
    Hs = system_hamiltonian(H)
    if Hs.shape[0] > DENSE_ED_MAX_DIM:
        raise ValueError(f"dense ground space only for 2**N <= {DENSE_ED_MAX_DIM}")
    E, V = np.linalg.eigh(Hs.toarray())
    ground = E <= E[0] + degeneracy_tol
    P0 = V[:, ground] @ V[:, ground].conj().T
    return float(E[0]), P0, spectral_gap(E, degeneracy_tol)


# ----------------------------------------------------------------------------------------
# DMRG (tenpy)
# ----------------------------------------------------------------------------------------


def _generic_product_state(model) -> MPS:
    """Product state with every spin along a generic direction (theta = 1.0, phi = 0.7).

    It overlaps with all symmetry sectors, so DMRG without conserved charges is not stuck
    in the sector of a basis state (e.g. all-up is an eigenstate of an XXZ chain).
    """
    theta, phi = 1.0, 0.7
    local = np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
    return MPS.from_lat_product_state(model.lat, [[local]], dtype=complex)


def dmrg_ground_state(
    H: SpinHamiltonian,
    chi_max: int,
    svd_min: float,
    max_E_err: float,
    max_sweeps: int,
    orthogonal_to: list[MPS] | None = None,
) -> tuple[float, MPS, dict]:
    """Lowest eigenstate of H_S with two-site DMRG (mixer on); optionally orthogonal to given states.

    Returns (energy, MPS, info). Check convergence with ``info`` (truncation error) and
    the energy variance ``model.H_MPO.variance(psi)``.
    """
    model = tenpy_qubit_model(H)
    psi = _generic_product_state(model)
    options = {
        "mixer": True,
        "trunc_params": {"chi_max": chi_max, "svd_min": svd_min},
        "max_E_err": max_E_err,
        "max_sweeps": max_sweeps,
    }
    kwargs = {} if orthogonal_to is None else {"orthogonal_to": orthogonal_to}
    info = dmrg.run(psi, model, options, **kwargs)
    return float(info["E"]), psi, info


def dmrg_lowest_two(
    H: SpinHamiltonian, chi_max: int, svd_min: float, max_E_err: float, max_sweeps: int
) -> tuple[float, float]:
    """(E0, E1): ground state and lowest state orthogonal to it.

    E1 - E0 is the gap Delta_sp only if the ground state is unique; for a (quasi-)degenerate
    ground-state manifold E1 belongs to the manifold and E1 - E0 ~ 0.
    """
    e0, psi0, _ = dmrg_ground_state(H, chi_max, svd_min, max_E_err, max_sweeps)
    e1, _, _ = dmrg_ground_state(H, chi_max, svd_min, max_E_err, max_sweeps, orthogonal_to=[psi0])
    return e0, e1


def dmrg_spectral_norm(H: SpinHamiltonian, chi_max: int, svd_min: float, max_E_err: float, max_sweeps: int) -> float:
    """||H_S|| = max(|E_min(H)|, |E_min(-H)|) from two DMRG runs."""
    e_min, _, _ = dmrg_ground_state(H, chi_max, svd_min, max_E_err, max_sweeps)
    e_min_neg, _, _ = dmrg_ground_state(H.scaled(-1.0), chi_max, svd_min, max_E_err, max_sweeps)
    return float(max(abs(e_min), abs(e_min_neg)))
