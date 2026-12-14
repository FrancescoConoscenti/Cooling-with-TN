"""Exact dense simulation of the cooling protocol, for validation at small N.

Register: N merged sites in MPS order. As a 2N-qubit register in numpy ``kron`` order
the qubits are [s_0, m_0, s_1, m_1, ...] (system qubit of site i = qubit 2i, its meter =
qubit 2i + 1), so the local index of site i is 2 s_i + m_i, exactly as in ``sites.py``.
Pure states have dimension 4**N (use N <= 6); dense propagators and system density
matrices per schedule are affordable up to N = 5 (about 3 s per collision at N = 5). Sites that are not in ``meter_sites`` keep a frozen meter in
|down> (zero splitting, no coupling).

Contents:
- Pauli strings and Hamiltonians on the system register (2**N) and merged register (4**N);
- one collision (paper 1, Eqs. 1, 23, 24; paper 2, Eqs. 1-3):
      H_tot = H_S + sum_j (omega_j / 2) tau_z,j + sum_j sum_ab K_j[a, b] sigma_a,j tau_b,j ;
- the meter reset R[rho] = Tr_M[rho] (x) |down><down|: Born-rule unravelling for
  trajectories and the exact channel;
- the system channel rho_S -> Tr_M[U (rho_S (x) |down..><down..|) U^dagger] (paper 1,
  Eq. 2), its weighted average over sampled parameters (Eq. 3) and its fixed point;
- one density matrix per random schedule (the procedure of the reference implementation),
  and its observables: excess energy, populations of the energy levels and of the S^z sectors;
- exact and asymptotic single-qubit results of paper 1 (Sec. II, App. C).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.special import itj0y0

from .models import SpinHamiltonian
from .sampling import SamplingConfig, isotropic_quadrature
from .sites import AXES, DOWN, INITIAL_LABEL, METER_UP_PROJECTOR, PAULI, RESET_FLIP, RESET_KEEP, STATE_LABELS

# ----------------------------------------------------------------------------------------
# Operators and Hamiltonians
# ----------------------------------------------------------------------------------------


def pauli_string(paulis: Mapping[int, str], n_qubits: int) -> sp.csr_matrix:
    """Sparse kron product with ``paulis[q]`` on qubit q and the identity elsewhere."""
    for q in paulis:
        if not 0 <= q < n_qubits:
            raise ValueError(f"qubit {q} outside register of {n_qubits} qubits")
    out = sp.csr_matrix(PAULI[paulis.get(0, "I")])
    for q in range(1, n_qubits):
        out = sp.kron(out, sp.csr_matrix(PAULI[paulis.get(q, "I")]), format="csr")
    return out


def system_hamiltonian(H: SpinHamiltonian) -> sp.csr_matrix:
    """H_S on the system register (dimension 2**N, qubit i = site i)."""
    out = sp.csr_matrix((2**H.N, 2**H.N), dtype=complex)
    for t in H.terms:
        out = out + t.coef * pauli_string(dict(t.ops), H.N)
    return out


def spectrum(H: SpinHamiltonian) -> np.ndarray:
    """All eigenvalues of H_S on the system register, ascending (dense diagonalization, small N)."""
    return np.linalg.eigvalsh(system_hamiltonian(H).toarray())


def all_up_system_state(N: int) -> np.ndarray:
    """All system spins up as a vector on the system register (index 0 in kron order, up = 0)."""
    psi = np.zeros(2**N)
    psi[0] = 1.0
    return psi


def merged_system_hamiltonian(H: SpinHamiltonian) -> sp.csr_matrix:
    """H_S (x) 1_meters on the merged register (dimension 4**N)."""
    out = sp.csr_matrix((4**H.N, 4**H.N), dtype=complex)
    for t in H.terms:
        out = out + t.coef * pauli_string({2 * s: p for s, p in t.ops}, 2 * H.N)
    return out


def _check_meter_sites(N: int, meter_sites: Sequence[int]) -> tuple[int, ...]:
    sites = tuple(int(j) for j in meter_sites)
    if len(set(sites)) != len(sites) or not all(0 <= j < N for j in sites):
        raise ValueError(f"invalid meter sites {meter_sites} for N = {N}")
    return sites


def meter_operators(N: int, meter_sites: Sequence[int]) -> tuple[list[sp.csr_matrix], list[list[list[sp.csr_matrix]]]]:
    """Operators multiplying the random parameters on the merged register.

    Returns ``tau_z[j]`` (meter of site meter_sites[j]) and ``coupling[j][a][b]`` =
    sigma_a (x) tau_b on that site, with a, b indexing ``AXES`` = (X, Y, Z). Cached: the
    returned matrices are shared between calls and must not be modified in place.
    """
    return _meter_operators_cached(N, _check_meter_sites(N, meter_sites))


@lru_cache(maxsize=32)
def _meter_operators_cached(N: int, sites: tuple[int, ...]):
    tau_z = [pauli_string({2 * s + 1: "Z"}, 2 * N) for s in sites]
    coupling = [[[pauli_string({2 * s: pa, 2 * s + 1: pb}, 2 * N) for pb in AXES] for pa in AXES] for s in sites]
    return tau_z, coupling


@lru_cache(maxsize=8)
def _dense_meter_basis(N: int, sites: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Dense tau_z (k, D, D) and sigma_a tau_b (k, 3, 3, D, D) for the batched builder (read-only)."""
    if 4**N > 1024:
        raise ValueError(f"dense collision Hamiltonians are meant for N <= 5, got N = {N}; use collision_hamiltonian")
    tau_z, coupling = _meter_operators_cached(N, sites)
    Z = np.stack([t.toarray() for t in tau_z])
    C = np.stack([[[c.toarray() for c in row] for row in site] for site in coupling])
    Z.setflags(write=False)
    C.setflags(write=False)
    return Z, C


def collision_hamiltonian(
    H_S_merged: sp.csr_matrix, N: int, meter_sites: Sequence[int], omega_M: np.ndarray, K: np.ndarray
) -> sp.csr_matrix:
    """Sparse H_tot for one collision; omega_M has shape (k,), K shape (k, 3, 3)."""
    omega_M = np.asarray(omega_M, dtype=float)
    K = np.asarray(K, dtype=float)
    k = len(meter_sites)
    if omega_M.shape != (k,) or K.shape != (k, 3, 3):
        raise ValueError(f"expected omega_M {(k,)} and K {(k, 3, 3)}, got {omega_M.shape}, {K.shape}")
    if np.any(omega_M < 0):
        raise ValueError("meter splittings must be non-negative")
    tau_z, coupling = meter_operators(N, meter_sites)
    H = H_S_merged.copy()
    for j in range(k):
        H = H + 0.5 * omega_M[j] * tau_z[j]
        for a in range(3):
            for b in range(3):
                if K[j, a, b] != 0:
                    H = H + K[j, a, b] * coupling[j][a][b]
    return H.tocsr()


def collision_hamiltonians_dense(
    H_S_merged: sp.csr_matrix, N: int, meter_sites: Sequence[int], omega_M: np.ndarray, K: np.ndarray
) -> np.ndarray:
    """Dense batch of H_tot; omega_M has shape (n, k), K shape (n, k, 3, 3); returns (n, D, D).

    Same operators as ``collision_hamiltonian`` (checked by a test); for small N only.
    """
    omega_M = np.asarray(omega_M, dtype=float)
    K = np.asarray(K, dtype=float)
    k = len(meter_sites)
    if omega_M.ndim != 2 or omega_M.shape[1] != k or K.shape != omega_M.shape + (3, 3):
        raise ValueError(f"expected omega_M (n, {k}) and K (n, {k}, 3, 3), got {omega_M.shape}, {K.shape}")
    if np.any(omega_M < 0):
        raise ValueError("meter splittings must be non-negative")
    Z, C = _dense_meter_basis(N, _check_meter_sites(N, meter_sites))  # (k, D, D), (k, 3, 3, D, D)
    H0 = H_S_merged.toarray()
    return H0[None] + 0.5 * np.einsum("nj,jde->nde", omega_M, Z) + np.einsum("njab,jabde->nde", K, C)


# ----------------------------------------------------------------------------------------
# States
# ----------------------------------------------------------------------------------------


def product_state(labels: Sequence[str]) -> np.ndarray:
    """Merged-register product state with ``labels[i]`` (from ``STATE_LABELS``) on site i."""
    psi = np.ones(1, dtype=complex)
    for lab in labels:
        local = np.zeros(4, dtype=complex)
        local[STATE_LABELS.index(lab)] = 1.0
        psi = np.kron(psi, local)
    return psi


def initial_state(N: int) -> np.ndarray:
    """All system spins up, all meters in |down> (paper 1, Fig. 6; paper 2, Fig. 4)."""
    return product_state([INITIAL_LABEL] * N)


def embed_system_state(psi_S: np.ndarray, N: int) -> np.ndarray:
    """psi_S (x) |down ... down>_M on the merged register."""
    psi_S = np.asarray(psi_S, dtype=complex)
    if psi_S.shape != (2**N,):
        raise ValueError(f"system state must have shape {(2**N,)}, got {psi_S.shape}")
    full = np.zeros((2,) * (2 * N), dtype=complex)
    full[tuple(slice(None) if q % 2 == 0 else DOWN for q in range(2 * N))] = psi_S.reshape((2,) * N)
    return full.reshape(-1)


def _system_meter_matrix(psi: np.ndarray, N: int) -> np.ndarray:
    """Reshape a merged-register vector into a (2**N system) x (2**N meters) matrix."""
    T = np.asarray(psi).reshape((2,) * (2 * N))
    return T.transpose(list(range(0, 2 * N, 2)) + list(range(1, 2 * N, 2))).reshape(2**N, 2**N)


def system_density_matrix(psi: np.ndarray, N: int) -> np.ndarray:
    """rho_S = Tr_M |psi><psi| for a merged-register pure state."""
    A = _system_meter_matrix(psi, N)
    return A @ A.conj().T


def reduce_to_system(rho: np.ndarray, N: int) -> np.ndarray:
    """rho_S = Tr_M rho for a merged-register density matrix."""
    D = 4**N
    if rho.shape != (D, D):
        raise ValueError(f"expected shape {(D, D)}, got {rho.shape}")
    perm = list(range(0, 2 * N, 2)) + list(range(1, 2 * N, 2))
    R = rho.reshape((2,) * (4 * N)).transpose(perm + [2 * N + p for p in perm])
    return np.einsum("imjm->ij", R.reshape(2**N, 2**N, 2**N, 2**N))


def expectation(op: sp.spmatrix | np.ndarray, psi: np.ndarray) -> float:
    """<psi|op|psi> for a Hermitian op (imaginary part checked to vanish)."""
    val = np.vdot(psi, op @ psi)
    if abs(val.imag) > 1e-10 * max(1.0, abs(val.real)):
        raise ValueError(f"expectation value has imaginary part {val.imag}")
    return float(val.real)


# ----------------------------------------------------------------------------------------
# Time evolution and meter reset
# ----------------------------------------------------------------------------------------


def evolve(H_tot: sp.spmatrix, psi: np.ndarray, t: float) -> np.ndarray:
    """exp(-i H_tot t) psi (scipy expm_multiply, accurate to about machine precision)."""
    return expm_multiply(-1j * t * H_tot, psi)


def propagators(H: np.ndarray, t: float) -> np.ndarray:
    """U = exp(-i H t) for a dense Hermitian matrix or a batch (..., D, D), via eigh."""
    E, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * E * t)[..., None, :]) @ np.swapaxes(V.conj(), -1, -2)


def _apply_local(psi_t: np.ndarray, op: np.ndarray, site: int) -> np.ndarray:
    """Apply a 4x4 operator to axis ``site`` of a (4,)*N tensor."""
    return np.moveaxis(np.tensordot(op, psi_t, axes=([1], [site])), 0, site)


def meter_up_probabilities(psi: np.ndarray, N: int, meter_sites: Sequence[int]) -> np.ndarray:
    """<P_up> of each meter in ``meter_sites`` for a normalized merged-register state."""
    T = psi.reshape((4,) * N)
    return np.array([np.vdot(T, _apply_local(T, METER_UP_PROJECTOR, j)).real for j in meter_sites])


def measure_and_reset_meters(
    psi: np.ndarray, N: int, meter_sites: Sequence[int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Born-rule unravelling of the reset R[rho] = Tr_M[rho] (x) |down><down| on each meter.

    For each meter in turn: measure tau_z (outcome up with probability p_up); outcome
    down -> apply 1 (x) |down><down|, outcome up -> apply 1 (x) |down><up| (= tau_x after
    the projection); renormalize. Averaging over outcomes reproduces the reset channel
    exactly. Returns the new state and the outcomes (1 = meter was up).
    """
    sites = _check_meter_sites(N, meter_sites)
    norm = np.linalg.norm(psi)
    # Sparse propagation (expm_multiply) over ||H_tot|| t_M ~ 3000 (N = 6) keeps the norm only to
    # ~1e-10; a real error (non-unitary step) would be far larger. The reset below renormalizes.
    if abs(norm - 1.0) > 1e-8:
        raise ValueError(f"state must be normalized, norm = {norm}")
    T = psi.reshape((4,) * N)
    outcomes = np.zeros(len(sites), dtype=int)
    for idx, j in enumerate(sites):
        p_up = np.vdot(T, _apply_local(T, METER_UP_PROJECTOR, j)).real
        if rng.random() < p_up:
            T = _apply_local(T, RESET_FLIP, j) / np.sqrt(p_up)
            outcomes[idx] = 1
        else:
            T = _apply_local(T, RESET_KEEP, j) / np.sqrt(1.0 - p_up)
    return T.reshape(-1), outcomes


def reset_channel(rho: np.ndarray, N: int, meter_sites: Sequence[int]) -> np.ndarray:
    """Exact reset channel sum_k K_k rho K_k^dagger (K = RESET_KEEP, RESET_FLIP) on each meter."""
    sites = _check_meter_sites(N, meter_sites)
    R = rho.reshape((4,) * (2 * N))
    for j in sites:
        out = np.zeros_like(R)
        for Kk in (RESET_KEEP, RESET_FLIP):
            tmp = _apply_local(R, Kk, j)  # ket index j
            out += np.moveaxis(np.tensordot(Kk.conj(), tmp, axes=([1], [N + j])), 0, N + j)  # bra index
        R = out
    return R.reshape(4**N, 4**N)


def trajectory_collision(
    psi: np.ndarray,
    H_S_merged: sp.csr_matrix,
    N: int,
    meter_sites: Sequence[int],
    omega_M: np.ndarray,
    K: np.ndarray,
    t_M: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """One collision of a pure-state trajectory: evolve for t_M, then measure-and-reset the meters."""
    p_up = meter_up_probabilities(psi, N, range(N))
    if np.any(p_up > 1e-12):
        raise ValueError(f"meters must start in |down>, found P(up) = {p_up}")
    H_tot = collision_hamiltonian(H_S_merged, N, meter_sites, omega_M, K)
    return measure_and_reset_meters(evolve(H_tot, psi, t_M), N, meter_sites, rng)


# ----------------------------------------------------------------------------------------
# System channel, averaged map and fixed point
# ----------------------------------------------------------------------------------------


def meters_down_columns(N: int) -> np.ndarray:
    """Merged-register indices of the basis states with every meter in |down>, in system order."""
    return np.array([np.flatnonzero(embed_system_state(np.eye(2**N)[s], N))[0] for s in range(2**N)])


def kraus_from_columns(U_cols: np.ndarray, N: int) -> np.ndarray:
    """Kraus operators K_m = <m|_M U |down..>_M from the columns of U with all meters down.

    ``U_cols`` has shape (..., 4**N, 2**N); returns shape (..., 2**N, 2**N meters, 2**N).
    """
    batch = U_cols.shape[:-2]
    perm = list(range(0, 2 * N, 2)) + list(range(1, 2 * N, 2))
    T = U_cols.reshape(batch + (2,) * (2 * N) + (2**N,))
    nb = len(batch)
    T = T.transpose(list(range(nb)) + [nb + p for p in perm] + [nb + 2 * N])
    return T.reshape(batch + (2**N, 2**N, 2**N))


def system_superoperator(kraus: np.ndarray) -> np.ndarray:
    """Liouville matrix S of rho -> sum_m K_m rho K_m^dagger, row-major vec: vec(rho)[i d + j] = rho[i, j].

    ``kraus`` has shape (..., d, n_m, d) (output, Kraus index, input); returns (..., d*d, d*d).
    """
    d = kraus.shape[-1]
    S = np.einsum("...imk,...jml->...ijkl", kraus, kraus.conj())
    return S.reshape(kraus.shape[:-3] + (d * d, d * d))


def collision_superoperators(H_batch: np.ndarray, t: float, N: int) -> np.ndarray:
    """Per-realization system superoperators of one collision of duration t (meters start in |down>).

    ``H_batch`` (n, 4**N, 4**N); returns (n, 4**N, 4**N) acting on vec(rho_S). For a qubit,
    S[:, 3, 0] is the probability up -> down and S[:, 0, 3] the probability down -> up.
    """
    U = propagators(H_batch, t)
    return system_superoperator(kraus_from_columns(U[..., meters_down_columns(N)], N))


def channel_trajectory(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    omega_M: np.ndarray,
    K: np.ndarray,
    t_M: float,
    rho_S0: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    """System density matrix after each collision of one random schedule (paper 1, Eq. 4).

    rho_S(n) = V(r_n) ... V(r_1) rho_S(0) for the draws ``omega_M`` (n, k) and ``K`` (n, k, 3, 3);
    each collision starts with all meters in |down>, since they are reset after every collision.
    This is the procedure of the reference implementation (one density matrix per random
    schedule, averaged over schedules afterwards). Superoperators are computed in batches of
    ``chunk_size`` collisions. Returns shape (n + 1, 2**N, 2**N); entry 0 is ``rho_S0``.
    """
    N = H.N
    d = 2**N
    omega_M = np.asarray(omega_M, dtype=float)
    K = np.asarray(K, dtype=float)
    n = omega_M.shape[0]
    if rho_S0.shape != (d, d) or abs(np.trace(rho_S0) - 1.0) > 1e-12:
        raise ValueError(f"rho_S0 must be a normalized ({d}, {d}) density matrix")
    if K.shape[0] != n:
        raise ValueError(f"{n} splittings but {K.shape[0]} coupling sets")
    Hm = merged_system_hamiltonian(H)
    rhos = np.empty((n + 1, d, d), dtype=complex)
    rhos[0] = rho_S0
    vec = np.asarray(rho_S0, dtype=complex).reshape(-1)
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        S = collision_superoperators(collision_hamiltonians_dense(Hm, N, meter_sites, omega_M[sl], K[sl]), t_M, N)
        for j, S_j in enumerate(S):
            vec = S_j @ vec
            rhos[start + j + 1] = vec.reshape(d, d)
    return rhos


def averaged_system_channels(H_batch: np.ndarray, weights: np.ndarray, t_values: Sequence[float], N: int) -> np.ndarray:
    """sum_n weights[n] S_n(t) for each t in ``t_values`` (paper 1, Eq. 3, as a quadrature).

    ``H_batch`` (n, 4**N, 4**N) are collision Hamiltonians for n parameter samples, all
    meters start in |down>. One eigendecomposition serves all interaction times. The result
    is linear in ``weights``, so a large batch can be split in chunks and the results summed.
    Returns shape (len(t_values), 4**N, 4**N) acting on the system density matrix (2**N).
    """
    weights = np.asarray(weights, dtype=float)
    if weights.shape != H_batch.shape[:1]:
        raise ValueError(f"weights shape {weights.shape} does not match batch {H_batch.shape[:1]}")
    E, V = np.linalg.eigh(H_batch)
    cols = meters_down_columns(N)
    Vc_dag = np.swapaxes(V[:, cols, :].conj(), -1, -2)  # (n, D, 2**N)
    out = []
    for t in t_values:
        U_cols = (V * np.exp(-1j * E * t)[:, None, :]) @ Vc_dag  # (n, D, 2**N)
        S = system_superoperator(kraus_from_columns(U_cols, N))
        out.append(np.einsum("n,nab->ab", weights, S))
    return np.array(out)


def channel_fixed_point(S: np.ndarray, tol: float) -> np.ndarray:
    """Unique fixed point rho of the Liouville matrix S (eigenvalue 1), as a density matrix.

    Raises if no eigenvalue is within ``tol`` of 1, if the fixed point is not unique
    (a second eigenvalue within ``tol`` of 1, e.g. a symmetry-protected subspace), or if
    the result is not a valid density matrix within ``tol``.
    """
    evals, evecs = np.linalg.eig(S)
    order = np.argsort(np.abs(evals - 1.0))
    if abs(evals[order[0]] - 1.0) > tol:
        raise ValueError(f"no eigenvalue 1: closest is {evals[order[0]]}")
    if len(evals) > 1 and abs(evals[order[1]] - 1.0) <= tol:
        raise ValueError(f"fixed point not unique: eigenvalues {evals[order[:2]]}")
    d = int(round(np.sqrt(S.shape[0])))
    rho = evecs[:, order[0]].reshape(d, d)
    rho = rho / np.trace(rho)
    if np.max(np.abs(rho - rho.conj().T)) > tol:
        raise ValueError("fixed point is not Hermitian")
    rho = 0.5 * (rho + rho.conj().T)
    if np.linalg.eigvalsh(rho).min() < -tol:
        raise ValueError("fixed point is not positive semidefinite")
    return rho


def sample_averaged_maps(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    omega_M: np.ndarray,
    K: np.ndarray,
    t_values: Sequence[float],
    chunk_size: int,
) -> np.ndarray:
    """Equal-weight average of the one-collision system maps over parameter samples (paper 1, Eq. 3).

    ``omega_M`` (n, k) and ``K`` (n, k, 3, 3) are n samples of the reset parameters (random or
    quasi-random); returns the averaged Liouville matrices, shape (len(t_values), 4**N, 4**N).
    """
    omega_M = np.asarray(omega_M, dtype=float)
    n = omega_M.shape[0]
    Hm = merged_system_hamiltonian(H)
    S = np.zeros((len(t_values), 4**H.N, 4**H.N), dtype=complex)
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        Hb = collision_hamiltonians_dense(Hm, H.N, meter_sites, omega_M[sl], K[sl])
        S += averaged_system_channels(Hb, np.full(Hb.shape[0], 1.0 / n), t_values, H.N)
    return S


def stationary_excess_energies(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    cfg: SamplingConfig,
    t_values: Sequence[float],
    m_log2: int,
    seed: int,
    chunk_size: int,
) -> np.ndarray:
    """E_S(rho_inf) = Tr[(H_S - E0) rho_inf] of the averaged map for each t in ``t_values``.

    The averaged map is estimated with 2**m_log2 scrambled Sobol samples of the reset
    parameters (quasi-Monte Carlo); different ``seed`` values give independent estimates.
    For N <= 4 (dense collision Hamiltonians).
    """
    from .sampling import reset_parameters_from_unit, sobol_unit_samples, unit_dimension

    k = len(meter_sites)
    u = sobol_unit_samples(unit_dimension(cfg, k), m_log2, seed)
    omega, K = reset_parameters_from_unit(u, cfg, k)
    S = sample_averaged_maps(H, meter_sites, omega, K, t_values, chunk_size)
    Hs = system_hamiltonian(H).toarray()
    E0 = np.linalg.eigvalsh(Hs)[0]
    return np.array([np.trace(channel_fixed_point(S_t, tol=1e-9) @ Hs).real - E0 for S_t in S])


def single_site_weights(
    H: SpinHamiltonian, psi: np.ndarray, sites: Sequence[int], degeneracy_tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """Energy levels of H_S reached from the system state psi by one single-site Pauli operator.

    Returns the level energies (ascending; degenerate eigenvalues within ``degeneracy_tol`` form one
    level) and, for each level A, the weight W_A = sum_{i in sites} sum_{a = x, y, z} ||P_A sigma_a,i psi||^2,
    with P_A the projector on level A. The weights add up to 3 len(sites). A meter on site i can drive
    a transition from psi to level A in one collision only if W_A > 0 (selection rule).
    """
    E, V = np.linalg.eigh(system_hamiltonian(H).toarray())
    level = np.concatenate([[0], np.cumsum(np.diff(E) > degeneracy_tol)])
    energies = np.array([E[level == k].mean() for k in range(level[-1] + 1)])
    weights = np.zeros(energies.size)
    for i in sites:
        for a in AXES:
            amp = V.conj().T @ (pauli_string({i: a}, H.N) @ np.asarray(psi))
            weights += np.bincount(level, weights=np.abs(amp) ** 2, minlength=energies.size)
    return energies, weights


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """(1/2) || rho - sigma ||_1 for Hermitian matrices."""
    return float(0.5 * np.abs(np.linalg.eigvalsh(rho - sigma)).sum())


def schedule_states(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    cfg: SamplingConfig,
    t_M: float,
    n_coll: int,
    seed: int | np.random.SeedSequence | np.random.Generator,
    chunk_size: int,
) -> np.ndarray:
    """System density matrix after each collision of one random schedule (the reference procedure).

    The procedure of the reference implementation (code/reference/): all system spins up, meters
    in |down>; every collision draws its parameters with ``sampling.draw_reset`` from
    ``default_rng(seed)`` (a Generator is used as it is, so several schedules can share one stream,
    as in the reference), evolves system and meters exactly for t_M and resets the meters with
    the unconditional channel (no measurement outcome is sampled). Returns shape
    (n_coll + 1, 2**N, 2**N); entry 0 is the initial state.
    """
    from .sampling import draw_schedule

    rng = np.random.default_rng(seed)
    omega, K = draw_schedule(rng, cfg, len(meter_sites), n_coll)
    d = 2**H.N
    rho0 = np.zeros((d, d), dtype=complex)
    rho0[0, 0] = 1.0  # all system spins up
    return channel_trajectory(H, meter_sites, omega, K, t_M, rho0, chunk_size)


def excess_energies(H: SpinHamiltonian, rhos: np.ndarray) -> np.ndarray:
    """Tr[H_S rho] - E0 for each system density matrix in ``rhos`` (shape (n, 2**N, 2**N))."""
    Hs = system_hamiltonian(H).toarray()
    E0 = np.linalg.eigvalsh(Hs)[0]
    return np.einsum("nij,ji->n", rhos, Hs).real - E0


def schedule_excess_energies(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    cfg: SamplingConfig,
    t_M: float,
    n_coll: int,
    seed: int | np.random.SeedSequence | np.random.Generator,
    chunk_size: int,
) -> np.ndarray:
    """Excess energy Tr[H_S rho] - E0 after each collision of one random schedule (``schedule_states``)."""
    return excess_energies(H, schedule_states(H, meter_sites, cfg, t_M, n_coll, seed, chunk_size))


def schedule_observables(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    cfg: SamplingConfig,
    t_M: float,
    n_coll: int,
    seed: int | np.random.SeedSequence,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One random schedule with one density matrix (as the reference implementation, paper 1 Fig. 5).

    Same schedule as ``schedule_states``. Returns the excess energy Tr[H_S rho] - E0 and the
    trace distance to the ground state after each collision (arrays of length n_coll + 1).
    Requires a unique ground state.
    """
    rhos = schedule_states(H, meter_sites, cfg, t_M, n_coll, seed, chunk_size)
    Hs = system_hamiltonian(H).toarray()
    E, V = np.linalg.eigh(Hs)
    if E[1] - E[0] < 1e-9:
        raise ValueError("ground state is degenerate: the trace distance to it is not defined")
    rho_gs = np.outer(V[:, 0], V[:, 0].conj())
    energies = np.einsum("nij,ji->n", rhos, Hs).real - E[0]
    distances = np.array([trace_distance(r, rho_gs) for r in rhos])
    return energies, distances


def level_populations(H: SpinHamiltonian, rhos: np.ndarray, degeneracy_tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Populations Tr[P_A rho] of the energy levels A of H_S for each density matrix in ``rhos``.

    Degenerate eigenvalues within ``degeneracy_tol`` form one level (as in ``single_site_weights``).
    Returns the level energies (ascending) and the populations, shape (n, n_levels).
    """
    E, V = np.linalg.eigh(system_hamiltonian(H).toarray())
    level = np.concatenate([[0], np.cumsum(np.diff(E) > degeneracy_tol)])
    energies = np.array([E[level == k].mean() for k in range(level[-1] + 1)])
    diag = np.einsum("ia,nij,ja->na", V.conj(), rhos, V).real  # <a|rho|a> for each eigenvector a
    pops = np.zeros((rhos.shape[0], energies.size))
    for k in range(energies.size):
        pops[:, k] = diag[:, level == k].sum(axis=1)
    return energies, pops


def sz_sector_populations(rhos: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """Populations of the sectors of S^z_tot = (1/2) sum_i sigma_z,i for system density matrices ``rhos``.

    System basis in numpy kron order with up = 0, so S^z of basis state s is N/2 minus the number
    of set bits of s. Returns the values of S^z (descending, N/2 ... -N/2) and the populations,
    shape (n, N + 1).
    """
    d = 2**N
    if rhos.shape[1:] != (d, d):
        raise ValueError(f"expected density matrices of shape ({d}, {d}), got {rhos.shape[1:]}")
    n_down = np.array([bin(s).count("1") for s in range(d)])
    diag = np.einsum("nii->ni", rhos).real
    pops = np.stack([diag[:, n_down == k].sum(axis=1) for k in range(N + 1)], axis=1)
    return N / 2 - np.arange(N + 1), pops


def pure_trajectory_energies(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    cfg: SamplingConfig,
    t_M: float,
    n_coll: int,
    seed: int | np.random.SeedSequence,
) -> np.ndarray:
    """Excess energy <H_S> - E0 after each collision of one pure-state trajectory (length n_coll + 1).

    Random schedule from ``sampling.draw_reset`` and Born-rule measure-and-reset of the meters,
    both drawn from ``default_rng(seed)``; sparse propagation on the merged register (N <= 6).
    The average over trajectories equals the average over schedules of the density matrix.
    """
    from .sampling import draw_reset

    rng = np.random.default_rng(seed)
    N = H.N
    Hm = merged_system_hamiltonian(H)
    E0 = np.linalg.eigvalsh(system_hamiltonian(H).toarray())[0]
    psi = initial_state(N)
    energies = [expectation(Hm, psi) - E0]
    for _ in range(n_coll):
        omega, K = draw_reset(rng, cfg, len(meter_sites))
        psi, _ = trajectory_collision(psi, Hm, N, meter_sites, omega, K, t_M, rng)
        energies.append(expectation(Hm, psi) - E0)
    return np.array(energies)


def pure_trajectory(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    cfg: SamplingConfig,
    t_M: float,
    n_coll: int,
    seed: int | np.random.SeedSequence,
    psi0_system: np.ndarray,
) -> dict:
    """One pure-state trajectory from the system state psi0_system (vector on the system register; meters down).

    Same random stream as ``pure_trajectory_energies`` (draws of a collision, then one number per meter), which is
    the case psi0_system = all spins up. Returns 'energy' <H_S> - E0 (n_coll + 1), 'system_states' after each reset
    (n_coll + 1, 2**N; after a reset the meters are down, so the system state is pure) and 'outcomes' (n_coll, k).
    """
    from .sampling import draw_reset

    rng = np.random.default_rng(seed)
    N = H.N
    psi0_system = np.asarray(psi0_system, dtype=complex)
    if psi0_system.shape != (2**N,) or abs(np.linalg.norm(psi0_system) - 1.0) > 1e-12:
        raise ValueError("psi0_system must be a normalized vector of length 2**N")
    Hm = merged_system_hamiltonian(H)
    E0 = np.linalg.eigvalsh(system_hamiltonian(H).toarray())[0]
    cols = meters_down_columns(N)
    psi = embed_system_state(psi0_system, N)
    energies, states, outcomes = [expectation(Hm, psi) - E0], [psi[cols]], []
    for _ in range(n_coll):
        omega, K = draw_reset(rng, cfg, len(meter_sites))
        psi, out = trajectory_collision(psi, Hm, N, meter_sites, omega, K, t_M, rng)
        energies.append(expectation(Hm, psi) - E0)
        states.append(psi[cols])
        outcomes.append(out)
    return {
        "energy": np.array(energies),
        "system_states": np.array(states),
        "outcomes": np.array(outcomes, dtype=int).reshape(n_coll, len(meter_sites)),
    }


# ----------------------------------------------------------------------------------------
# Single qubit: exact and asymptotic results of paper 1 (H_S = (omega_S/2) sigma_z)
# ----------------------------------------------------------------------------------------


def qubit_quadrature(
    gamma: float, t_max: float, omega_min: float, omega_max: float, theta_cap: int, refine: int
) -> tuple[int, np.ndarray, np.ndarray]:
    """Quadrature for the averaged qubit map up to interaction time ``t_max``.

    Midpoint nodes in omega_M, 4 per oscillation period 2 pi / t_max (at least 400); Gauss-Legendre
    nodes in cos(theta), about 0.7 gamma t_max (at least 16, a multiple of 8, at most ``theta_cap``),
    because Rabi oscillations make the integrand oscillate in theta; 3 values of phi, which are exact
    for the qubit (the phi dependence has Fourier modes |k| <= 2). ``refine`` multiplies both node
    counts (convergence checks). Returns (n_omega, directions, direction_weights).
    """
    n_omega = refine * max(400, int(np.ceil(4 * (omega_max - omega_min) * t_max / (2 * np.pi))))
    n_theta = refine * int(min(theta_cap, max(16, 8 * np.ceil(0.7 * gamma * t_max / 8))))
    directions, weights = isotropic_quadrature(n_theta, 3)
    return n_omega, directions, weights


def qubit_averaged_maps(
    gamma: float,
    t_values: Sequence[float],
    omega_min: float,
    omega_max: float,
    n_omega: int,
    directions: np.ndarray,
    direction_weights: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    """Exact averaged one-collision map of one qubit (paper 1, Eq. 3) as superoperators, shape (len(t_values), 4, 4).

    H_S = (omega_S / 2) sigma_z with omega_S = 1 (the unit), coupling (gamma/2)(n.sigma) tau_x,
    omega_M uniform on [omega_min, omega_max] (midpoint rule with ``n_omega`` nodes), directions
    n from a quadrature (``directions`` (m, 3), ``direction_weights`` summing to 1; a single
    direction (1, 0, 0) gives the XX coupling). Every realization is propagated with its exact
    4x4 collision Hamiltonian; the only approximation is the quadrature, which must resolve the
    oscillation period 2 pi / t in omega_M (check convergence in ``n_omega`` and in the direction
    quadrature). Row-major vec(rho): index 0 = rho_up,up, 1 = rho_up,down, 2 = rho_down,up,
    3 = rho_down,down.
    """
    from .models import single_qubit
    from .sampling import isotropic_coupling_matrices

    direction_weights = np.asarray(direction_weights, dtype=float)
    if not np.isclose(direction_weights.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("direction weights must sum to 1")
    omega_M = omega_min + (np.arange(n_omega) + 0.5) * (omega_max - omega_min) / n_omega
    om = np.repeat(omega_M, len(directions))
    dirs = np.tile(directions, (n_omega, 1))
    w = np.tile(direction_weights, n_omega) / n_omega
    Hm = merged_system_hamiltonian(single_qubit(1.0))
    S = np.zeros((len(t_values), 4, 4), dtype=complex)
    for start in range(0, om.size, chunk_size):
        sl = slice(start, start + chunk_size)
        K = isotropic_coupling_matrices(dirs[sl], gamma)
        Hb = collision_hamiltonians_dense(Hm, 1, [0], om[sl, None], K[:, None])
        S += averaged_system_channels(Hb, w[sl], t_values, 1)
    return S


def qubit_cooling_heating(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cooling C = P(down <- up) and heating H = P(up <- down) per collision from qubit superoperators (..., 4, 4).

    For the averaged map with directions averaged over at least 3 equally spaced phi, populations are not
    coupled to coherences, and the populations evolve by the Markov matrix [[1 - C, H], [C, 1 - H]].
    """
    S = np.asarray(S)
    return S[..., 3, 0].real, S[..., 0, 3].real


def qubit_steady_state_energies(
    gamma: float,
    t_values: Sequence[float],
    omega_min: float,
    omega_max: float,
    n_omega: int,
    directions: np.ndarray,
    direction_weights: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    """Exact stationary excess energy E_S(rho_inf) / omega_S of one qubit (paper 1, Fig. 2).

    Fixed point of the averaged map of ``qubit_averaged_maps`` (same arguments); E_S = Tr[(H_S - E0) rho]
    = rho_up,up (Eq. 9). Returns an array over ``t_values``.
    """
    S = qubit_averaged_maps(gamma, t_values, omega_min, omega_max, n_omega, directions, direction_weights, chunk_size)
    return np.array([channel_fixed_point(S_t, tol=1e-9)[0, 0].real for S_t in S])


def qubit_xx_transition_probability(detuning: np.ndarray, gamma: float, t_M: float) -> np.ndarray:
    """F_{t_M}(x; gamma) = gamma^2 / (gamma^2 + x^2) sin^2(t_M sqrt(gamma^2 + x^2) / 2), paper 1 Eq. (C37).

    Exact Rabi probability of one 2x2 block of the XX coupling H_SM = (gamma/2) sigma_x tau_x.
    """
    x = np.asarray(detuning, dtype=float)
    nu = np.sqrt(gamma**2 + x**2)
    return gamma**2 / nu**2 * np.sin(0.5 * nu * t_M) ** 2


def qubit_xx_cooling_probability(omega_M: np.ndarray, omega_S: float, gamma: float, t_M: float) -> np.ndarray:
    """C(omega_M) = F(omega_M - |omega_S|): excited -> ground in one collision, paper 1 Eq. (C38)."""
    return qubit_xx_transition_probability(np.asarray(omega_M) - abs(omega_S), gamma, t_M)


def qubit_xx_heating_probability(omega_M: np.ndarray, omega_S: float, gamma: float, t_M: float) -> np.ndarray:
    """H(omega_M) = F(omega_M + |omega_S|): ground -> excited in one collision, paper 1 Eq. (C39)."""
    return qubit_xx_transition_probability(np.asarray(omega_M) + abs(omega_S), gamma, t_M)


def qubit_steady_state_energy(C_avg: float, H_avg: float, omega_S: float) -> float:
    """E_S,inf = |omega_S| H / (C + H) above the ground state, paper 1 Eqs. (17)-(18)."""
    return abs(omega_S) * H_avg / (C_avg + H_avg)


def bessel_j0_integral(x: np.ndarray) -> np.ndarray:
    """J(x) = int_0^x J_0(u) du (scipy.special.itj0y0), paper 1 Eq. (20)."""
    return itj0y0(np.asarray(x, dtype=float))[0]


def qubit_xx_cooling_limit_broad(gamma: float, t_M: float) -> float:
    """E_S,inf ~ gamma / (pi J(gamma t_M)), paper 1 Eq. (20) / (C74)-(C75).

    Fixed XX coupling, omega_M uniform on [0, omega_max]; valid for gamma, 1/t_M << |omega_S|
    << omega_max. Limits: 1/(pi t_M) for gamma t_M << 1 and gamma/pi for gamma t_M >> 1.
    """
    return gamma / (np.pi * bessel_j0_integral(gamma * t_M))


def qubit_isotropic_cooling_limit_broad(gamma: float) -> float:
    """E_S,inf ~ 8 gamma / (3 pi^2) for isotropic directions, gamma t_M >> 1, broad omega_M (paper 1, Eq. C84)."""
    return 8.0 * gamma / (3.0 * np.pi**2)


def qubit_isotropic_cooling_limit_broad_finite_t(
    gamma: float, t_M: float, directions: np.ndarray, direction_weights: np.ndarray
) -> float:
    """E_S,inf ~ <gamma_perp^2> / (pi <gamma_perp J(gamma_perp t_M)>) for isotropic directions, broad omega_M.

    Paper 1, App. C 6-7: for gamma, 1/t_M << |omega_S| << omega_max only the transverse coupling
    gamma_perp = gamma sqrt(1 - (n.z)^2) changes the energy (Eq. C82); per direction the heating
    is H = p0 gamma_perp^2 / 2 (Eq. C75, tail integrated to infinity) and C + H =
    p0 (pi/2) gamma_perp J(gamma_perp t_M) (Eq. C77). Averaging C and H over directions (the
    quadrature ``directions`` (m, 3), ``direction_weights`` summing to 1) before taking
    E = H / (C + H) (Eqs. 17-18) gives this formula; p0 cancels. Paper 1 states only its limit
    gamma t_M >> 1, 8 gamma / (3 pi^2) (Eq. C84); the finite-t_M form is written here.
    Limit gamma t_M << 1: 1/(pi t_M), as for the XX coupling (Eq. 20).
    """
    direction_weights = np.asarray(direction_weights, dtype=float)
    if not np.isclose(direction_weights.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("direction weights must sum to 1")
    gamma_perp = gamma * np.sqrt(1.0 - np.asarray(directions, dtype=float)[:, 2] ** 2)
    heating = np.sum(direction_weights * gamma_perp**2) / 2.0  # H / p0
    resonance = 0.5 * np.pi * np.sum(direction_weights * gamma_perp * bessel_j0_integral(gamma_perp * t_M))  # (C + H) / p0
    return float(heating / resonance)


def weak_coupling_transition_probability(gamma: float, t_M: float, p_at_bohr: float, matrix_element_sq: float) -> float:
    """P(a <- b) ~ (pi/2) gamma^2 t_M p(Omega_ba) |<a|A|b>|^2, paper 1 Eq. (31).

    Second order in gamma; needs p(omega_M) flat over the resonance window and P << 1.
    gamma follows paper 1 (H_SM = (gamma/2) A tau_x).
    """
    return 0.5 * np.pi * gamma**2 * t_M * p_at_bohr * matrix_element_sq
