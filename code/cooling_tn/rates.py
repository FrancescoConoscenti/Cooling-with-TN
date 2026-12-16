"""Rate equation for the populations of the energy levels of H_S under the randomized protocol.

Physical picture. The random splittings and directions of successive collisions, together with
the free evolution under H_S, dephase the coherences between eigenstates of different energy.
After averaging over the protocol only the populations of the energy levels of H_S matter, and
one collision is a step of a classical Markov chain: population moves from level B to level A
with probability ``rates[A, B]``. This is the secular (Pauli) approximation of the averaged map.

Rates per collision. For one meter with direction n, the matrix X = P_A (n.sigma_i) P_B couples
level B (meter down) to level A (meter up); its singular values s_k give independent two-level
problems with Rabi frequencies Omega_R = gamma s_k (coupling (gamma/2) A tau_x, paper 1, Eq. 24).

- Cooling, E_A < E_B, Bohr frequency Omega = E_B - E_A > 0 (rotating part of the coupling: the
  meter absorbs Omega). The exact Rabi probability Omega_R^2/(Omega_R^2 + x^2)
  sin^2(t_M sqrt(Omega_R^2 + x^2)/2), with detuning x = omega_M - Omega, integrated over a flat
  density p of omega_M gives p (pi/2) Omega_R J(Omega_R t_M), J(u) = int_0^u J_0. For
  Omega_R t_M << 1 this is paper 1, Eq. (31); its saturation for Omega_R t_M >~ 1 is the
  single-qubit result of paper 1, App. C 6 (Eq. 20), applied here to every transition. The part
  of the line that lies outside the window [omega_min, omega_max] is removed at second order.
- Heating, E_A > E_B, Omega = E_A - E_B > 0 (counter-rotating part: system and meter are excited
  together, off resonance by Omega + omega_M). Second order in gamma, exact in t_M:
  p Omega_R^2 int sin^2((Omega + omega) t_M / 2) / (Omega + omega)^2 d omega over the window.

Directions are averaged with a quadrature on the sphere and the meters are summed: to this order
each meter is an independent channel, so a shared direction and one direction per meter give
the same rates. A degenerate level B is taken as uniformly occupied (rates averaged over B).

Validity (approximations made here, not in the papers): weak coupling (gamma << Omega + omega_M,
escape probability per collision << 1), resolved lines (max(gamma, 1/t_M) smaller than the
spacing of the Bohr frequencies out of a level, otherwise neighbouring resonances interfere),
resonances away from the window edges, and dephased coherences. Processes in which two meters
act in the same collision, and the meter-flip term n_z sigma_z tau_x of a single qubit, enter
only at higher order and are neglected.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import sici

from .exact import bessel_j0_integral, pauli_string, system_hamiltonian
from .models import SpinHamiltonian
from .sampling import SamplingConfig, isotropic_quadrature
from .sites import AXES


@dataclass(frozen=True)
class RateModel:
    """Energy levels of H_S and the probabilities per collision of transitions between them."""

    energies: np.ndarray  # (L,) level energies, ascending
    degeneracies: np.ndarray  # (L,) number of eigenstates in each level
    rates: np.ndarray  # (L, L) rates[A, B]: probability per collision of B -> A; zero diagonal
    eigenvectors: np.ndarray  # (2**N, 2**N) eigenvectors of H_S as columns, ascending energy
    level_of_state: np.ndarray  # (2**N,) level index of each eigenvector

    @property
    def escape(self) -> np.ndarray:
        """Probability per collision to leave each level."""
        return self.rates.sum(axis=0)

    @property
    def generator(self) -> np.ndarray:
        """R with p(n + 1) = p(n) + R p(n): off-diagonal rates, minus the escape probabilities on the diagonal."""
        return self.rates - np.diag(self.escape)


def group_levels(E: np.ndarray, degeneracy_tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Level index of each eigenvalue (ascending) and the level energies (mean within a level)."""
    E = np.asarray(E, dtype=float)
    if np.any(np.diff(E) < 0):
        raise ValueError("eigenvalues must be sorted in ascending order")
    level = np.concatenate([[0], np.cumsum(np.diff(E) > degeneracy_tol)])
    energies = np.array([E[level == k].mean() for k in range(level[-1] + 1)])
    return level, energies


def sin2_tail(b: np.ndarray, t: float) -> np.ndarray:
    """I(b) = int_b^inf sin^2(x t / 2) / x^2 dx for b >= 0, with I(0) = pi t / 4.

    From d/dx [-sin^2(x t/2)/x + (t/2) Si(x t)] = sin^2(x t/2)/x^2.
    """
    b = np.asarray(b, dtype=float)
    if np.any(b < 0):
        raise ValueError("b must be non-negative")
    si, _ = sici(b * t)
    safe = np.where(b > 0, b, 1.0)
    return np.where(b > 0, np.sin(0.5 * b * t) ** 2 / safe, 0.0) + 0.5 * t * (0.5 * np.pi - si)


def cooling_probability(Omega: np.ndarray, Omega_R: np.ndarray, t_M: float, omega_min: float, omega_max: float) -> np.ndarray:
    """Probability of a downward transition (Bohr frequency Omega > 0) in one collision, averaged over
    omega_M uniform on [omega_min, omega_max], for Rabi frequency Omega_R (arrays broadcast)."""
    p = 1.0 / (omega_max - omega_min)
    d_lo, d_hi = np.abs(Omega - omega_min), np.abs(omega_max - Omega)
    full = 0.5 * np.pi * Omega_R * bessel_j0_integral(Omega_R * t_M)
    inside = full - Omega_R**2 * (sin2_tail(d_lo, t_M) + sin2_tail(d_hi, t_M))
    outside = Omega_R**2 * (sin2_tail(np.minimum(d_lo, d_hi), t_M) - sin2_tail(np.maximum(d_lo, d_hi), t_M))
    in_window = (Omega > omega_min) & (Omega < omega_max)
    return p * np.where(in_window, np.maximum(inside, 0.0), outside)


def heating_probability(Omega: np.ndarray, Omega_R: np.ndarray, t_M: float, omega_min: float, omega_max: float) -> np.ndarray:
    """Probability of an upward transition (Bohr frequency Omega > 0) in one collision, through the
    counter-rotating part of the coupling, averaged over omega_M uniform on [omega_min, omega_max]."""
    p = 1.0 / (omega_max - omega_min)
    return p * Omega_R**2 * (sin2_tail(Omega + omega_min, t_M) - sin2_tail(Omega + omega_max, t_M))


def rates_from_eigensystem(
    E: np.ndarray,
    V: np.ndarray,
    sigma_ops: Sequence[Sequence[np.ndarray]],
    cfg: SamplingConfig,
    t_M: float,
    n_theta: int,
    n_phi: int,
    degeneracy_tol: float,
) -> RateModel:
    """Rate model from the eigenvalues E (ascending) and eigenvectors V (columns) of H_S.

    ``sigma_ops``: for each meter, the Pauli matrices (X, Y, Z) of its system qubit on the system
    register. ``cfg``: uniform splittings and isotropic couplings (shared or independent directions,
    which give the same rates). Directions are averaged with ``isotropic_quadrature(n_theta, n_phi)``.
    """
    if cfg.splitting != "uniform":
        raise ValueError("the rate model supports uniform splittings only")
    if cfg.coupling not in ("isotropic_shared", "isotropic_independent"):
        raise ValueError("the rate model supports isotropic couplings only")
    E = np.asarray(E, dtype=float)
    level, energies = group_levels(E, degeneracy_tol)
    L = energies.size
    members = [np.flatnonzero(level == k) for k in range(L)]
    dirs, w = isotropic_quadrature(n_theta, n_phi)
    Vh = V.conj().T
    rates = np.zeros((L, L))
    for ops in sigma_ops:
        T = np.stack([Vh @ (np.asarray(op) @ V) for op in ops])  # T[x, a, b] = <a|sigma_x,i|b>
        for B in range(L):
            for A in range(L):
                if A == B:
                    continue
                T_AB = T[:, members[A]][:, :, members[B]]  # (3, d_A, d_B)
                if np.abs(T_AB).max() < 1e-12:
                    continue
                Omega = abs(energies[B] - energies[A])
                if A < B:  # cooling: singular values of P_A (n.sigma) P_B, one two-level problem each
                    s = np.linalg.svd(np.einsum("kx,xab->kab", dirs, T_AB), compute_uv=False)  # (K, r)
                    P = cooling_probability(Omega, cfg.gamma * s, t_M, cfg.omega_min, cfg.omega_max).sum(axis=1)
                else:  # heating, second order: only sum_k s_k^2 = ||P_A (n.sigma) P_B||_F^2 enters
                    G = np.einsum("xab,yab->xy", T_AB.conj(), T_AB).real
                    s2 = np.einsum("kx,xy,ky->k", dirs, G, dirs)
                    P = heating_probability(Omega, cfg.gamma * np.sqrt(np.clip(s2, 0.0, None)), t_M, cfg.omega_min, cfg.omega_max)
                rates[A, B] += (P @ w) / members[B].size
    return RateModel(energies, np.bincount(level, minlength=L), rates, V, level)


def transition_rates(
    H: SpinHamiltonian,
    meter_sites: Sequence[int],
    cfg: SamplingConfig,
    t_M: float,
    n_theta: int,
    n_phi: int,
    degeneracy_tol: float,
) -> RateModel:
    """Rate model for H_S with one meter on each site in ``meter_sites`` (exact diagonalization, 2**N states)."""
    sites = tuple(meter_sites)
    if len(set(sites)) != len(sites) or any(not 0 <= i < H.N for i in sites):
        raise ValueError(f"invalid meter sites {sites} for N = {H.N}")
    E, V = np.linalg.eigh(system_hamiltonian(H).toarray())
    sigma_ops = [[pauli_string({i: a}, H.N).toarray() for a in AXES] for i in sites]
    return rates_from_eigensystem(E, V, sigma_ops, cfg, t_M, n_theta, n_phi, degeneracy_tol)


def level_populations(model: RateModel, psi: np.ndarray) -> np.ndarray:
    """Populations of the levels in the system state psi (vector on the system register)."""
    amp = model.eigenvectors.conj().T @ np.asarray(psi)
    return np.bincount(model.level_of_state, weights=np.abs(amp) ** 2, minlength=model.energies.size)


def evolve_populations(model: RateModel, p0: np.ndarray, n_coll: int) -> np.ndarray:
    """Populations after 0, 1, ..., n_coll collisions, shape (n_coll + 1, L)."""
    if model.escape.max() > 1.0:
        raise ValueError(f"escape probability per collision {model.escape.max():.3g} > 1: rate model not valid")
    M = np.eye(model.energies.size) + model.generator
    out = np.empty((n_coll + 1, model.energies.size))
    out[0] = p0
    for n in range(n_coll):
        out[n + 1] = M @ out[n]
    return out


def stationary_populations(model: RateModel) -> np.ndarray:
    """Stationary populations: R p = 0 with sum(p) = 1 (least squares; unique if the chain is connected)."""
    L = model.energies.size
    A = np.vstack([model.generator, np.ones(L)])
    b = np.zeros(L + 1)
    b[-1] = 1.0
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    return p


def sample_level_trajectories(model: RateModel, p0: np.ndarray, n_coll: int, n_traj: int, rng: np.random.Generator) -> np.ndarray:
    """Level index after 0, 1, ..., n_coll collisions for n_traj independent jump processes, shape (n_traj, n_coll + 1).

    Each process is the classical Markov chain of the rate model: the start level is drawn from p0,
    and at every collision level B moves to level A with probability ``rates[A, B]`` (stays with
    probability 1 - escape[B]). Its average over processes is ``evolve_populations``. As a model of
    single pure-state trajectories it assumes that a trajectory is close to one energy level between
    clicks (weak coupling, resolved lines); this is an approximation made here, to be checked
    against trajectories of the full protocol.
    """
    if model.escape.max() > 1.0:
        raise ValueError(f"escape probability per collision {model.escape.max():.3g} > 1: rate model not valid")
    p0 = np.asarray(p0, dtype=float)
    if p0.shape != model.energies.shape or abs(p0.sum() - 1.0) > 1e-9 or p0.min() < -1e-12:
        raise ValueError("p0 must be a probability vector over the levels")
    T = np.eye(model.energies.size) + model.generator  # T[A, B]: probability of B -> A, columns sum to one
    C = np.cumsum(T, axis=0)
    C[-1] = 1.0  # exact upper end of every column (rounding)
    out = np.empty((n_traj, n_coll + 1), dtype=int)
    c0 = np.cumsum(np.clip(p0, 0.0, None))
    out[:, 0] = np.minimum(np.searchsorted(c0 / c0[-1], rng.random(n_traj), side="right"), p0.size - 1)
    for n in range(n_coll):
        u = rng.random(n_traj)
        out[:, n + 1] = (u[:, None] >= C[:, out[:, n]].T).sum(axis=1)
    return out


def mean_excess_energy(model: RateModel, p: np.ndarray) -> np.ndarray:
    """sum_A p_A (E_A - E_0) for populations p of shape (..., L)."""
    return np.asarray(p) @ (model.energies - model.energies[0])
