"""Random protocol parameters, redrawn independently at every meter reset.

Meter splittings omega_M (paper 1, Sec. II; paper 2, Sec. II) are positive: positivity
sets the direction of energy flow (under omega_M -> -omega_M cooling and heating are
interchanged, paper 1 Sec. II C). Two distributions are used in the papers:
- uniform on [omega_min, omega_max] (paper 1: [0, 1.1 ||H_S||], [0, 10 J], and
  [0.1, 3] |omega_S| for the single qubit of Fig. 2; paper 2: [0, delta_max]);
- half-Gaussian |N(0, sigma)| (paper 1, Fig. 5c).

Coupling ensembles, written as a 3x3 matrix K with H_SM = sum_{a,b} K[a, b] sigma_a (x) tau_b
on each merged site (see ``sites.onsite_meter_hamiltonian``):
- 'isotropic_shared' (paper 1, Eq. 24, as in the reference implementation
  ``code/reference/Passive_cooling_stochastic_directions.py``): H_SM = (gamma/2) (n . sigma) (x) tau_x
  with ONE unit vector n, uniform on the Bloch sphere, drawn per reset and shared by all
  meters; K[:, x] = (gamma/2) n, other entries 0. The draws consume the generator in the
  order of the reference implementation (splittings, then cos(theta), then phi), so the same
  seed reproduces its runs exactly.
- 'isotropic_independent': the same coupling with an independent direction per meter (the
  reading of paper 1, Sec. III A, "A_i ... independently and identically distributed").
  To second order in gamma both isotropic ensembles give the same averaged map, because
  cross terms between two meters contain <down|tau_x|down> = 0 (derived here, not in the
  papers); they differ from order gamma^4 on.
- 'fixed' (paper 2, Eq. 2): H_int = gamma sum_a w_a sigma_a (x) tau_a, i.e. K = gamma diag(w).
Note the factor 1/2 in paper 1 that is absent in paper 2: gamma has a different meaning
in the two papers, and each ensemble keeps the convention of its paper.

All randomness goes through explicitly passed ``numpy.random.Generator`` objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfinv
from scipy.stats import qmc


def uniform_splittings(rng: np.random.Generator, size: int, omega_min: float, omega_max: float) -> np.ndarray:
    """omega_M uniform on [omega_min, omega_max), with 0 <= omega_min < omega_max."""
    if not 0 <= omega_min < omega_max:
        raise ValueError(f"need 0 <= omega_min < omega_max, got {omega_min}, {omega_max}")
    return rng.uniform(omega_min, omega_max, size)


def half_gaussian_splittings(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    """omega_M = |x| with x ~ N(0, sigma^2)."""
    if not sigma > 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return np.abs(rng.normal(0.0, sigma, size))


def isotropic_directions(rng: np.random.Generator, size: int) -> np.ndarray:
    """Unit vectors uniform on the sphere, shape (size, 3): cos(theta) ~ U(-1, 1), phi ~ U(0, 2 pi)."""
    cos_t = rng.uniform(-1.0, 1.0, size)
    phi = rng.uniform(0.0, 2.0 * np.pi, size)
    sin_t = np.sqrt(1.0 - cos_t**2)
    return np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=-1)


def isotropic_quadrature(n_theta: int, n_phi: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic quadrature for averages over isotropic directions.

    Gauss-Legendre nodes in cos(theta) and a uniform grid in phi. Returns unit vectors,
    shape (n_theta * n_phi, 3), and weights summing to 1. The uniform phi grid integrates
    Fourier modes exp(i k phi) exactly for 0 < |k| < n_phi.
    """
    x, w = np.polynomial.legendre.leggauss(n_theta)  # nodes in cos(theta), weights sum to 2
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    cos_t, ph = np.meshgrid(x, phi, indexing="ij")
    sin_t = np.sqrt(1.0 - cos_t**2)
    n = np.stack([sin_t * np.cos(ph), sin_t * np.sin(ph), cos_t], axis=-1).reshape(-1, 3)
    weights = np.repeat(w / 2.0, n_phi) / n_phi
    return n, weights


def isotropic_coupling_matrices(directions: np.ndarray, gamma: float) -> np.ndarray:
    """Paper 1, Eq. (24): K[..., a, x] = (gamma / 2) n_a, all other entries 0. Shape (..., 3, 3)."""
    directions = np.asarray(directions, dtype=float)
    if directions.shape[-1] != 3:
        raise ValueError(f"directions must have last dimension 3, got {directions.shape}")
    if not np.allclose(np.linalg.norm(directions, axis=-1), 1.0, rtol=0, atol=1e-12):
        raise ValueError("directions must be unit vectors")
    K = np.zeros(directions.shape[:-1] + (3, 3))
    K[..., :, 0] = 0.5 * gamma * directions
    return K


def fixed_coupling_matrices(weights: tuple[float, float, float], gamma: float, size: int) -> np.ndarray:
    """Paper 2, Eq. (2): K = gamma diag(w_x, w_y, w_z), repeated ``size`` times. Shape (size, 3, 3)."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (3,):
        raise ValueError(f"weights must be (w_x, w_y, w_z), got {weights}")
    return np.broadcast_to(gamma * np.diag(w), (size, 3, 3)).copy()


@dataclass(frozen=True)
class SamplingConfig:
    """Distribution of the parameters drawn at each reset (no defaults: set them in a config file).

    splitting: 'uniform' (needs omega_min, omega_max) or 'half_gaussian' (needs sigma).
    coupling: 'isotropic_shared' (paper 1 as in the reference implementation: one direction
    per reset for all meters), 'isotropic_independent' (one direction per meter) or 'fixed'
    (paper 2, needs weights).
    """

    gamma: float
    splitting: str
    coupling: str
    omega_min: float | None = None
    omega_max: float | None = None
    sigma: float | None = None
    weights: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.gamma > 0:
            raise ValueError(f"gamma must be positive, got {self.gamma}")
        if self.splitting == "uniform":
            if self.omega_min is None or self.omega_max is None:
                raise ValueError("uniform splitting needs omega_min and omega_max")
        elif self.splitting == "half_gaussian":
            if self.sigma is None:
                raise ValueError("half_gaussian splitting needs sigma")
        else:
            raise ValueError(f"unknown splitting distribution '{self.splitting}'")
        if self.coupling == "fixed":
            if self.weights is None:
                raise ValueError("fixed coupling needs weights (w_x, w_y, w_z)")
        elif self.coupling not in ("isotropic_shared", "isotropic_independent"):
            raise ValueError(f"unknown coupling ensemble '{self.coupling}'")


def draw_reset(rng: np.random.Generator, cfg: SamplingConfig, n_meters: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw splittings, shape (n_meters,), and coupling matrices, shape (n_meters, 3, 3), for one reset."""
    if cfg.splitting == "uniform":
        omega = uniform_splittings(rng, n_meters, cfg.omega_min, cfg.omega_max)
    else:
        omega = half_gaussian_splittings(rng, n_meters, cfg.sigma)
    if cfg.coupling == "isotropic_shared":
        n = isotropic_directions(rng, 1)  # one direction for all meters
        K = isotropic_coupling_matrices(np.repeat(n, n_meters, axis=0), cfg.gamma)
    elif cfg.coupling == "isotropic_independent":
        K = isotropic_coupling_matrices(isotropic_directions(rng, n_meters), cfg.gamma)
    else:
        K = fixed_coupling_matrices(cfg.weights, cfg.gamma, n_meters)
    return omega, K


def draw_schedule(rng: np.random.Generator, cfg: SamplingConfig, n_meters: int, n_coll: int) -> tuple[np.ndarray, np.ndarray]:
    """Parameters of ``n_coll`` consecutive resets, drawn with ``draw_reset`` in order from ``rng``.

    Returns omega_M, shape (n_coll, n_meters), and K, shape (n_coll, n_meters, 3, 3). This is the
    random schedule of ``exact.schedule_states``; ``protocol.run_trajectory`` can follow it.
    """
    draws = [draw_reset(rng, cfg, n_meters) for _ in range(n_coll)]
    return np.array([o for o, _ in draws]).reshape(n_coll, n_meters), np.array([k for _, k in draws]).reshape(
        n_coll, n_meters, 3, 3
    )


def trajectory_rngs(seed: int, n_traj: int) -> list[np.random.Generator]:
    """Independent, reproducible generators for ``n_traj`` trajectories from one seed."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n_traj)]


# ----------------------------------------------------------------------------------------
# Quasi-Monte Carlo: deterministic, evenly spread parameter samples for averaged maps
# ----------------------------------------------------------------------------------------


def unit_dimension(cfg: SamplingConfig, n_meters: int) -> int:
    """Number of unit-cube coordinates per reset: one splitting per meter plus the directions."""
    if cfg.coupling == "isotropic_shared":
        return n_meters + 2
    if cfg.coupling == "isotropic_independent":
        return 3 * n_meters
    return n_meters  # fixed couplings: splittings only


def reset_parameters_from_unit(u: np.ndarray, cfg: SamplingConfig, n_meters: int) -> tuple[np.ndarray, np.ndarray]:
    """Map points of the unit cube to reset parameters by inverse cumulative distributions.

    Columns of ``u`` (shape (n, unit_dimension(cfg, n_meters))): first the n_meters splittings,
    then cos(theta) and phi (one pair for 'isotropic_shared', one pair per meter for
    'isotropic_independent'). Uniform u gives exactly the distributions of ``draw_reset``.
    Returns omega_M (n, n_meters) and K (n, n_meters, 3, 3).
    """
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1] != unit_dimension(cfg, n_meters):
        raise ValueError(f"u must have shape (n, {unit_dimension(cfg, n_meters)}), got {u.shape}")
    if np.any(u < 0) or np.any(u >= 1):
        raise ValueError("unit-cube coordinates must lie in [0, 1)")
    uw = u[:, :n_meters]
    if cfg.splitting == "uniform":
        omega = cfg.omega_min + uw * (cfg.omega_max - cfg.omega_min)
    else:  # half-Gaussian: P(|x| <= w) = erf(w / (sigma sqrt 2))
        omega = cfg.sigma * np.sqrt(2.0) * erfinv(uw)
    n = u.shape[0]
    if cfg.coupling == "fixed":
        return omega, fixed_coupling_matrices(cfg.weights, cfg.gamma, n * n_meters).reshape(n, n_meters, 3, 3)
    ud = u[:, n_meters:].reshape(n, -1, 2)  # (n, 1 or n_meters, 2)
    cos_t = 2.0 * ud[..., 0] - 1.0
    phi = 2.0 * np.pi * ud[..., 1]
    sin_t = np.sqrt(1.0 - cos_t**2)
    dirs = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=-1)
    if cfg.coupling == "isotropic_shared":
        dirs = np.repeat(dirs, n_meters, axis=1)
    return omega, isotropic_coupling_matrices(dirs, cfg.gamma)


def sobol_unit_samples(dim: int, m_log2: int, seed: int) -> np.ndarray:
    """2**m_log2 points of a scrambled Sobol sequence in [0, 1)^dim (scipy.stats.qmc).

    Every one-dimensional projection is evenly stratified, so narrow resonances in a meter
    splitting are hit a deterministic number of times; independent scramblings (seeds) give
    independent estimates for an error bar.
    """
    return qmc.Sobol(d=dim, scramble=True, seed=seed).random_base2(m_log2)
