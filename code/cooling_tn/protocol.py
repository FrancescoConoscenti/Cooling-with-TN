"""Stochastic trajectories of the cooling protocol with MPS on merged d = 4 sites.

STATUS: the TEBD trajectory loop is a stub (``run_trajectory`` raises NotImplementedError).
The configuration and the initial state are implemented.

One trajectory (paper 1, Sec. III C; paper 2, Sec. II), with pure-state MPS:

1. ``psi = initial_state(model)``: all system spins up, all meters in |down> (product MPS).
2. For n = 1 .. n_resets:
   a. draw (omega_M, K) for every meter: ``sampling.draw_reset(rng, cfg.sampling, len(cfg.meter_sites))``;
   b. collision Hamiltonian H_tot = H_S (x) 1 (``models.MergedChainModel``) plus, on each
      meter site j, the on-site terms of ``sites.onsite_meter_hamiltonian(omega_M[j], K[j])``.
      In tenpy they can be added as named on-site operators: ``add_onsite_term(omega/2, j, 'Tauz')``
      and ``add_onsite_term(K[a, b], j, 'Sigma<a> Tau<b>')`` (a space multiplies operators on
      the same site). On-site terms keep the model nearest-neighbour, so TEBD applies;
   c. evolve psi for t_M with TEBD (``trotter_order``, ``dt``; truncation ``chi_max``, ``svd_min``);
   d. reset every meter j: p_up = <PmeterUp>_j; with probability p_up apply 'ResetFlip',
      otherwise 'ResetKeep', each with ``psi.apply_local_op(j, op, unitary=False, renormalize=True)``.
      This is the measure-and-reset unravelling of R[rho] = Tr_M[rho] (x) |down><down|; it is
      on-site and does not raise the bond dimension;
   e. record at t = n t_M: <H_S>, excess energy (<H_S> - E0)/J, ground-state fidelity,
      entanglement entropy, bond dimension, truncation error, p_up of each meter.
3. Average over ``n_traj`` trajectories with independent generators ``sampling.trajectory_rngs(seed, n_traj)``.

Validation before use (tests h and i in ``tests/test_limits.py``): a trajectory with fixed
random draws must equal ``exact.trajectory_collision`` for N <= 6 within the Trotter and
truncation errors, and the trajectory average must equal the averaged channel of ``exact.py``
for N <= 4 within statistical error bars.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tenpy.networks.mps import MPS

from .models import MergedChainModel, SpinHamiltonian
from .sampling import SamplingConfig
from .sites import INITIAL_LABEL


@dataclass(frozen=True)
class ProtocolConfig:
    """Everything that defines a run; values come from a config file, never from defaults."""

    hamiltonian: SpinHamiltonian
    sampling: SamplingConfig
    meter_sites: tuple[int, ...]  # every site (paper 1) or the last k sites (paper 2)
    t_M: float  # interaction time per collision [1/J]
    n_resets: int  # N_qr
    n_traj: int
    seed: int
    chi_max: int
    svd_min: float
    dt: float  # TEBD time step [1/J]
    trotter_order: int

    def __post_init__(self) -> None:
        N = self.hamiltonian.N
        if len(set(self.meter_sites)) != len(self.meter_sites) or not all(0 <= j < N for j in self.meter_sites):
            raise ValueError(f"invalid meter sites {self.meter_sites} for N = {N}")
        if not (self.t_M > 0 and self.dt > 0 and self.n_resets > 0 and self.n_traj > 0):
            raise ValueError("t_M, dt, n_resets and n_traj must be positive")
        steps = self.t_M / self.dt
        if abs(steps - round(steps)) > 1e-9 * steps:
            raise ValueError(f"t_M = {self.t_M} is not an integer multiple of dt = {self.dt}")


def initial_state(model: MergedChainModel) -> MPS:
    """Product MPS with every system spin up and every meter in |down>."""
    return MPS.from_lat_product_state(model.lat, [[INITIAL_LABEL]])


def run_trajectory(cfg: ProtocolConfig, rng: np.random.Generator) -> dict:
    """One stochastic trajectory (see the module docstring). Not implemented yet."""
    raise NotImplementedError("TEBD trajectory loop not written yet; see the protocol.py docstring")
