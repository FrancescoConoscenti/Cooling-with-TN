"""Stochastic trajectories of the cooling protocol with MPS on the protocol chain.

The chain (``models.protocol_lattice``) has a merged system + meter site (d = 4) on every site
with a meter and a plain qubit site (d = 2) on every site without one (``sites.protocol_sites``).
It is a tenpy ``Chain`` when every site has a meter and a one-cell ``TrivialLattice`` otherwise; the
code below uses MPS indices only, so both give the same MPS and the same TEBD.

One trajectory (paper 1, Sec. III C; paper 2, Sec. II), with a pure-state MPS:

1. ``psi = initial_state(model)``: all system spins up, all meters in |down> (product MPS).
2. For n = 1 .. n_resets:
   a. draw (omega_M, K) for every meter: ``sampling.draw_reset(rng, cfg.sampling, len(cfg.meter_sites))``,
      or take them from a given schedule (``sampling.draw_schedule``);
   b. collision Hamiltonian H_tot = H_S (x) 1 plus, on each meter site j, the on-site terms
      (omega_M[j] / 2) tau_z + sum_ab K[j, a, b] sigma_a tau_b (``CollisionChainModel``). On-site
      terms keep the model nearest-neighbour, so TEBD applies; tenpy puts each on-site term half
      into the bond on its left and half into the bond on its right (the end sites fully into their
      only bond);
   c. evolve psi for t_M with TEBD (Suzuki-Trotter order ``trotter_order``, step ``dt``; truncation
      ``chi_max``, ``svd_min``). For N = 1 there is no bond: the single-site unitary exp(-i h t_M)
      is applied exactly;
   d. reset every meter j in the order of ``meter_sites``: p_up = <PmeterUp>_j; if a uniform random
      number from ``rng`` is below p_up apply 'ResetFlip', otherwise 'ResetKeep', and renormalize.
      This is the Born-rule unravelling of R[rho] = Tr_M[rho] (x) |down><down|; it is on-site and
      does not raise the bond dimension;
   e. record at t = n t_M: <H_S>, ground-state population, entanglement entropy and bond dimension
      (before and after the reset), truncation error, p_up of each meter and the outcomes.
3. Average over trajectories with independent generators ``sampling.trajectory_rngs(seed, n_traj)``.

The random numbers are consumed in the order of ``exact.pure_trajectory_energies`` (draws of a
collision, then one uniform number per meter), so the same seed gives the same trajectory in both
simulators up to the Trotter and truncation errors (test h).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from tenpy.algorithms import tebd
from tenpy.linalg import np_conserved as npc
from tenpy.models.lattice import Lattice
from tenpy.networks.mps import MPS

from .models import MergedChainModel, SpinHamiltonian, protocol_lattice, tenpy_merged_model
from .sampling import SamplingConfig, draw_reset
from .sites import (
    AXES,
    METER_OP_NAMES,
    SYSTEM_OP_NAMES,
    MergedSite,
    initial_labels,
    local_op,
    onsite_meter_hamiltonian,
    qubit_site,
    site_embedding,
)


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
        if self.trotter_order not in (1, 2, 4):
            raise ValueError(f"tenpy TEBD supports Trotter orders 1, 2 and 4, got {self.trotter_order}")

    @property
    def n_steps(self) -> int:
        """TEBD steps per collision, t_M / dt."""
        return int(round(self.t_M / self.dt))


class CollisionChainModel(MergedChainModel):
    """H_tot of one collision on the protocol chain: H_S (x) 1 plus the on-site meter terms.

    model_params: as ``MergedChainModel`` ('hamiltonian', 'meter_sites' (k,)) plus 'omega_M' (k,), 'K' (k, 3, 3).
    On meter site j: (omega_M / 2) tau_z + sum_ab K[a, b] sigma_a tau_b (``sites.onsite_meter_hamiltonian``);
    'Sigmax Taux' is the product of the two operators on the same site (they commute).
    """

    def init_terms(self, model_params) -> None:
        super().init_terms(model_params)
        meter_sites = model_params["meter_sites"]
        omega_M = np.asarray(model_params["omega_M"], dtype=float)
        K = np.asarray(model_params["K"], dtype=float)
        k = len(meter_sites)
        if omega_M.shape != (k,) or K.shape != (k, 3, 3):
            raise ValueError(f"expected omega_M {(k,)} and K {(k, 3, 3)}, got {omega_M.shape}, {K.shape}")
        if np.any(omega_M < 0):
            raise ValueError("meter splittings must be non-negative")
        for j, om, Kj in zip(meter_sites, omega_M, K):
            self.add_onsite_term(0.5 * om, j, METER_OP_NAMES["Z"])
            for a, pa in enumerate(AXES):
                for b, pb in enumerate(AXES):
                    if Kj[a, b] != 0:
                        self.add_onsite_term(Kj[a, b], j, f"{SYSTEM_OP_NAMES[pa]} {METER_OP_NAMES[pb]}")


def collision_model(H: SpinHamiltonian, meter_sites: tuple[int, ...], omega_M: np.ndarray, K: np.ndarray) -> CollisionChainModel:
    """tenpy model of H_tot for one collision (finite MPS, open boundaries); needs N >= 2."""
    return CollisionChainModel({"hamiltonian": H, "meter_sites": tuple(meter_sites), "omega_M": omega_M, "K": K})


def single_site_hamiltonian(H: SpinHamiltonian, omega_M: float, K: np.ndarray) -> np.ndarray:
    """4x4 H_tot of one collision for N = 1 (system term (x) 1 plus the meter terms)."""
    if H.N != 1:
        raise ValueError(f"single-site Hamiltonian needs N = 1, got N = {H.N}")
    h = np.zeros((4, 4), dtype=complex)
    for t in H.terms:
        ((_, p),) = t.ops
        h = h + t.coef * local_op(p, "I")
    return h + onsite_meter_hamiltonian(omega_M, K)


def _initial_state_lat(lat: Lattice) -> MPS:
    site_list = lat.mps_sites()  # MPS order; the lattice shape (Chain or one-cell TrivialLattice) is not used
    return MPS.from_product_state(site_list, initial_labels(site_list), bc="finite", unit_cell_width=lat.mps_unit_cell_width)


def initial_state(model: MergedChainModel) -> MPS:
    """Product MPS with every system spin up and every meter in |down>."""
    return _initial_state_lat(model.lat)


def initial_state_N(N: int, meter_sites: tuple[int, ...]) -> MPS:
    """``initial_state`` for any N >= 1 (a single site has no tenpy chain model)."""
    return _initial_state_lat(protocol_lattice(N, meter_sites))


def product_state_N(N: int, meter_sites: tuple[int, ...], system_states: np.ndarray) -> MPS:
    """Product MPS with system qubit j in the state ``system_states[j]`` (shape (N, 2), up = 0) and every meter in |down>.

    ``initial_state_N`` is the case system_states[j] = (1, 0). Used for other initial states of the
    system (e.g. all spins along x) and for benchmarks; the protocol itself starts from all spins up.
    """
    v = np.asarray(system_states, dtype=complex)
    if v.shape != (N, 2):
        raise ValueError(f"system_states must have shape ({N}, 2), got {v.shape}")
    if not np.allclose(np.linalg.norm(v, axis=1), 1.0, rtol=0, atol=1e-12):
        raise ValueError("every system state must be normalized")
    lat = protocol_lattice(N, meter_sites)
    local = []
    for j, site in enumerate(lat.mps_sites()):
        E = site_embedding(qubit_site()) if isinstance(site, MergedSite) else np.eye(2)  # |s> -> |s>|down> on a merged site
        local.append(E @ v[j])
    return MPS.from_product_state(lat.mps_sites(), local, bc="finite", dtype=complex, unit_cell_width=lat.mps_unit_cell_width)


def embed_system_mps(psi_S: MPS, meter_sites: tuple[int, ...]) -> MPS:
    """psi_S (x) |down ... down>_M on the protocol chain, from an MPS on qubit sites (d = 2).

    On a meter site, merged local index 2 s + m (``sites.py``): B_merged[vL, 2 s + 1, vR] = B[vL, s, vR],
    other entries 0; on a site without a meter, B is kept. Used for the ground state of H_S
    (``reference.dmrg_ground_state``).
    """
    if psi_S.bc != "finite":
        raise ValueError("only finite MPS")
    if any(s.dim != 2 for s in psi_S.sites):
        raise ValueError("expected qubit sites (d = 2)")
    psi_S = psi_S.copy()
    psi_S.canonical_form()  # DMRG with the mixer can return a state that is not in canonical form
    lat = protocol_lattice(psi_S.L, meter_sites)
    Bs, SVs = [], [psi_S.get_SL(0)]
    for i, site in enumerate(lat.mps_sites()):
        B = psi_S.get_B(i, form="B").transpose(["p", "vL", "vR"]).to_ndarray()
        E = site_embedding(psi_S.sites[i])  # (4, 2) for the qubit site of psi_S: |s> -> |s>_sys (x) |down>_meter
        Bs.append(np.tensordot(E, B, axes=(1, 0)) if isinstance(site, MergedSite) else B)
        SVs.append(psi_S.get_SR(i))
    return MPS.from_Bflat(lat.mps_sites(), Bs, SVs, bc="finite", dtype=complex, form="B", unit_cell_width=lat.mps_unit_cell_width)


def mps_to_vector(psi: MPS) -> np.ndarray:
    """Dense state vector of a finite MPS on the protocol chain, in the register of ``exact.py`` (small N only).

    ``exact.py`` has a meter on every site; on a site without a meter it is put in |down>
    (``sites.site_embedding``), the state of a meter that is not coupled. The vector has 4**N entries.
    """
    if psi.L > 8:  # 4**8 = 65536 amplitudes (1 MB): the largest size of the dense simulator
        raise ValueError(f"dense vector of 4**{psi.L} entries requested; meant for N <= 8")
    theta = psi.get_theta(0, psi.L).itranspose([f"p{i}" for i in range(psi.L)] + ["vL", "vR"])
    T = theta.to_ndarray()[..., 0, 0] * psi.norm  # finite MPS: trivial virtual legs of dimension 1
    for i, site in enumerate(psi.sites):
        T = np.moveaxis(np.tensordot(site_embedding(site), T, axes=(1, i)), 0, i)
    return T.reshape(-1)


def _site_op(psi: MPS, op: np.ndarray) -> npc.Array:
    site = psi.sites[0]
    return npc.Array.from_ndarray(op, [site.leg, site.leg.conj()], labels=["p", "p*"])


def evolve_collision(psi: MPS, H: SpinHamiltonian, cfg: ProtocolConfig, omega_M: np.ndarray, K: np.ndarray) -> float:
    """Evolve psi in place with H_tot of one collision for t_M; returns the truncation error (eps) of the collision."""
    if H.N == 1:
        U = expm(-1j * cfg.t_M * single_site_hamiltonian(H, float(omega_M[0]), K[0]))
        psi.apply_local_op(0, _site_op(psi, U), unitary=True)
        return 0.0
    model = collision_model(H, cfg.meter_sites, omega_M, K)
    options = {
        "order": cfg.trotter_order,
        "dt": cfg.dt,
        "N_steps": cfg.n_steps,
        "trunc_params": {"chi_max": cfg.chi_max, "svd_min": cfg.svd_min},
        # TrivialLattice counts the whole chain as one ring; TeNPy's limit of 18 sites per ring is meant for 2D cylinders
        "max_N_sites_per_ring": H.N,
    }
    eng = tebd.TEBDEngine(psi, model, options)
    eng.run()
    if abs(eng.evolved_time - cfg.t_M) > 1e-9 * cfg.t_M:
        raise RuntimeError(f"TEBD evolved for {eng.evolved_time}, expected t_M = {cfg.t_M}")
    return float(eng.trunc_err.eps)


def meter_up_probability(psi: MPS, j: int) -> float:
    """<PmeterUp> on site j (psi in canonical form)."""
    p = psi.expectation_value("PmeterUp", sites=[j])[0]
    if abs(p.imag) > 1e-10:
        raise ValueError(f"complex meter probability {p}")
    return float(p.real)


def measure_and_reset(
    psi: MPS, meter_sites: tuple[int, ...], rng: np.random.Generator, svd_min: float
) -> tuple[np.ndarray, np.ndarray]:
    """Born-rule measure-and-reset of every meter, in place, in the order of ``meter_sites``.

    Same rule and same random numbers as ``exact.measure_and_reset_meters``: meter j is measured with
    its probability conditioned on the outcomes of the meters reset before it. Returns the marginal
    probabilities p_up = <PmeterUp>_j of all meters before any reset (the meter excitation probability
    of the collision, as ``exact.meter_up_probabilities``) and the outcomes (1 = meter was up).

    svd_min: after the reset, Schmidt values below svd_min are discarded (the threshold of TEBD).
    The reset leaves the meters in a product state, so the Schmidt values that carried the
    system-meter entanglement become zero; tenpy keeps them unless they are cut, and the bond
    dimension would then overstate the Schmidt rank.
    """
    p_up = np.array([meter_up_probability(psi, j) for j in meter_sites])
    outcomes = np.zeros(len(meter_sites), dtype=int)
    for idx, j in enumerate(meter_sites):
        p_cond = meter_up_probability(psi, j)  # conditioned on the outcomes of meters meter_sites[:idx]
        if rng.random() < p_cond:
            op = "ResetFlip"
            outcomes[idx] = 1
        else:
            op = "ResetKeep"
        if psi.L > 1:
            psi.apply_local_op(j, op, unitary=False, renormalize=True)  # restores the canonical form
        else:  # one site: tenpy has no canonical_form for L = 1; the form is kept, only the norm changes
            psi.apply_local_op(j, op, unitary=True)
            B = psi.get_B(0, form="B")
            psi.set_B(0, B / npc.norm(B), form="B")
    if psi.L > 1:
        psi.canonical_form_finite(renormalize=True, cutoff=svd_min)  # drops the zero Schmidt values
    return p_up, outcomes


def _energy_measurer(H: SpinHamiltonian, meter_sites: tuple[int, ...]):
    """Function psi -> <H_S> on the protocol chain with meters on ``meter_sites``."""
    if H.N == 1:
        h_S = single_site_hamiltonian(H, 0.0, np.zeros((3, 3)))  # H_S (x) 1 on the single site
        return lambda psi: float(np.real(psi.expectation_value(_site_op(psi, h_S))[0]))
    H_MPO = tenpy_merged_model(H, meter_sites).H_MPO
    return lambda psi: float(np.real(H_MPO.expectation_value(psi)))


def _entropies(psi: MPS) -> np.ndarray:
    return np.asarray(psi.entanglement_entropy(), dtype=float) if psi.L > 1 else np.zeros(0)


def run_trajectory(
    cfg: ProtocolConfig,
    rng: np.random.Generator,
    ground_state: MPS | None,
    schedule: tuple[np.ndarray, np.ndarray] | None,
    record_vectors: bool,
) -> dict:
    """One stochastic trajectory from the initial state of the protocol (all system spins up, meters down).

    ``run_trajectory_from`` with psi0 = ``initial_state_N``; see there for the arguments and the returned arrays.
    """
    return run_trajectory_from(
        cfg, initial_state_N(cfg.hamiltonian.N, cfg.meter_sites), rng, ground_state, schedule, record_vectors
    )


def run_trajectory_from(
    cfg: ProtocolConfig,
    psi0: MPS,
    rng: np.random.Generator,
    ground_state: MPS | None,
    schedule: tuple[np.ndarray, np.ndarray] | None,
    record_vectors: bool,
) -> dict:
    """One stochastic trajectory of ``cfg.n_resets`` collisions from psi0 (see the module docstring).

    psi0: MPS on the protocol chain with every meter in |down> (e.g. ``product_state_N``); copied, not modified.

    rng: draws the parameters of each collision (if ``schedule`` is None) and the meter outcomes.
    ground_state: MPS on the protocol chain (``embed_system_mps`` with ``cfg.meter_sites``) whose
    population |<g|psi>|^2 is recorded, or None (not recorded).
    schedule: None (parameters drawn from ``rng`` collision by collision, the random stream of
    ``exact.pure_trajectory_energies``), or (omega_M, K) of shapes (n_resets, k), (n_resets, k, 3, 3)
    from ``sampling.draw_schedule`` (then ``rng`` draws only the outcomes).
    record_vectors: if True, also return 'vectors', the dense state after each reset (n+1, 4**N),
    in the register of ``exact.py`` (``mps_to_vector``, meters not coupled in |down>; small N only,
    for comparisons with exact results).

    Returns arrays indexed by collision: 't' (n+1), 'energy' <H_S> after each reset (n+1),
    'gs_population' (n+1, or None), 'entropy' per bond after each reset (n+1, N-1) and
    'entropy_before_reset' (n, N-1) (von Neumann, natural log), 'chi' max bond dimension after each
    reset (n+1) and 'chi_before_reset' (n), 'trunc_err' per collision (n), 'p_up' (n, k) and
    'outcomes' (n, k).
    """
    H = cfg.hamiltonian
    N, k, n = H.N, len(cfg.meter_sites), cfg.n_resets
    if schedule is not None:
        omega_s, K_s = (np.asarray(x, dtype=float) for x in schedule)
        if omega_s.shape != (n, k) or K_s.shape != (n, k, 3, 3):
            raise ValueError(f"schedule must have shapes {(n, k)}, {(n, k, 3, 3)}, got {omega_s.shape}, {K_s.shape}")
    energy = _energy_measurer(H, cfg.meter_sites)
    psi = psi0.copy()
    if psi.L != N:
        raise ValueError(f"psi0 has {psi.L} sites, the chain has {N}")

    out = {
        "t": cfg.t_M * np.arange(n + 1),
        "energy": np.zeros(n + 1),
        "gs_population": None if ground_state is None else np.zeros(n + 1),
        "entropy": np.zeros((n + 1, max(N - 1, 0))),
        "entropy_before_reset": np.zeros((n, max(N - 1, 0))),
        "chi": np.zeros(n + 1, dtype=int),
        "chi_before_reset": np.zeros(n, dtype=int),
        "trunc_err": np.zeros(n),
        "p_up": np.zeros((n, k)),
        "outcomes": np.zeros((n, k), dtype=int),
        "vectors": np.zeros((n + 1, 4**N), dtype=complex) if record_vectors else None,
    }

    def record_after_reset(i: int) -> None:
        out["energy"][i] = energy(psi)
        out["entropy"][i] = _entropies(psi)
        out["chi"][i] = max(psi.chi) if N > 1 else 1
        if ground_state is not None:
            out["gs_population"][i] = abs(ground_state.overlap(psi)) ** 2
        if record_vectors:
            out["vectors"][i] = mps_to_vector(psi)

    record_after_reset(0)
    for c in range(n):
        if schedule is None:
            omega_M, K = draw_reset(rng, cfg.sampling, k)
        else:
            omega_M, K = omega_s[c], K_s[c]
        for j in cfg.meter_sites:  # the protocol starts every collision with fresh meters
            if meter_up_probability(psi, j) > 1e-12:
                raise RuntimeError(f"meter {j} not in |down> at the start of collision {c}")
        out["trunc_err"][c] = evolve_collision(psi, H, cfg, omega_M, K)
        out["entropy_before_reset"][c] = _entropies(psi)
        out["chi_before_reset"][c] = max(psi.chi) if N > 1 else 1
        out["p_up"][c], out["outcomes"][c] = measure_and_reset(psi, cfg.meter_sites, rng, cfg.svd_min)
        record_after_reset(c + 1)
    return out
