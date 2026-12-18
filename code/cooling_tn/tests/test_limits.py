"""Known limits and checks of the cooling simulator.

Paper 1: J. Langbehn, G. Mouloudakis et al., "Universal cooling of quantum systems via
randomized measurements", arXiv:2506.11964.
Paper 2: G. Mouloudakis, J. Langbehn et al., "Cooling to the Answer: Benchmarking
Dissipative Ground State Preparation Against Quantum Annealing and Quantum Imaginary
Time Evolution".

Letters (a)-(j) follow the list of checks in AGENTS.md. Tests (h) and (i) need the TEBD
trajectory engine (protocol.run_trajectory) and are skipped until it exists.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest
from cooling_tn import exact, models, protocol, rates, reference, sampling, sites
from tenpy.algorithms import tebd
from tenpy.algorithms.exact_diag import ExactDiag
from tenpy.models.lattice import Chain, TrivialLattice


def random_state(rng, dim):
    v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return v / np.linalg.norm(v)


def _chain_in_register(N, meter_sites):
    """Isometry from the protocol chain (merged sites on meter_sites, qubit sites elsewhere) to the register of
    exact.py (a meter on every site). Column = basis state of the chain in kron order of its sites; a site without
    a meter has its meter in |down>. Built from exact.product_state, independently of sites.site_embedding."""
    local = [sites.STATE_LABELS if j in meter_sites else ("up_down", "down_down") for j in range(N)]
    return np.array([exact.product_state(list(labels)) for labels in itertools.product(*local)]).T


# ----------------------------------------------------------------------------------------
# (a) merged d = 4 site and model construction
# ----------------------------------------------------------------------------------------


def test_merged_site_operators():
    """(a) Local basis |s>_sys (x) |m>_meter in kron order; Paulis Hermitian; tau_z|down> = -|down>.

    Source: convention fixed in sites.py (system first, up = index 0, as tenpy SpinHalfSite).
    Exact comparisons (rtol 0).
    """
    site = sites.MergedSite()
    assert list(site.state_labels.keys())[:4] == list(sites.STATE_LABELS)
    for p in sites.AXES:
        sys_op = site.get_op(sites.SYSTEM_OP_NAMES[p]).to_ndarray()
        met_op = site.get_op(sites.METER_OP_NAMES[p]).to_ndarray()
        np.testing.assert_array_equal(sys_op, np.kron(sites.PAULI[p], np.eye(2)))
        np.testing.assert_array_equal(met_op, np.kron(np.eye(2), sites.PAULI[p]))
        np.testing.assert_array_equal(sys_op, sys_op.conj().T)
        np.testing.assert_array_equal(met_op, met_op.conj().T)
    tau_z = site.get_op("Tauz").to_ndarray()
    sigma_z = site.get_op("Sigmaz").to_ndarray()
    for label, s_val, m_val in [("up_up", 1, 1), ("up_down", 1, -1), ("down_up", -1, 1), ("down_down", -1, -1)]:
        e = np.zeros(4)
        e[site.state_labels[label]] = 1.0
        np.testing.assert_array_equal(tau_z @ e, m_val * e)
        np.testing.assert_array_equal(sigma_z @ e, s_val * e)


def test_qubit_site_and_chain_layout():
    """(a) A site without a meter is a qubit site (d = 2) with the system Paulis of the merged site under the same
    names and up = 0 (sigma_z|up> = +|up>); protocol_sites puts merged sites exactly on the meter sites; the
    embedding of a qubit site into the register of exact.py is |s> -> |s>|down> (exact comparisons)."""
    q = sites.qubit_site()
    assert q.dim == 2 and q.state_labels[sites.QUBIT_INITIAL_LABEL] == sites.UP
    for p in sites.AXES:
        np.testing.assert_array_equal(q.get_op(sites.SYSTEM_OP_NAMES[p]).to_ndarray(), sites.PAULI[p])
    layout = sites.protocol_sites(5, (4, 1))
    assert [s.dim for s in layout] == [2, 4, 2, 2, 4]
    assert sites.initial_labels(layout) == ["up", "up_down", "up", "up", "up_down"]
    E = sites.site_embedding(q)
    for s_val, label in ((sites.UP, "up_down"), (sites.DOWN, "down_down")):
        np.testing.assert_array_equal(E[:, s_val], exact.product_state([label]))
    with pytest.raises(ValueError):
        sites.protocol_sites(3, (3,))


def test_onsite_meter_hamiltonian():
    """(a) h = (omega/2) 1(x)tau_z + sum K_ab sigma_a(x)tau_b is Hermitian and matches paper 1, Eq. (24).

    For K[:, x] = (gamma/2) n the coupling is (gamma/2)(n.sigma)(x)tau_x. Exact up to rounding.
    """
    rng = np.random.default_rng(1)
    n = sampling.isotropic_directions(rng, 1)[0]
    gamma, omega = 0.3, 1.7
    K = sampling.isotropic_coupling_matrices(n, gamma)
    h = sites.onsite_meter_hamiltonian(omega, K)
    n_sigma = sum(n[a] * sites.PAULI[p] for a, p in enumerate(sites.AXES))
    expected = 0.5 * omega * np.kron(np.eye(2), sites.PAULI["Z"]) + 0.5 * gamma * np.kron(n_sigma, sites.PAULI["X"])
    np.testing.assert_allclose(h, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(h, h.conj().T, rtol=0, atol=0)


@pytest.mark.parametrize("H", [models.heisenberg_chain(3, 1.0, 1.2, 0.7), models.tfim_chain(3, 1.0, 1.2)])
@pytest.mark.parametrize("meter_sites", [(0, 1, 2), (2,), (1,)], ids=["all_meters", "edge_meter", "middle_meter"])
def test_tenpy_merged_model_equals_dense(H, meter_sites):
    """(a) The tenpy model on the protocol chain equals H_S (x) 1_M of the dense simulator.

    Both are built from the same SpinHamiltonian by independent code (tenpy MPO vs sparse
    kron products); equality also confirms that both use the same merged basis order. With
    meters on some sites only, the chain has qubit sites elsewhere and equals the dense H_S
    restricted to those meters in |down> (_chain_in_register), a subspace H_S does not leave.
    """
    ed = ExactDiag(models.tenpy_merged_model(H, meter_sites))
    ed.build_full_H_from_mpo()
    P = _chain_in_register(H.N, meter_sites)
    H_dense = exact.merged_system_hamiltonian(H).toarray()
    np.testing.assert_allclose(ed.full_H.to_ndarray(), P.conj().T @ H_dense @ P, rtol=0, atol=1e-13)
    np.testing.assert_allclose(H_dense @ P - P @ (P.conj().T @ H_dense @ P), 0, rtol=0, atol=1e-13)


def test_lattice_models():
    """(a) Square lattice bonds: the 3 x 2 lattice (paper 1, Fig. 7c, configuration #2) has 7 bonds and a
    1-site-wide lattice is the chain; the Heisenberg model on chain bonds equals heisenberg_chain (exact)."""
    assert models.square_lattice_bonds(3, 2) == ((0, 2), (0, 1), (1, 3), (2, 4), (2, 3), (3, 5), (4, 5))
    assert models.square_lattice_bonds(5, 1) == ((0, 1), (1, 2), (2, 3), (3, 4))
    H_lat = models.heisenberg_lattice(5, models.square_lattice_bonds(5, 1), 1.0, 1.2, 0.7, name="chain")
    H_chain = models.heisenberg_chain(5, 1.0, 1.2, 0.7)
    diff = exact.system_hamiltonian(H_lat) - exact.system_hamiltonian(H_chain)
    assert abs(diff).max() == 0


@pytest.mark.parametrize("meter_sites", [(0, 1, 2, 3), (3,), (0, 2)])
def test_initial_state(meter_sites):
    """(a) Initial MPS: every system spin up (<sigma_z> = +1), every meter down (<tau_z> = -1); the sites without a
    meter are qubit sites (d = 2)."""
    psi = protocol.initial_state(models.tenpy_merged_model(models.tfim_chain(4, 1.0, 2.0), meter_sites))
    assert [s.dim for s in psi.sites] == [4 if j in meter_sites else 2 for j in range(4)]
    np.testing.assert_allclose(psi.expectation_value("Sigmaz"), 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(psi.expectation_value("Tauz", sites=list(meter_sites)), -1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "H, meter_sites, coupling",
    [
        (models.heisenberg_chain(3, 1.0, 1.2, 0.7), (0, 1, 2), "isotropic_independent"),
        (models.tfim_chain(3, 1.0, 1.2), (2,), "fixed"),
        (models.heisenberg_chain(3, 1.0, 1.2, 0.7), (2, 0), "isotropic_independent"),
    ],
    ids=["xyz_all_meters", "tfim_edge_meter", "xyz_two_meters"],
)
def test_tenpy_collision_model_equals_dense(H, meter_sites, coupling):
    """(a) The tenpy collision model (protocol.CollisionChainModel: H_S plus on-site meter terms added by
    operator name, products like 'Sigmax Taux') equals exact.collision_hamiltonian (independent code), for a
    meter on every site, one meter at the chain end and two meters (qubit sites, d = 2, elsewhere: compared
    with the dense H_tot restricted to the uncoupled meters in |down>, a subspace H_tot does not leave).
    Exact up to rounding (atol 1e-13)."""
    rng = np.random.default_rng(21)
    cfg = sampling.SamplingConfig(
        gamma=0.7, splitting="uniform", coupling=coupling, omega_min=0.0, omega_max=5.0, weights=(1.0, 0.5, 0.2)
    )
    omega, K = sampling.draw_reset(rng, cfg, len(meter_sites))
    if coupling == "fixed":  # make every entry of K non-zero, so that all nine operator products are tested
        K = K + 0.1 * rng.normal(size=K.shape)
    ed = ExactDiag(protocol.collision_model(H, meter_sites, omega, K))
    ed.build_full_H_from_mpo()
    dense = exact.collision_hamiltonian(exact.merged_system_hamiltonian(H), H.N, meter_sites, omega, K).toarray()
    P = _chain_in_register(H.N, meter_sites)
    np.testing.assert_allclose(ed.full_H.to_ndarray(), P.conj().T @ dense @ P, rtol=0, atol=1e-13)
    np.testing.assert_allclose(dense @ P - P @ (P.conj().T @ dense @ P), 0, rtol=0, atol=1e-13)


class _OneCellCollisionModel(protocol.CollisionChainModel):
    """protocol.CollisionChainModel on a one-cell TrivialLattice, the lattice of the protocol chain with meters on
    some sites only; used to compare it with the Chain that protocol_lattice returns for a meter on every site."""

    def init_lattice(self, model_params):
        site_list = sites.protocol_sites(model_params["hamiltonian"].N, tuple(model_params["meter_sites"]))
        return TrivialLattice(site_list, bc="open", bc_MPS="finite")


def test_all_meter_chain_equals_one_cell_lattice():
    """(a) With a meter on every site the protocol chain is a tenpy Chain, otherwise a one-cell TrivialLattice
    (models.protocol_lattice). The two differ only in tenpy's lattice labels: for the collision Hamiltonian of the
    N = 4 XYZ chain with a meter on every site, both lattices give the same sites, the same bond Hamiltonians and
    MPO (exact), and the same state after TEBD (order 2, dt = 0.1/J, 20 steps, no truncation), within rounding."""
    H = models.heisenberg_chain(4, 1.0, 1.2, 0.7)
    meter_sites = (0, 1, 2, 3)
    assert isinstance(models.protocol_lattice(4, meter_sites), Chain)
    assert isinstance(models.protocol_lattice(4, (3,)), TrivialLattice)
    rng = np.random.default_rng(8)
    cfg = sampling.SamplingConfig(gamma=0.7, splitting="uniform", coupling="isotropic_independent", omega_min=0.0, omega_max=5.0)
    omega, K = sampling.draw_reset(rng, cfg, len(meter_sites))
    params = {"hamiltonian": H, "meter_sites": meter_sites, "omega_M": omega, "K": K}
    m_chain, m_cell = protocol.CollisionChainModel(params), _OneCellCollisionModel(params)
    assert isinstance(m_chain.lat, Chain) and isinstance(m_cell.lat, TrivialLattice)
    assert [s.dim for s in m_chain.lat.mps_sites()] == [s.dim for s in m_cell.lat.mps_sites()] == [4] * 4
    for i in range(1, H.N):  # H_bond[i] acts on sites (i-1, i); H_bond[0] is None for a finite chain
        np.testing.assert_array_equal(m_chain.H_bond[i].to_ndarray(), m_cell.H_bond[i].to_ndarray())
    eds = [ExactDiag(m) for m in (m_chain, m_cell)]
    for ed in eds:
        ed.build_full_H_from_mpo()
    np.testing.assert_array_equal(eds[0].full_H.to_ndarray(), eds[1].full_H.to_ndarray())
    options = {"order": 2, "dt": 0.1, "N_steps": 20, "trunc_params": {"chi_max": 256, "svd_min": 1e-14}}
    vectors = []
    for m in (m_chain, m_cell):
        psi = protocol.initial_state(m)
        tebd.TEBDEngine(psi, m, options).run()
        vectors.append(protocol.mps_to_vector(psi))
    np.testing.assert_allclose(vectors[0], vectors[1], rtol=0, atol=1e-13)
    assert np.linalg.norm(vectors[0] - protocol.mps_to_vector(protocol.initial_state(m_chain))) > 0.1  # the state did evolve


def test_embedded_ground_state_and_dense_vector():
    """(a) protocol.embed_system_mps puts the DMRG ground state of H_S (qubit sites) on the protocol chain with all
    meters in |down>: its dense vector (protocol.mps_to_vector, same basis order as exact.py, a meter in |down> on
    every site without one) equals exact.embed_system_state of the ED ground state up to a phase (N = 4 chain of
    paper 1, Fig. 5, unique ground state; DMRG converged to 1e-12 in energy, so the overlap is 1 within 1e-10),
    for meters on every site, at the chain end, and on sites 0 and 2. The initial MPS equals exact.initial_state
    for N = 1 and 3, with meters on every site and on some sites."""
    H = models.heisenberg_chain(4, 1.0, 1.2, 0.7)
    _, psi0, _ = reference.dmrg_ground_state(H, chi_max=32, svd_min=1e-14, max_E_err=1e-13, max_sweeps=30)
    _, V = np.linalg.eigh(exact.system_hamiltonian(H).toarray())
    for meter_sites in [(0, 1, 2, 3), (3,), (0, 2)]:
        v = protocol.mps_to_vector(protocol.embed_system_mps(psi0, meter_sites))
        np.testing.assert_allclose(abs(np.vdot(exact.embed_system_state(V[:, 0], 4), v)), 1.0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=0, atol=1e-12)
    for N, meter_sites in [(1, (0,)), (3, (0, 1, 2)), (3, (2,)), (3, (0, 2))]:
        np.testing.assert_array_equal(protocol.mps_to_vector(protocol.initial_state_N(N, meter_sites)), exact.initial_state(N))


def test_dense_batch_hamiltonian_equals_sparse():
    """(a) collision_hamiltonians_dense and collision_hamiltonian build the same H_tot (exact)."""
    rng = np.random.default_rng(2)
    H = models.heisenberg_chain(2, 1.0, 1.2, 0.7)
    Hm = exact.merged_system_hamiltonian(H)
    cfg = sampling.SamplingConfig(gamma=0.2, splitting="uniform", coupling="isotropic_independent", omega_min=0.0, omega_max=5.0)
    omega, K = sampling.draw_reset(rng, cfg, 2)
    dense = exact.collision_hamiltonians_dense(Hm, 2, [0, 1], omega[None], K[None])[0]
    np.testing.assert_allclose(dense, exact.collision_hamiltonian(Hm, 2, [0, 1], omega, K).toarray(), rtol=0, atol=1e-14)


# ----------------------------------------------------------------------------------------
# (b) sampling
# ----------------------------------------------------------------------------------------


def test_splittings_positive_and_bounded():
    """(b) Meter splittings are non-negative (paper 1, Sec. II C: positivity sets the direction of energy flow)."""
    rng = np.random.default_rng(3)
    u = sampling.uniform_splittings(rng, 100_000, 0.1, 3.0)
    assert u.min() >= 0.1 and u.max() < 3.0
    hg = sampling.half_gaussian_splittings(rng, 100_000, 2.0)
    assert hg.min() >= 0.0
    with pytest.raises(ValueError):
        sampling.uniform_splittings(rng, 10, -1.0, 1.0)


def test_same_seed_same_draws():
    """(b) Reproducibility: the same seed gives bit-identical draws; different trajectories differ."""
    cfg = sampling.SamplingConfig(gamma=0.03, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=10.0)
    draws = []
    for _ in range(2):
        rngs = sampling.trajectory_rngs(seed=1234, n_traj=3)
        draws.append([sampling.draw_reset(r, cfg, 4) for r in rngs])
    for (o1, K1), (o2, K2) in zip(draws[0], draws[1]):
        np.testing.assert_array_equal(o1, o2)
        np.testing.assert_array_equal(K1, K2)
    assert not np.array_equal(draws[0][0][0], draws[0][1][0])


def test_shared_and_independent_directions():
    """(b) 'isotropic_shared' (reference implementation) gives all meters the same coupling matrix
    in one reset; 'isotropic_independent' gives different ones. Both have K[:, x] = (gamma/2) n with
    |n| = 1 and all other entries zero (paper 1, Eq. 24)."""
    rng = np.random.default_rng(10)
    for coupling in ("isotropic_shared", "isotropic_independent"):
        cfg = sampling.SamplingConfig(gamma=0.2, splitting="uniform", coupling=coupling, omega_min=0.0, omega_max=5.0)
        _, K = sampling.draw_reset(rng, cfg, 4)
        np.testing.assert_allclose(np.linalg.norm(K[:, :, 0], axis=1), 0.1, rtol=1e-14)
        assert np.all(K[:, :, 1:] == 0)
        same = all(np.array_equal(K[0], K[j]) for j in range(1, 4))
        assert same == (coupling == "isotropic_shared")


def test_quasi_random_parameter_mapping():
    """(b) Inverse-CDF map from the unit cube to reset parameters: uniform and half-Gaussian splittings,
    one direction for all meters ('isotropic_shared') or one per meter, and Sobol points that reproduce
    the sphere moments <n_a n_b> = delta_ab / 3 (tolerance 1e-3 for 2^12 points)."""
    u = np.array([[0.0, 0.5, 0.25, 0.75, 0.5], [0.999, 0.1, 0.9, 0.0, 0.0]])
    cfg = sampling.SamplingConfig(gamma=0.2, splitting="uniform", coupling="isotropic_shared", omega_min=1.0, omega_max=3.0)
    omega, K = sampling.reset_parameters_from_unit(u, cfg, 3)
    np.testing.assert_allclose(omega[0], [1.0, 2.0, 1.5])
    # cos(theta) = 2 * 0.75 - 1 = 0.5, phi = 2 pi * 0.5 = pi: n = (-sqrt(0.75), 0, 0.5), K[:, x] = (gamma/2) n
    np.testing.assert_allclose(K[0, :, :, 0], np.tile([-0.1 * np.sqrt(0.75), 0.0, 0.05], (3, 1)), atol=1e-15)
    assert np.array_equal(K[1, 0], K[1, 2])
    cfg_hg = sampling.SamplingConfig(gamma=0.2, splitting="half_gaussian", coupling="isotropic_independent", sigma=2.0)
    omega_hg, _K_hg = sampling.reset_parameters_from_unit(np.full((1, 6), 0.5), cfg_hg, 2)
    np.testing.assert_allclose(omega_hg, 2.0 * 0.6744897501960817, rtol=1e-12)  # median of |N(0, sigma)|
    pts = sampling.sobol_unit_samples(2, 12, seed=3)
    cfg_one = sampling.SamplingConfig(gamma=2.0, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=1.0)
    _, K1 = sampling.reset_parameters_from_unit(np.column_stack([np.zeros(len(pts)), pts]), cfg_one, 1)
    n = K1[:, 0, :, 0]  # (gamma/2) n with gamma = 2
    np.testing.assert_allclose(n.T @ n / len(n), np.eye(3) / 3, atol=1e-3)


def test_isotropic_directions_moments():
    """(b) Directions are unit vectors with <n_a> = 0 and <n_a n_b> = delta_ab / 3 (uniform on the sphere).

    Monte Carlo with 2e5 samples: tolerance 5 standard errors (std of n_a is 1/sqrt(3), of n_a n_b at most ~0.3).
    """
    rng = np.random.default_rng(4)
    n_samples = 200_000
    n = sampling.isotropic_directions(rng, n_samples)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, rtol=0, atol=1e-14)
    se = 5.0 / np.sqrt(n_samples)
    np.testing.assert_allclose(n.mean(axis=0), 0.0, atol=se)
    np.testing.assert_allclose(n.T @ n / n_samples, np.eye(3) / 3.0, atol=se)


def test_isotropic_quadrature_exact_moments():
    """(b) The deterministic quadrature reproduces sphere averages exactly: <n_a n_b> = delta/3, <n_z^4> = 1/5, <n_x^2 n_y^2> = 1/15."""
    n, w = sampling.isotropic_quadrature(n_theta=8, n_phi=5)
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-14)
    np.testing.assert_allclose(np.einsum("k,ka,kb->ab", w, n, n), np.eye(3) / 3.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(w @ n[:, 2] ** 4, 1.0 / 5.0, rtol=1e-13)
    np.testing.assert_allclose(w @ (n[:, 0] ** 2 * n[:, 1] ** 2), 1.0 / 15.0, rtol=1e-13)


def test_coupling_conventions():
    """(b) Paper 1, Eq. (24): K[:, x] = (gamma/2) n; paper 2, Eq. (2): K = gamma diag(w) (no factor 1/2)."""
    n = np.array([0.6, 0.0, 0.8])
    K1 = sampling.isotropic_coupling_matrices(n, 0.2)
    np.testing.assert_allclose(K1[:, 0], 0.1 * n, rtol=0, atol=1e-16)
    assert np.all(K1[:, 1:] == 0)
    K2 = sampling.fixed_coupling_matrices((1.0, 1.0, 0.0), 0.1, 3)
    np.testing.assert_array_equal(K2[2], np.diag([0.1, 0.1, 0.0]))


# ----------------------------------------------------------------------------------------
# (c) no coupling: no cooling, no heating
# ----------------------------------------------------------------------------------------


def test_gamma_zero_conserves_energy():
    """(c) gamma = 0: H_tot = H_S + sum (omega/2) tau_z, so <H_S> is conserved, meters stay in |down>,
    and rho_S evolves unitarily with H_S alone. Exact up to expm_multiply rounding (atol 1e-10).
    """
    rng = np.random.default_rng(5)
    N = 3
    H = models.heisenberg_chain(N, 1.0, 1.2, 0.7)
    Hm = exact.merged_system_hamiltonian(H)
    psi = exact.embed_system_state(random_state(rng, 2**N), N)
    omega = np.array([0.7, 2.3, 4.1])
    K = np.zeros((N, 3, 3))
    t_M = 30.0
    psi_t = exact.evolve(exact.collision_hamiltonian(Hm, N, range(N), omega, K), psi, t_M)
    np.testing.assert_allclose(exact.expectation(Hm, psi_t), exact.expectation(Hm, psi), rtol=0, atol=1e-10)
    np.testing.assert_allclose(exact.meter_up_probabilities(psi_t, N, range(N)), 0.0, rtol=0, atol=1e-12)
    U_S = exact.propagators(exact.system_hamiltonian(H).toarray(), t_M)
    rho0 = exact.system_density_matrix(psi, N)
    np.testing.assert_allclose(exact.system_density_matrix(psi_t, N), U_S @ rho0 @ U_S.conj().T, rtol=0, atol=1e-10)


# ----------------------------------------------------------------------------------------
# (d) meter reset: unravelling equals the channel
# ----------------------------------------------------------------------------------------


def test_reset_kraus_complete_and_channel_is_partial_trace():
    """(d) sum_k K_k^dag K_k = 1 and the exact reset channel gives Tr_M[rho] (x) |down..><down..| (N = 3)."""
    np.testing.assert_allclose(
        sites.RESET_KEEP.conj().T @ sites.RESET_KEEP + sites.RESET_FLIP.conj().T @ sites.RESET_FLIP, np.eye(4), atol=0
    )
    rng = np.random.default_rng(6)
    N = 3
    A = rng.normal(size=(4**N, 4**N)) + 1j * rng.normal(size=(4**N, 4**N))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    out = exact.reset_channel(rho, N, range(N))
    rho_S = exact.reduce_to_system(rho, N)
    expected = np.zeros_like(rho)
    cols = exact.meters_down_columns(N)
    expected[np.ix_(cols, cols)] = rho_S
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("meter_sites", [(0, 1, 2), (2,)])
def test_measure_and_reset_unravels_the_channel(meter_sites):
    """(d) Born-rule measure-and-reset: every sample is normalized with the reset meters in |down>,
    untouched meters unchanged, and the sample average equals the exact reset channel.

    Layouts: a meter on every site (paper 1) and one meter at the chain end (paper 2).
    Monte Carlo with 4000 samples: tolerance 5 standard errors per matrix element.
    """
    rng = np.random.default_rng(7)
    N = 3
    psi = random_state(rng, 4**N)
    exact_out = exact.reset_channel(np.outer(psi, psi.conj()), N, meter_sites)
    n_samples = 4000
    acc = np.zeros((4**N, 4**N), dtype=complex)
    acc2 = np.zeros((4**N, 4**N))
    others = [j for j in range(N) if j not in meter_sites]
    p_up_before = exact.meter_up_probabilities(psi, N, others)
    for _ in range(n_samples):
        out, _ = exact.measure_and_reset_meters(psi, N, meter_sites, rng)
        np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(exact.meter_up_probabilities(out, N, meter_sites), 0.0, atol=1e-15)
        r = np.outer(out, out.conj())
        acc += r
        acc2 += np.abs(r) ** 2
    mean = acc / n_samples
    se = np.sqrt(np.maximum(acc2 / n_samples - np.abs(mean) ** 2, 0.0) / n_samples)
    assert np.all(np.abs(mean - exact_out) <= 5 * se + 1e-12)
    for k, j in enumerate(others):  # meters outside the layout keep P(up) under the channel
        tau_z = exact.pauli_string({2 * j + 1: "Z"}, 2 * N).toarray()
        p_up_after = 0.5 * (1.0 + np.trace(exact_out @ tau_z).real)
        np.testing.assert_allclose(p_up_after, p_up_before[k], rtol=0, atol=1e-14)


def test_trajectory_average_equals_collision_channel():
    """(d) One full collision (paper 1, Eq. 2): averaging the pure-state trajectory over meter
    outcomes reproduces rho_S' = sum_m K_m rho_S K_m^dag with K_m = <m|U|down..> (N = 2).

    The evolved state is computed once; only the reset is sampled (4000 samples, 5 standard errors).
    """
    rng = np.random.default_rng(8)
    N = 2
    H = models.heisenberg_chain(N, 1.0, 1.2, 0.7)
    Hm = exact.merged_system_hamiltonian(H)
    cfg = sampling.SamplingConfig(gamma=0.5, splitting="uniform", coupling="isotropic_independent", omega_min=0.0, omega_max=6.0)
    omega, K = sampling.draw_reset(rng, cfg, N)
    t_M = 3.0
    psi_S = random_state(rng, 2**N)
    psi = exact.embed_system_state(psi_S, N)
    # exact channel from the dense propagator
    S = exact.collision_superoperators(exact.collision_hamiltonians_dense(Hm, N, range(N), omega[None], K[None]), t_M, N)[0]
    rho_exact = (S @ np.outer(psi_S, psi_S.conj()).reshape(-1)).reshape(2**N, 2**N)
    # sampled trajectories
    psi_t = exact.evolve(exact.collision_hamiltonian(Hm, N, range(N), omega, K), psi, t_M)
    n_samples = 4000
    acc = np.zeros((2**N, 2**N), dtype=complex)
    acc2 = np.zeros((2**N, 2**N))
    for _ in range(n_samples):
        out, _ = exact.measure_and_reset_meters(psi_t, N, range(N), rng)
        r = exact.system_density_matrix(out, N)
        acc += r
        acc2 += np.abs(r) ** 2
    mean = acc / n_samples
    se = np.sqrt(np.maximum(acc2 / n_samples - np.abs(mean) ** 2, 0.0) / n_samples)
    assert np.all(np.abs(mean - rho_exact) <= 5 * se + 1e-12)


REFERENCE_DATA = Path(__file__).parent / "data" / "reference_N3_seed1_mean.txt"


def test_matches_reference_implementation():
    """(d) The dense channel evolution reproduces the reference implementation
    code/reference/Passive_cooling_stochastic_directions.py (Python port of the Mathematica notebook
    Passive_cooling_stochastic_directions.nb) for its own parameters: open XYZ chain N = 3,
    J = (1, 1.2, 0.7), one meter per site, coupling (gamma/2)(n.sigma) tau_x with gamma = 0.08 and one
    direction per reset shared by all meters, omega_M uniform on [0, 10], t_M = 30, 400 collisions,
    mean over 10 random schedules drawn from one generator with seed 1.

    The schedules are computed with exact.schedule_states (used in notebook 02), sharing one generator.
    Reference data: lista1Mean_seed1.txt written by
    `python code/reference/Passive_cooling_stochastic_directions.py --seed 1 --outdir <dir>`.
    The random numbers are the same, so the agreement is exact up to rounding (observed 2e-12).
    """
    ref = np.loadtxt(REFERENCE_DATA)
    N, n_coll, n_sched, t_M = 3, 400, 10, 30.0
    H = models.heisenberg_chain(N, 1.0, 1.2, 0.7)
    cfg = sampling.SamplingConfig(gamma=0.08, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=10.0)
    rng = np.random.default_rng(1)  # one stream for all schedules, as in the reference
    energies = [exact.schedule_excess_energies(H, range(N), cfg, t_M, n_coll, rng, chunk_size=100) for _ in range(n_sched)]
    np.testing.assert_allclose(ref[:, 0], t_M * np.arange(n_coll + 1), rtol=1e-14)
    np.testing.assert_allclose(np.mean(energies, axis=0), ref[:, 1], rtol=0, atol=1e-9)


def test_level_and_sector_populations():
    """(d) Observables of a schedule: the populations of the energy levels and of the S^z sectors are
    non-negative and sum to one, give back Tr[H_S rho] - E0 and Tr[S^z rho], and are a delta on the
    initial all-up state (a level of the XXZ chain and the sector S^z = N/2)."""
    N = 3
    H = models.heisenberg_chain(N, 1.0, 1.0, 1.4)
    cfg = sampling.SamplingConfig(gamma=0.5, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=8.0)
    rhos = exact.schedule_states(H, range(N), cfg, 3.0, 20, 7, chunk_size=10)
    E, P = exact.level_populations(H, rhos, 1e-9)
    assert P.min() > -1e-12
    np.testing.assert_allclose(P.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(P @ (E - E[0]), exact.excess_energies(H, rhos), rtol=0, atol=1e-10)
    e_up = 1.4 * (N - 1)
    np.testing.assert_allclose(P[0], (np.abs(E - e_up) < 1e-9).astype(float), atol=1e-12)
    M, Q = exact.sz_sector_populations(rhos, N)
    np.testing.assert_allclose(M, [1.5, 0.5, -0.5, -1.5])
    np.testing.assert_allclose(Q.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    Sz = 0.5 * sum(exact.pauli_string({i: "Z"}, N) for i in range(N)).toarray()
    np.testing.assert_allclose(Q @ M, np.einsum("nij,ji->n", rhos, Sz).real, rtol=0, atol=1e-12)
    np.testing.assert_allclose(Q[0], [1.0, 0.0, 0.0, 0.0], atol=1e-14)


# ----------------------------------------------------------------------------------------
# (e) single qubit: exact solution and cooling limits of paper 1
# ----------------------------------------------------------------------------------------


def _qubit_superoperators(omega_M, K, t_M):
    """Per-realization system superoperators of one collision for H_S = sigma_z / 2 (omega_S = 1)."""
    Hm = exact.merged_system_hamiltonian(models.single_qubit(1.0))
    return exact.collision_superoperators(exact.collision_hamiltonians_dense(Hm, 1, [0], omega_M[:, None], K[:, None]), t_M, 1)


@pytest.mark.parametrize("gamma, t_M", [(0.1, 50.0), (0.03, 200.0)])
def test_qubit_xx_exact_probabilities(gamma, t_M):
    """(e) XX coupling (gamma/2) sigma_x tau_x: one collision moves |up> -> |down> with probability
    C = F(omega_M - omega_S) and |down> -> |up> with H = F(omega_M + omega_S),
    F = gamma^2/(gamma^2+x^2) sin^2(t_M sqrt(gamma^2+x^2)/2) (paper 1, Eqs. C37-C39). Exact (atol 1e-12).
    """
    omega_M = np.linspace(0.05, 3.0, 61)
    K = sampling.isotropic_coupling_matrices(np.tile([1.0, 0.0, 0.0], (omega_M.size, 1)), gamma)
    S = _qubit_superoperators(omega_M, K, t_M)
    # row-major vec: index 0 = rho_up,up, index 3 = rho_down,down
    np.testing.assert_allclose(S[:, 3, 0], exact.qubit_xx_cooling_probability(omega_M, 1.0, gamma, t_M), rtol=0, atol=1e-12)
    np.testing.assert_allclose(S[:, 0, 3], exact.qubit_xx_heating_probability(omega_M, 1.0, gamma, t_M), rtol=0, atol=1e-12)


def test_qubit_averaged_map_fixed_point():
    """(e) The fixed point of the averaged map (paper 1, Eqs. 3, 5) has excited population
    q* = H/(C+H) (Eq. 17), with C, H averaged over the same omega_M nodes. Checks the batch
    channel machinery and the fixed-point solver against the analytic recurrence; exact up to rounding.
    """
    gamma, t_M = 0.1, 20.0
    omega_M = np.linspace(0.1, 3.0, 4001)
    weights = np.full(omega_M.size, 1.0 / omega_M.size)
    K = sampling.isotropic_coupling_matrices(np.tile([1.0, 0.0, 0.0], (omega_M.size, 1)), gamma)
    Hm = exact.merged_system_hamiltonian(models.single_qubit(1.0))
    S = exact.averaged_system_channels(
        exact.collision_hamiltonians_dense(Hm, 1, [0], omega_M[:, None], K[:, None]), weights, [t_M], 1
    )[0]
    rho = exact.channel_fixed_point(S, tol=1e-10)
    C = weights @ exact.qubit_xx_cooling_probability(omega_M, 1.0, gamma, t_M)
    H = weights @ exact.qubit_xx_heating_probability(omega_M, 1.0, gamma, t_M)
    np.testing.assert_allclose(rho[0, 0].real, H / (C + H), rtol=1e-9)


def test_qubit_averaged_map_structure():
    """(e) Isotropic directions with 3 equally spaced phi: rotating n about z only multiplies the coherences by
    exp(+-i phi), so after the phi-average the averaged map does not couple populations and coherences, the populations
    follow the Markov matrix [[1 - C, H], [C, 1 - H]], and the fixed point has excited population H/(C + H)
    (paper 1, Eqs. 17-18). gamma = 0.1, t_M = 20, omega_M uniform on [0.1, 3]. Exact up to rounding.
    """
    dirs, w = sampling.isotropic_quadrature(16, 3)
    S = exact.qubit_averaged_maps(0.1, [20.0], 0.1, 3.0, 400, dirs, w, chunk_size=100_000)[0]
    pop, coh = [0, 3], [1, 2]
    np.testing.assert_allclose(S[np.ix_(pop, coh)], 0.0, atol=1e-12)
    np.testing.assert_allclose(S[np.ix_(coh, pop)], 0.0, atol=1e-12)
    C, H = exact.qubit_cooling_heating(S)
    np.testing.assert_allclose(S[0, 0].real, 1.0 - C, atol=1e-12)
    np.testing.assert_allclose(S[3, 3].real, 1.0 - H, atol=1e-12)
    E = exact.qubit_steady_state_energies(0.1, [20.0], 0.1, 3.0, 400, dirs, w, chunk_size=100_000)[0]
    np.testing.assert_allclose(E, H / (C + H), rtol=1e-8)


@pytest.mark.parametrize("gamma, t_M", [(1e-2, 1e3), (1e-3, 1e2)])
def test_qubit_xx_cooling_limit_broad_distribution(gamma, t_M):
    """(e) Steady-state energy for XX coupling and omega_M uniform on [0, omega_max], omega_max = 100 omega_S:
    E_S,inf ~ gamma / (pi J(gamma t_M)), J(x) = int_0^x J_0 (paper 1, Eq. 20), which tends to
    gamma/pi for gamma t_M >> 1 (first case, gamma t_M = 10) and 1/(pi t_M) for gamma t_M << 1
    (second case, gamma t_M = 0.1).

    The exact value |omega_S| H/(C+H) (Eqs. 17-18) uses the exact probabilities (Eq. C37, checked
    against the simulator above) averaged with a converged midpoint rule (2e6 nodes, relative
    quadrature error < 1e-6). Tolerance 3%: Eq. (20) has relative corrections
    O(max(omega_S, gamma, 1/t_M) / omega_max) = 1e-2 and O(1/(omega_S t_M)) <= 1e-2 (App. C 6).
    """
    omega_S, omega_max, n = 1.0, 100.0, 2_000_000
    omega_M = (np.arange(n) + 0.5) * omega_max / n
    C = exact.qubit_xx_cooling_probability(omega_M, omega_S, gamma, t_M).mean()
    H = exact.qubit_xx_heating_probability(omega_M, omega_S, gamma, t_M).mean()
    E = exact.qubit_steady_state_energy(C, H, omega_S)
    np.testing.assert_allclose(E, exact.qubit_xx_cooling_limit_broad(gamma, t_M), rtol=0.03)
    limit = gamma / np.pi if gamma * t_M > 1 else 1.0 / (np.pi * t_M)
    np.testing.assert_allclose(E, limit, rtol=0.10)  # gamma t_M = 10 and 0.1 are not deep in either limit


@pytest.mark.parametrize("gamma, t_M", [(1e-1, 1e2), (1e-3, 1e2)])
def test_qubit_isotropic_cooling_limit_broad_distribution(gamma, t_M):
    """(e) Isotropic directions, omega_M uniform on [0, omega_max], omega_max = 100 omega_S: the fixed
    point of the exact averaged map equals <gamma_perp^2> / (pi <gamma_perp J(gamma_perp t_M)>)
    (paper 1, App. C 6-7; limit 8 gamma / (3 pi^2), Eq. C84), for gamma t_M = 10 and 0.1.

    Quadrature as in notebook 01 (4 omega_M nodes per period 2 pi / t_M, 16 Gauss-Legendre nodes in
    cos(theta), 3 phi; doubling the theta nodes changes E by < 1e-5). Tolerance 3%: corrections
    O(max(omega_S, gamma, 1/t_M) / omega_max) = 1e-2, O(1/(omega_S t_M)) = 1e-2 and O(gamma^2) (App. C 6);
    the observed deviations are 1.5%.
    """
    omega_max = 100.0
    n_omega = int(np.ceil(4 * omega_max * t_M / (2 * np.pi)))
    dirs, w = sampling.isotropic_quadrature(16, 3)
    E = exact.qubit_steady_state_energies(gamma, [t_M], 0.0, omega_max, n_omega, dirs, w, chunk_size=200_000)[0]
    dirs_f, w_f = sampling.isotropic_quadrature(200, 1)
    np.testing.assert_allclose(E, exact.qubit_isotropic_cooling_limit_broad_finite_t(gamma, t_M, dirs_f, w_f), rtol=0.03)


def test_weak_coupling_rate_isotropic_qubit():
    """(e) Paper 1, Eq. (31): P(down <- up) ~ (pi/2) gamma^2 t_M p(omega_S) |<down|A|up>|^2.
    For isotropic A = n.sigma the average |<down|A|up>|^2 = <n_x^2 + n_y^2> = 2/3.

    Dense simulator averaged over isotropic directions (exact quadrature) and omega_M uniform
    on [0, 10] (p = 1/10). gamma t_M = 0.1: second-order corrections -(gamma t_M)^2/12 ~ 1e-3
    and the off-resonant tail -1/(pi omega_S t_M) ~ 3e-3 (App. C 6); tolerance 1%.
    """
    gamma, t_M, omega_max = 1e-3, 100.0, 10.0
    n_om = 4000  # 25 nodes per oscillation period 2 pi / t_M of the integrand
    omega_M = (np.arange(n_om) + 0.5) * omega_max / n_om
    dirs, w_dir = sampling.isotropic_quadrature(n_theta=6, n_phi=3)
    om = np.repeat(omega_M, len(dirs))
    w = np.tile(w_dir, n_om) / n_om
    K = sampling.isotropic_coupling_matrices(np.tile(dirs, (n_om, 1)), gamma)
    Hm = exact.merged_system_hamiltonian(models.single_qubit(1.0))
    S = exact.averaged_system_channels(exact.collision_hamiltonians_dense(Hm, 1, [0], om[:, None], K[:, None]), w, [t_M], 1)[0]
    predicted = exact.weak_coupling_transition_probability(gamma, t_M, 1.0 / omega_max, 2.0 / 3.0)
    np.testing.assert_allclose(S[3, 0].real, predicted, rtol=0.01)


def test_qmc_stationary_energy_single_qubit():
    """(e) The quasi-Monte Carlo estimate of the stationary energy (stationary_excess_energies, 2^12 Sobol
    points, the method used for the many-body averaged maps) agrees with the deterministic quadrature of
    notebook 01 for a qubit: gamma = 0.562, t_M = 10, isotropic directions, omega_M uniform on [0.1, 3],
    E = 0.16005 (quadrature converged to < 1e-4). Tolerance 1% (scrambled-Sobol spread at 2^12 points)."""
    cfg = sampling.SamplingConfig(gamma=0.562, splitting="uniform", coupling="isotropic_shared", omega_min=0.1, omega_max=3.0)
    E = exact.stationary_excess_energies(models.single_qubit(1.0), [0], cfg, [10.0], m_log2=12, seed=4, chunk_size=4096)
    np.testing.assert_allclose(E[0], 0.16005, rtol=0.01)


def test_single_site_weights():
    """(g) Levels reached from the all-up state of the N = 6 XXZ chain by one Pauli operator: the weights add up to
    3 N; sigma_z leaves the state in its own level (weight N there), and sigma_x, sigma_y reach exactly the six
    one-magnon levels (S^z conservation; each doubly degenerate with its spin-flipped partner). Exact up to rounding.
    """
    H = models.heisenberg_chain(6, 1.0, 1.0, 1.4)
    psi = np.zeros(64)
    psi[0] = 1.0
    E, W = exact.single_site_weights(H, psi, range(6), 1e-9)
    np.testing.assert_allclose(W.sum(), 18.0, rtol=1e-12)
    start = int(np.argmin(np.abs(E - 7.0)))
    np.testing.assert_allclose(W[start], 6.0, rtol=1e-12)
    assert np.sum(W > 1e-10) == 7  # the all-up level and six one-magnon levels


def test_spectrum_all_up_and_qubit_quadrature():
    """(a) exact.spectrum is the ascending spectrum of H_S (N = 3 Heisenberg chain: -4, -4, 0, 0, 2, 2, 2, 2);
    the all-up system state has <H_S> = (N - 1) J_z; the qubit quadrature follows its node rule (4 omega nodes
    per period 2 pi / t, at least 400; about 0.7 gamma t theta nodes, at least 16, capped) and its direction
    weights sum to 1. Exact.
    """
    E = exact.spectrum(models.heisenberg_chain(3, 1.0, 1.0, 1.0))
    np.testing.assert_allclose(E, [-4, -4, 0, 0, 2, 2, 2, 2], atol=1e-12)
    H = models.heisenberg_chain(4, 1.0, 1.0, 1.4)
    psi = exact.all_up_system_state(4)
    np.testing.assert_allclose(psi @ (exact.system_hamiltonian(H) @ psi).real, 3 * 1.4, rtol=1e-12)
    n_omega, dirs, w = exact.qubit_quadrature(0.1, 1000.0, 0.1, 3.0, 64, 1)
    assert n_omega == int(np.ceil(4 * 2.9 * 1000.0 / (2 * np.pi)))
    assert len(dirs) == 64 * 3
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-12)
    assert exact.qubit_quadrature(0.01, 10.0, 0.1, 3.0, 128, 2)[0] == 800


def test_trace_distance():
    """(g) Trace distance: 0 for equal states, 1 for orthogonal pure states, (1/2)|p - q| sum for diagonal states."""
    a, b = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
    assert exact.trace_distance(a, a) == 0
    np.testing.assert_allclose(exact.trace_distance(a, b), 1.0)
    np.testing.assert_allclose(exact.trace_distance(np.diag([0.7, 0.3]), np.diag([0.4, 0.6])), 0.3)


# ----------------------------------------------------------------------------------------
# (f) reference quantities: DMRG vs ED, and the gap quoted in paper 1
# ----------------------------------------------------------------------------------------


def test_anisotropic_heisenberg_gap_of_paper():
    """(f) Paper 1, Fig. 5 caption: N = 4 anisotropic Heisenberg chain, J_a = (J, 1.2J, 0.7J), has
    Delta_sp = 2.134 J. ED with Pauli operators and OBC gives 2.1346 J; tolerance 1e-3 (quoted digits).
    This fixes the Hamiltonian convention (Pauli matrices, not spin-1/2 operators).
    """
    E = reference.ed_lowest_energies(models.heisenberg_chain(4, 1.0, 1.2, 0.7), 4)
    assert abs(reference.spectral_gap(E, degeneracy_tol=1e-9) - 2.134) < 1e-3


@pytest.mark.parametrize(
    "H",
    [models.tfim_chain(10, 1.0, 2.0), models.heisenberg_chain(12, 1.0, 1.0, 1.4)],
    ids=["tfim_N10_g2", "xxz_N12_lambda1.4"],
)
def test_dmrg_matches_ed(H):
    """(f) DMRG (tenpy, qubit sites, chi_max = 64) reproduces the ED ground-state energy and ||H_S||.

    Models of paper 2 (TFIM, g = 2J) and paper 1 (XXZ, lambda = 1.4, Fig. 7b). N = 12 uses the
    Lanczos ED path. Both are converged to machine precision at these sizes: rtol 1e-9.
    """
    E_ed = reference.ed_lowest_energies(H, 1)[0]
    E_dmrg, _psi, _info = reference.dmrg_ground_state(H, chi_max=64, svd_min=1e-12, max_E_err=1e-12, max_sweeps=30)
    np.testing.assert_allclose(E_dmrg, E_ed, rtol=1e-9)
    norm_dmrg = reference.dmrg_spectral_norm(H, chi_max=64, svd_min=1e-12, max_E_err=1e-12, max_sweeps=30)
    np.testing.assert_allclose(norm_dmrg, reference.ed_spectral_norm(H), rtol=1e-9)


def test_dmrg_gap_matches_ed():
    """(f) DMRG first excited state (orthogonal to the ground state) gives the ED gap of the
    gapped TFIM (N = 10, g = 2J, unique ground state). rtol 1e-7 on the gap."""
    H = models.tfim_chain(10, 1.0, 2.0)
    E = reference.ed_lowest_energies(H, 3)
    e0, e1 = reference.dmrg_lowest_two(H, chi_max=64, svd_min=1e-12, max_E_err=1e-12, max_sweeps=30)
    np.testing.assert_allclose(e1 - e0, reference.spectral_gap(E, degeneracy_tol=1e-9), rtol=1e-7)


# ----------------------------------------------------------------------------------------
# (g) fidelity bound
# ----------------------------------------------------------------------------------------


def test_fidelity_bound():
    """(g) 1 - Tr(P0 rho) <= E_S(rho) / Delta_sp with E_S(rho) = Tr[(H_S - E0) rho] (paper 1, Eq. 26),
    because H_S - E0 >= Delta_sp (1 - P0). Random pure and mixed states; tight for states in the
    ground and first excited levels. N = 4 anisotropic Heisenberg chain of paper 1, Fig. 5.
    """
    rng = np.random.default_rng(9)
    H = models.heisenberg_chain(4, 1.0, 1.2, 0.7)
    Hs = exact.system_hamiltonian(H).toarray()
    E0, P0, gap = reference.ed_ground_space(H, degeneracy_tol=1e-9)
    d = Hs.shape[0]
    for k in range(200):
        if k % 2:
            psi = random_state(rng, d)
            rho = np.outer(psi, psi.conj())
        else:
            A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            rho = A @ A.conj().T
            rho /= np.trace(rho)
        infidelity = 1.0 - np.trace(P0 @ rho).real
        excess = np.trace((Hs - E0 * np.eye(d)) @ rho).real
        assert infidelity <= excess / gap + 1e-12
    _E, V = np.linalg.eigh(Hs)
    p = 0.3
    rho = (1 - p) * np.outer(V[:, 0], V[:, 0].conj()) + p * np.outer(V[:, 1], V[:, 1].conj())
    np.testing.assert_allclose(1.0 - np.trace(P0 @ rho).real, np.trace((Hs - E0 * np.eye(d)) @ rho).real / gap, rtol=1e-10)


# ----------------------------------------------------------------------------------------
# (j) rate model: populations of the energy levels as a Markov chain
# ----------------------------------------------------------------------------------------


def _uniform_isotropic(gamma, omega_min, omega_max):
    return sampling.SamplingConfig(
        gamma=gamma, splitting="uniform", coupling="isotropic_shared", omega_min=omega_min, omega_max=omega_max
    )


def test_rate_model_weak_coupling_limit():
    """(j) For gamma t_M << 1 the cooling rate of the rate model is paper 1, Eq. (31) with the isotropic
    average 2/3: (pi/2) gamma^2 t_M p (2/3). One qubit, omega_M uniform on [0, 10] (p = 1/10), gamma t_M = 0.1.
    Tolerance 1%: J(x) = x - x^3/12 + ... and the second-order line tails beyond the window edges (relative
    size ~ 1/(pi omega_S t_M) = 3e-3) are the only differences.
    """
    gamma, t_M = 1e-3, 100.0
    model = rates.transition_rates(models.single_qubit(1.0), [0], _uniform_isotropic(gamma, 0.0, 10.0), t_M, 16, 8, 1e-9)
    assert list(model.energies) == [-0.5, 0.5]
    predicted = exact.weak_coupling_transition_probability(gamma, t_M, 0.1, 2.0 / 3.0)
    np.testing.assert_allclose(model.rates[0, 1], predicted, rtol=0.01)


@pytest.mark.parametrize("gamma, t_M", [(0.002, 100.0), (0.05, 500.0)])
def test_rate_model_single_qubit_stationary_energy(gamma, t_M):
    """(j) One qubit, isotropic directions, omega_M uniform on [0.1, 3]: the stationary energy of the rate model,
    omega_S H/(C + H), equals the fixed point of the exact averaged map in the t_M-limited regime
    (gamma t_M = 0.2) and in the gamma-limited regime (gamma t_M = 25), where the cooling rate saturates as
    gamma J(gamma t_M). Tolerance 3%: the model is first order in gamma/omega_S (= 0.002 and 0.05) beyond its
    leading terms. Exact quadrature as in notebook 01 (converged to < 1e-3).
    """
    model = rates.transition_rates(models.single_qubit(1.0), [0], _uniform_isotropic(gamma, 0.1, 3.0), t_M, 32, 8, 1e-9)
    E_model = rates.mean_excess_energy(model, rates.stationary_populations(model))
    n_omega = max(400, int(np.ceil(4 * 2.9 * t_M / (2 * np.pi))))
    dirs, w = sampling.isotropic_quadrature(int(max(16, 8 * np.ceil(0.7 * gamma * t_M / 8))), 3)
    E_exact = exact.qubit_steady_state_energies(gamma, [t_M], 0.1, 3.0, n_omega, dirs, w, chunk_size=200_000)[0]
    np.testing.assert_allclose(E_model, E_exact, rtol=0.03)


def test_rate_model_degenerate_levels_and_conservation():
    """(j) The rates between degenerate levels do not depend on the basis chosen inside the levels (they use the
    singular values of P_A (n.sigma) P_B), the generator conserves probability, and so does the evolution.
    N = 3 isotropic Heisenberg chain: levels -4 (x2), 0 (x2), 2 (x4); gamma t_M = 2 (saturated regime).
    Exact up to rounding.
    """
    H = models.heisenberg_chain(3, 1.0, 1.0, 1.0)
    cfg = _uniform_isotropic(0.04, 0.0, 6.6)
    E, V = np.linalg.eigh(exact.system_hamiltonian(H).toarray())
    ops = [[exact.pauli_string({i: a}, 3).toarray() for a in sites.AXES] for i in range(3)]
    m1 = rates.rates_from_eigensystem(E, V, ops, cfg, 50.0, 12, 12, 1e-9)
    assert list(m1.degeneracies) == [2, 2, 4]
    rng = np.random.default_rng(3)
    V2 = V.copy()
    for k in range(m1.energies.size):
        idx = np.flatnonzero(m1.level_of_state == k)
        Q, _ = np.linalg.qr(rng.normal(size=(idx.size, idx.size)) + 1j * rng.normal(size=(idx.size, idx.size)))
        V2[:, idx] = V[:, idx] @ Q
    m2 = rates.rates_from_eigensystem(E, V2, ops, cfg, 50.0, 12, 12, 1e-9)
    np.testing.assert_allclose(m2.rates, m1.rates, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(m1.generator.sum(axis=0), 0.0, atol=1e-15)
    psi0 = np.zeros(8)
    psi0[0] = 1.0
    P = rates.evolve_populations(m1, rates.level_populations(m1, psi0), 40)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, rtol=1e-12)
    assert np.all(P >= -1e-15)


def test_rate_model_jump_process_average():
    """(j) The jump processes of the rate model (rates.sample_level_trajectories) average to the level populations of
    evolve_populations: N = 4 XYZ chain J_a = (J, 1.2J, 0.7J), gamma t_M = 2, window [0, 6J], from the all-up state.
    4000 processes; the mean excess energy agrees within 4 standard errors at collisions 10, 50 and 200, and the
    occupation of the ground level within 4 binomial standard errors."""
    H = models.heisenberg_chain(4, 1.0, 1.2, 0.7)
    m = rates.transition_rates(H, (0, 1, 2, 3), _uniform_isotropic(2.0 / 12.0, 0.0, 6.0), 12.0, 12, 12, 1e-9)
    p0 = rates.level_populations(m, exact.all_up_system_state(4))
    P = rates.evolve_populations(m, p0, 200)
    lev = rates.sample_level_trajectories(m, p0, 200, 4000, np.random.default_rng(41))
    e = (m.energies - m.energies[0])[lev]
    for n in (10, 50, 200):
        assert abs(e[:, n].mean() - rates.mean_excess_energy(m, P[n])) <= 4 * e[:, n].std(ddof=1) / np.sqrt(4000)
        q = P[n, 0]
        assert abs((lev[:, n] == 0).mean() - q) <= 4 * np.sqrt(q * (1 - q) / 4000)


def test_product_state_mps():
    """(a) protocol.product_state_N: system qubit j in system_states[j], meters down, on merged and qubit sites; equals
    the dense product state (exact.embed_system_state) and, for all spins up, the initial state of the protocol."""
    v = np.array([[1, 0], [0.6, 0.8j], [1 / np.sqrt(2), 1 / np.sqrt(2)], [0, 1]], dtype=complex)
    psi_S = v[0]
    for j in range(1, 4):
        psi_S = np.kron(psi_S, v[j])
    for meter_sites in ((0, 1, 2, 3), (1, 3)):
        vec = protocol.mps_to_vector(protocol.product_state_N(4, meter_sites, v))
        np.testing.assert_allclose(vec, exact.embed_system_state(psi_S, 4), atol=1e-14)
    up = protocol.product_state_N(4, (0, 1, 2, 3), np.tile([1.0, 0.0], (4, 1)))
    assert abs(abs(up.overlap(protocol.initial_state_N(4, (0, 1, 2, 3)))) - 1.0) < 1e-14


def test_trajectories_from_other_initial_states():
    """(h) exact.pure_trajectory from the all-up state reproduces exact.pure_trajectory_energies (same random stream);
    from all spins along x, protocol.run_trajectory_from (TEBD, N = 3) follows the dense trajectory collision by
    collision: same outcomes, energies within 1e-6 J, states overlapping to 1 - 1e-6 (system part after each reset)."""
    H = models.heisenberg_chain(3, 1.0, 1.2, 0.7)
    scfg = _uniform_isotropic(0.2, 0.0, 6.0)
    up = exact.all_up_system_state(3)
    np.testing.assert_allclose(
        exact.pure_trajectory(H, (0, 1, 2), scfg, 10.0, 6, 77, up)["energy"],
        exact.pure_trajectory_energies(H, (0, 1, 2), scfg, 10.0, 6, 77),
        atol=1e-12,
    )
    vx = np.array([1.0, 1.0]) / np.sqrt(2.0)
    d = exact.pure_trajectory(H, (0, 1, 2), scfg, 10.0, 6, 78, np.kron(np.kron(vx, vx), vx))
    cfg = _protocol_config(H, scfg, (0, 1, 2), 10.0, 6, 1, dt=0.05, order=4)
    m = protocol.run_trajectory_from(
        cfg, protocol.product_state_N(3, (0, 1, 2), np.tile(vx, (3, 1))), np.random.default_rng(78), None, None, True
    )
    assert np.array_equal(m["outcomes"], d["outcomes"])
    np.testing.assert_allclose(m["energy"] - exact.spectrum(H)[0], d["energy"], atol=1e-6)
    cols = exact.meters_down_columns(3)
    overlaps = np.abs(np.einsum("ni,ni->n", d["system_states"].conj(), m["vectors"][:, cols])) ** 2
    assert np.all(overlaps > 1 - 1e-6)


# ----------------------------------------------------------------------------------------
# (h), (i) MPS trajectories (protocol.py) against the dense simulator
# ----------------------------------------------------------------------------------------


def _protocol_config(H, scfg, meter_sites, t_M, n_resets, n_traj, dt, order):
    return protocol.ProtocolConfig(
        hamiltonian=H,
        sampling=scfg,
        meter_sites=meter_sites,
        t_M=t_M,
        n_resets=n_resets,
        n_traj=n_traj,
        seed=0,
        chi_max=256,  # above 4**(N/2) for N <= 6: no truncation, only the Trotter error is tested
        svd_min=1e-14,
        dt=dt,
        trotter_order=order,
    )


TRAJECTORY_CASES = {
    # N = 3 chain of the reference implementation: XYZ, one meter per site, shared direction, t_M = 30
    "ref_N3": (
        models.heisenberg_chain(3, 1.0, 1.2, 0.7),
        (0, 1, 2),
        dict(gamma=0.08, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=10.0),
        30.0,
        2,
    ),
    # paper 2 layout: TFIM with one meter at the chain end, fixed coupling
    "tfim_N4_edge": (
        models.tfim_chain(4, 1.0, 0.7),
        (3,),
        dict(gamma=0.3, splitting="uniform", coupling="fixed", omega_min=0.0, omega_max=8.0, weights=(1.0, 1.0, 0.0)),
        10.0,
        3,
    ),
    # meters on sites 2 and 0 only (qubit sites 1 and 3), reset in the order 2, 0; strong coupling (clicks)
    "xyz_N4_two_meters": (
        models.heisenberg_chain(4, 1.0, 1.2, 0.7),
        (2, 0),
        dict(gamma=0.8, splitting="uniform", coupling="isotropic_independent", omega_min=0.0, omega_max=10.0),
        3.0,
        3,
    ),
    # N = 6 XXZ chain, independent directions, strong coupling (many meter clicks)
    "xxz_N6": (
        models.heisenberg_chain(6, 1.0, 1.0, 1.4),
        (0, 1, 2, 3, 4, 5),
        dict(gamma=0.8, splitting="uniform", coupling="isotropic_independent", omega_min=0.0, omega_max=10.0),
        2.0,
        2,
    ),
    # single qubit (N = 1: exact on-site unitary, no TEBD)
    "qubit": (
        models.single_qubit(1.0),
        (0,),
        dict(gamma=0.3, splitting="uniform", coupling="isotropic_shared", omega_min=0.1, omega_max=3.0),
        10.0,
        20,
    ),
}


@pytest.mark.parametrize("case", list(TRAJECTORY_CASES))
def test_tebd_trajectory_equals_dense(case):
    """(h) A TEBD trajectory with the same random draws and the same measurement random numbers equals the dense
    trajectory (exact.trajectory_collision) collision by collision: the state (overlap, up to a global phase),
    the marginal p_up of every meter before the reset, the outcomes, and <H_S>. With meters on some sites only
    (tfim_N4_edge, xyz_N4_two_meters) the other sites are qubit sites (d = 2) and the dense state has their
    meters in |down> (protocol.mps_to_vector).

    Trotter order 4, dt = 0.1/J: for t_M = 30/J the infidelity of one collision is ~1e-9 (checked against
    expm_multiply), so 1 - |<dense|tebd>| < 1e-7 and |p_up| differences < 1e-5. No truncation (chi_max = 256).
    run_trajectory with the same seed reproduces exact.pure_trajectory_energies (same random stream) within 1e-5.
    """
    H, meter_sites, sdict, t_M, n_coll = TRAJECTORY_CASES[case]
    N = H.N
    scfg = sampling.SamplingConfig(**sdict)
    cfg = _protocol_config(H, scfg, meter_sites, t_M, n_coll, 1, dt=0.1, order=4)
    Hm = exact.merged_system_hamiltonian(H)
    rng_d, rng_t = np.random.default_rng(31), np.random.default_rng(31)
    psi_d, psi_t = exact.initial_state(N), protocol.initial_state_N(N, meter_sites)
    for _ in range(n_coll):
        omega, K = sampling.draw_reset(rng_d, scfg, len(meter_sites))
        omega_t, K_t = sampling.draw_reset(rng_t, scfg, len(meter_sites))
        H_tot = exact.collision_hamiltonian(Hm, N, meter_sites, omega, K)
        evolved = exact.evolve(H_tot, psi_d, t_M)
        p_up_d = exact.meter_up_probabilities(evolved, N, meter_sites)
        psi_d, out_d = exact.measure_and_reset_meters(evolved, N, meter_sites, rng_d)
        protocol.evolve_collision(psi_t, H, cfg, omega_t, K_t)
        p_up_t, out_t = protocol.measure_and_reset(psi_t, meter_sites, rng_t, cfg.svd_min)
        np.testing.assert_allclose(p_up_t, p_up_d, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(out_t, out_d)
        assert 1 - abs(np.vdot(psi_d, protocol.mps_to_vector(psi_t))) < 1e-7
        # after the reset the meters are in a product state: the bond dimension is at most the Schmidt rank of a
        # state of N qubits, min(2**l, 2**(N - l)) across the cut after l sites (the zero Schmidt values are dropped)
        assert all(psi_t.chi[b] <= min(2 ** (b + 1), 2 ** (N - b - 1)) for b in range(N - 1))
    if case == "tfim_N4_edge":  # the full loop, with its own random stream, on the cheapest many-body case
        res = protocol.run_trajectory(cfg, np.random.default_rng(5), None, None, False)
        E_d = exact.pure_trajectory_energies(H, meter_sites, scfg, t_M, n_coll, 5)
        np.testing.assert_allclose(res["energy"] - exact.spectrum(H)[0], E_d, rtol=0, atol=1e-5)
        assert np.all(res["trunc_err"] < 1e-20) and np.all(res["chi"] <= 4 ** (N // 2))


def _mean_and_se(x):
    x = np.asarray(x)
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])


def test_trajectory_average_equals_channel_of_schedule():
    """(h) For one fixed schedule (protocol.run_trajectory with a given schedule, rng for the outcomes only), the
    average of <H_S> over the meter outcomes equals Tr[H_S rho_S(n)] of the exact channel evolution of the same
    schedule (exact.channel_trajectory, the procedure of the reference implementation). N = 2, 3 collisions,
    strong coupling (many clicks), 120 trajectories; tolerance 5 standard errors. Trotter order 4, dt = 0.25/J
    (bias ~1e-4, far below the statistical error ~1e-2)."""
    H = models.heisenberg_chain(2, 1.0, 1.2, 0.7)
    scfg = sampling.SamplingConfig(gamma=0.5, splitting="uniform", coupling="isotropic_independent", omega_min=0.0, omega_max=6.0)
    n_coll, t_M, n_traj = 3, 3.0, 120
    cfg = _protocol_config(H, scfg, (0, 1), t_M, n_coll, n_traj, dt=0.25, order=4)
    schedule = sampling.draw_schedule(np.random.default_rng(41), scfg, 2, n_coll)
    rho0 = np.zeros((4, 4), dtype=complex)
    rho0[0, 0] = 1.0
    rhos = exact.channel_trajectory(H, (0, 1), *schedule, t_M, rho0, chunk_size=n_coll)
    E_exact = np.einsum("nij,ji->n", rhos, exact.system_hamiltonian(H).toarray()).real
    E = [protocol.run_trajectory(cfg, r, None, schedule, False)["energy"] for r in sampling.trajectory_rngs(42, n_traj)]
    mean, se = _mean_and_se(E)
    assert np.all(np.abs(mean - E_exact) <= 5 * se + 1e-12)
    assert np.any(np.abs(mean - E_exact[0]) > 10 * se[1:].max())  # the energy does change: the check is not empty


def test_trajectory_average_equals_averaged_map():
    """(h) Trajectories with independent draws and outcomes (protocol.run_trajectory) average to the averaged map
    of paper 1, Eq. 5: <H_S>(n) = Tr[H_S Vbar^n(rho0)], with Vbar from 4096 scrambled-Sobol parameter samples
    (exact.sample_averaged_maps; its error is far below the trajectory error). N = 2, 2 collisions, 200
    trajectories; tolerance 5 standard errors. Trotter order 4, dt = 0.25/J."""
    H = models.heisenberg_chain(2, 1.0, 1.2, 0.7)
    scfg = sampling.SamplingConfig(gamma=0.5, splitting="uniform", coupling="isotropic_independent", omega_min=0.0, omega_max=6.0)
    n_coll, t_M, n_traj = 2, 3.0, 200
    cfg = _protocol_config(H, scfg, (0, 1), t_M, n_coll, n_traj, dt=0.25, order=4)
    u = sampling.sobol_unit_samples(sampling.unit_dimension(scfg, 2), 12, seed=43)
    omega_q, K_q = sampling.reset_parameters_from_unit(u, scfg, 2)
    S = exact.sample_averaged_maps(H, (0, 1), omega_q, K_q, [t_M], chunk_size=1024)[0]
    Hs = exact.system_hamiltonian(H).toarray()
    vec = np.zeros(16, dtype=complex)
    vec[0] = 1.0
    E_map = []
    for _ in range(n_coll + 1):
        E_map.append(np.trace(Hs @ vec.reshape(4, 4)).real)
        vec = S @ vec
    E = [protocol.run_trajectory(cfg, r, None, None, False)["energy"] for r in sampling.trajectory_rngs(44, n_traj)]
    mean, se = _mean_and_se(E)
    assert np.all(np.abs(mean - np.array(E_map)) <= 5 * se + 1e-12)


def test_tebd_runs_on_20_sites():
    """(h) TEBD accepts chains longer than 18 sites (TeNPy's default limit of sites per ring, meant for cylinders):
    one short collision at N = 20 with negligible gamma conserves <H_S> and leaves the meters down."""
    N = 20
    H = models.heisenberg_chain(N, 1.0, 1.2, 0.7)
    scfg = sampling.SamplingConfig(gamma=1e-9, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=6.0)
    cfg = _protocol_config(H, scfg, tuple(range(N)), 0.2, 1, 1, dt=0.05, order=4)
    out = protocol.run_trajectory(cfg, np.random.default_rng(71), None, None, False)
    assert abs(out["energy"][-1] - out["energy"][0]) < 1e-5
    assert np.max(np.abs(out["p_up"])) < 1e-10


@pytest.mark.slow
def test_tebd_reproduces_reference_implementation():
    """(i) TEBD trajectories reproduce the mean energy of the procedure of the reference implementation
    (code/reference/; N = 3 XYZ chain, gamma = 0.08, t_M = 30, omega_M uniform on [0, 10], shared direction),
    which exact.schedule_excess_energies reproduces exactly (test d). Shortened run: 10 collisions, 32 TEBD
    trajectories (order 4, dt = 0.2/J) against 2000 dense schedules; tolerance 4 combined standard errors at
    collisions 5 and 10. About 15 minutes on one core (run with --runslow)."""
    H = models.heisenberg_chain(3, 1.0, 1.2, 0.7)
    scfg = sampling.SamplingConfig(gamma=0.08, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=10.0)
    n_coll, t_M = 10, 30.0
    cfg = _protocol_config(H, scfg, (0, 1, 2), t_M, n_coll, 32, dt=0.2, order=4)
    E0 = exact.spectrum(H)[0]
    E_t = [protocol.run_trajectory(cfg, r, None, None, False)["energy"] - E0 for r in sampling.trajectory_rngs(51, cfg.n_traj)]
    rng = np.random.default_rng(52)
    E_d = [exact.schedule_excess_energies(H, (0, 1, 2), scfg, t_M, n_coll, rng, chunk_size=n_coll) for _ in range(2000)]
    (m_t, se_t), (m_d, se_d) = _mean_and_se(E_t), _mean_and_se(E_d)
    for n in (5, 10):
        assert abs(m_t[n] - m_d[n]) <= 4 * np.hypot(se_t[n], se_d[n])


@pytest.mark.slow
def test_tebd_reproduces_dense_cascade():
    """(i) N = 4 chain J_a = (J, 1.2J, 0.7J), gamma = 0.04 Delta, t_M = 30/J, omega_M uniform on [0, E_max - E0]
    (notebook 02, Section 2): the TEBD trajectory average follows the dense schedule average
    (exact.schedule_excess_energies) within 4 combined standard errors at collisions 10 and 20. 16 TEBD
    trajectories (order 4, dt = 0.2/J) against 400 dense schedules. About 20 minutes on one core (--runslow)."""
    H = models.heisenberg_chain(4, 1.0, 1.2, 0.7)
    E = exact.spectrum(H)
    gap = E[E > E[0] + 1e-9][0] - E[0]
    scfg = sampling.SamplingConfig(
        gamma=0.04 * gap, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=E[-1] - E[0]
    )
    n_coll, t_M = 20, 30.0
    cfg = _protocol_config(H, scfg, (0, 1, 2, 3), t_M, n_coll, 16, dt=0.2, order=4)
    E_t = [protocol.run_trajectory(cfg, r, None, None, False)["energy"] - E[0] for r in sampling.trajectory_rngs(61, cfg.n_traj)]
    E_d = [exact.schedule_excess_energies(H, (0, 1, 2, 3), scfg, t_M, n_coll, s, chunk_size=n_coll) for s in range(400)]
    (m_t, se_t), (m_d, se_d) = _mean_and_se(E_t), _mean_and_se(E_d)
    for n in (10, 20):
        assert abs(m_t[n] - m_d[n]) <= 4 * np.hypot(se_t[n], se_d[n])
