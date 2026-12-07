"""Manual check (not collected by pytest; about 2.5 minutes with 4 workers): paper 1, Eq. 31 for the first step of the
XXZ cascade of notebook 02, Section 3 (2 x 2 plaquette, J_a = (J, J, 1.4 J), t_M = 80/J, omega_M uniform on [0, 10 J]).

The exact mean probability to leave the all-up level in one collision (averaged map from 2**m_log2 scrambled Sobol
points, two scramblings) is compared with Eq. 31, (pi/2) gamma^2 t_M p sum |<A|n.sigma_i|up>|^2 averaged over n, and with
the saturated rate model (rates.py), for gamma t_M = 0.08 to 2.4.

Usage: python code/cooling_tn/tests/check_eq31_plaquette.py 11
"""
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cooling_tn import exact, models, rates, sampling

M_LOG2 = int(sys.argv[1])
T_M, W = 80.0, 10.0
GAMMAS = [0.001, 0.003, 0.01, 0.03]
H = models.heisenberg_lattice(4, tuple(models.square_lattice_bonds(2, 2)), 1.0, 1.0, 1.4, name="xxz_plaquette")

def cfg(g): return sampling.SamplingConfig(gamma=g, splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=W)

def escape_exact(g, seed):
    u = sampling.sobol_unit_samples(sampling.unit_dimension(cfg(g), 4), M_LOG2, seed)
    om, K = sampling.reset_parameters_from_unit(u, cfg(g), 4)
    S = exact.sample_averaged_maps(H, range(4), om, K, [T_M], chunk_size=256)[0]
    rho0 = np.zeros((16, 16), complex); rho0[0, 0] = 1
    rho1 = (S @ rho0.reshape(-1)).reshape(16, 16)
    E, P = exact.level_populations(H, np.array([rho0, rho1]), 1e-9)
    start = int(np.argmax(P[0]))
    return 1 - P[1, start], {round(E[A], 2): P[1, A] for A in range(len(E)) if A != start and P[1, A] > 1e-6}

if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(escape_exact, GAMMAS * 2, [1] * 4 + [2] * 4))
    psi = np.zeros(16); psi[0] = 1
    Ew, Ww = exact.single_site_weights(H, psi, range(4), 1e-9)
    start = int(np.argmin(np.abs(Ew - 5.6)))
    w_tot = Ww.sum() - Ww[start]  # sum over sites and axes of the weight leaving the all-up level (= 8)
    print(f"2^{M_LOG2} Sobol points, two scramblings, {time.time() - t0:.0f} s")
    print(" gamma   gamma t_M   exact (seed 1, seed 2)       Eq. 31     exact/Eq31   rate model (saturated)   exact/rate")
    for k, g in enumerate(GAMMAS):
        e1, e2 = res[k][0], res[k + 4][0]
        p31 = np.pi / 2 * g**2 * T_M / W * w_tot / 3
        m = rates.transition_rates(H, range(4), cfg(g), T_M, 16, 16, 1e-9)
        s = int(np.argmin(np.abs(m.energies - 5.6)))
        pr = m.rates[:, s].sum()
        print(f" {g:6.3f}   {g * T_M:5.2f}     {e1:.3e} ({e1:.4e}, {e2:.4e})   {p31:.3e}   {0.5 * (e1 + e2) / p31:.3f}       {pr:.3e}              {0.5 * (e1 + e2) / pr:.3f}")
        print("          per level (exact, seed 1):", {k2: f"{v / e1:.3f}" for k2, v in res[k][1].items()}, " Eq. 31: 0.25 / 0.50 / 0.25")
