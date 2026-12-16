"""Jobs of ``run_jobs.py``: each job lists independent tasks from its parameters and computes one task.

Every job reads its physical parameters from the ``params`` section of a YAML configuration in
``code/results/configs/`` (no defaults) and calls package functions only. A task returns a dict of
arrays, written to ``data/<run_name>/tasks/<task_id>.npz``.

Jobs
- dense_trajectories: pure-state trajectories with the dense simulator (``exact.pure_trajectory_energies``),
  excess energy after every collision; the same seeds as ``many_body_trajectories.py``.
- dmrg_references: lowest eigenstates and E_max of H_S with DMRG (``reference.dmrg_ground_state``).
- rate_model: the rate (cascade) model (``rates.transition_rates``) from the all-up state.
- collision_benchmark: CPU time, bond dimension, entanglement and discarded weight of a few collisions, with TEBD on
  the MPS (``protocol.evolve_collision``) or with the dense simulator (``exact.trajectory_collision``).
- bridge: the same trajectory (same seed, hence the same draws and measurement random numbers) with the dense simulator
  and with TEBD at several truncations; state overlaps, energies and outcomes collision by collision.
- trotter: one collision with TEBD at several time steps against a reference (dense evolution or a much smaller step).
- dense_states: dense pure-state trajectories that keep the system state after every reset (``exact.pure_trajectory``).
- mps_trajectories: TEBD trajectories (``protocol.run_trajectory_from``): energy, entanglement, bond dimension,
  discarded weight, outcomes and ground-state population after every collision.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from cooling_tn import exact, models, protocol, rates, reference, sampling
from many_body_trajectories import build_hamiltonian


@dataclass(frozen=True)
class Job:
    tasks: Callable[[dict], list[dict]]
    run: Callable[[dict, dict], dict]


def meter_sites_of(spec, N: int) -> tuple[int, ...]:
    """'all' (a meter on every site) or an explicit list of sites."""
    if spec == "all":
        return tuple(range(N))
    sites = tuple(int(j) for j in spec)
    if len(set(sites)) != len(sites) or not all(0 <= j < N for j in sites):
        raise ValueError(f"invalid meter sites {spec} for N = {N}")
    return sites


def chain(p: dict, N: int) -> models.SpinHamiltonian:
    """XYZ chain of N sites with the couplings of p['model'] (kind heisenberg_chain, without N)."""
    spec = dict(p["model"])
    if "N" in spec:
        raise ValueError("give N per task, not in the model section")
    return build_hamiltonian(spec | {"N": N})


# ------------------------------------------------------------------------------------------ dense trajectories


def dense_trajectories_tasks(p: dict) -> list[dict]:
    n, per = int(p["n_trajectories"]), int(p["trajectories_per_task"])
    return [{"task_id": f"traj{k:06d}", "first": k, "count": min(per, n - k)} for k in range(0, n, per)]


def dense_trajectories_run(p: dict, task: dict) -> dict:
    N = int(p["N"])
    H = chain(p, N)
    seeds = np.random.SeedSequence(p["seed"]).spawn(int(p["n_trajectories"]))  # as many_body_trajectories.py
    first, count = task["first"], task["count"]
    scfg = sampling.SamplingConfig(**p["sampling"])
    E = [
        exact.pure_trajectory_energies(H, meter_sites_of(p["meter_sites"], N), scfg, float(p["t_M"]), int(p["n_collisions"]), s)
        for s in seeds[first : first + count]
    ]
    return {"energies": np.array(E), "trajectory_index": np.arange(first, first + count)}


# ------------------------------------------------------------------------------------------ DMRG references


def dmrg_references_tasks(p: dict) -> list[dict]:
    return [{"task_id": f"N{N:04d}", "N": int(N)} for N in sorted(p["N_values"], reverse=True)]  # largest first


def dmrg_references_run(p: dict, task: dict) -> dict:
    H = chain(p, task["N"])
    d = p["dmrg"]
    args = (int(d["chi_max"]), float(d["svd_min"]), float(d["max_E_err"]), int(d["max_sweeps"]))
    H_MPO = models.tenpy_qubit_model(H).H_MPO
    states, energies, variances, trunc = [], [], [], []
    for _ in range(int(p["n_states"])):
        e, psi, info = reference.dmrg_ground_state(H, *args, orthogonal_to=states or None)
        psi.canonical_form()
        states.append(psi)
        energies.append(e)
        variances.append(H_MPO.variance(psi))
        trunc.append(max(info["sweep_statistics"]["max_trunc_err"]))
    e_neg, psi_neg, info_neg = reference.dmrg_ground_state(H.scaled(-1.0), *args)
    return {
        "energies": np.array(energies),
        "variances": np.array(variances),
        "max_trunc_err": np.array(trunc),
        "E_max": np.array(-e_neg),
        "max_trunc_err_E_max": np.array(max(info_neg["sweep_statistics"]["max_trunc_err"])),
    }


# ------------------------------------------------------------------------------------------ rate model


def rate_model_tasks(p: dict) -> list[dict]:
    return [{"task_id": r["name"], **r} for r in p["recipes"]]


def rate_model_run(p: dict, task: dict) -> dict:
    N = int(task["N"])
    H = chain(p, N)
    scfg = sampling.SamplingConfig(**task["sampling"])
    q = p["quadrature"]
    m = rates.transition_rates(
        H,
        meter_sites_of(task["meter_sites"], N),
        scfg,
        float(task["t_M"]),
        int(q["n_theta"]),
        int(q["n_phi"]),
        float(p["degeneracy_tol"]),
    )
    p0 = rates.level_populations(m, exact.all_up_system_state(N))
    P = rates.evolve_populations(m, p0, int(p["n_collisions"]))
    p_stat = rates.stationary_populations(m)
    return {
        "energies": m.energies,
        "degeneracies": m.degeneracies,
        "rates": m.rates,
        "p0": p0,
        "mean_excess_energy": rates.mean_excess_energy(m, P),
        "ground_population": P[:, 0],
        "stationary_excess_energy": np.array(rates.mean_excess_energy(m, p_stat)),
        "stationary_ground_population": np.array(p_stat[0]),
    }


# ------------------------------------------------------------------------------------------ collision benchmark


def initial_vectors(init: str, N: int) -> np.ndarray:
    """State of each system qubit, shape (N, 2) (up = 0), of the product initial states used in the runs:
    'all_up' (the protocol; 83% of the way up the spectrum of the XYZ chain, close to an eigenstate),
    'x_polarized' (all spins along +x; near the top of the spectrum too), 'neel_z' (up, down, up, ...; in the
    middle of the spectrum, spread over more eigenstates: notebook 03d, Section 1)."""
    up, down = np.array([1.0, 0.0], dtype=complex), np.array([0.0, 1.0], dtype=complex)
    if init == "all_up":
        return np.tile(up, (N, 1))
    if init == "x_polarized":
        return np.tile((up + down) / np.sqrt(2.0), (N, 1))
    if init == "neel_z":
        return np.array([up if j % 2 == 0 else down for j in range(N)])
    raise ValueError(f"unknown initial state '{init}'")


def collision_benchmark_tasks(p: dict) -> list[dict]:
    tasks = []
    for N in p["N_values"]:
        for init in p["initial_states"]:
            if N <= int(p["dense_max_N"]):
                tasks.append({"task_id": f"N{N:03d}_dense_{init}", "N": int(N), "method": "dense", "initial": init})
            for chi in p["chi_max_values"]:
                if chi <= 4 ** (N // 2):  # larger chi_max cannot bind
                    tasks.append(
                        {
                            "task_id": f"N{N:03d}_mps_chi{chi:04d}_{init}",
                            "N": int(N),
                            "method": "mps",
                            "initial": init,
                            "chi_max": int(chi),
                        }
                    )
    return sorted(tasks, key=lambda t: (-t["N"], -t.get("chi_max", 10**6)))  # most expensive first


def collision_benchmark_run(p: dict, task: dict) -> dict:
    """n_collisions collisions of duration t_bench from a product state, with the recipe's gamma and window at this N."""
    N, n_coll, t_bench = task["N"], int(p["n_collisions"]), float(p["t_bench"])
    H = chain(p, N)
    meter_sites = meter_sites_of(p["meter_sites"], N)
    t_M_star = float(p["t_M_star"][str(N)])  # recipe R1 of notebook 04a: gamma = kappa / t_M*(N)
    scfg = sampling.SamplingConfig(
        gamma=float(p["kappa"]) / t_M_star,
        splitting="uniform",
        coupling="isotropic_shared",
        omega_min=0.0,
        omega_max=float(p["omega_max"]),
    )
    v = initial_vectors(task["initial"], N)
    rng = np.random.default_rng([int(p["seed"]), N])  # the same draws for every method and chi_max at this N
    out = {k: np.zeros(n_coll) for k in ("cpu", "trunc_err", "entropy_mid", "p_up_max")}
    out["chi"] = np.zeros(n_coll, dtype=int)
    if task["method"] == "dense":
        Hm = exact.merged_system_hamiltonian(H)
        psi_S = v[0]
        for j in range(1, N):
            psi_S = np.kron(psi_S, v[j])
        psi = exact.embed_system_state(psi_S, N)
        for c in range(n_coll):
            omega_M, K = sampling.draw_reset(rng, scfg, len(meter_sites))
            t1 = time.process_time()
            psi, _ = exact.trajectory_collision(psi, Hm, N, meter_sites, omega_M, K, t_bench, rng)
            out["cpu"][c] = time.process_time() - t1
        return out
    cfg = protocol.ProtocolConfig(
        hamiltonian=H,
        sampling=scfg,
        meter_sites=meter_sites,
        t_M=t_bench,
        n_resets=n_coll,
        n_traj=1,
        seed=int(p["seed"]),
        chi_max=int(task["chi_max"]),
        svd_min=float(p["svd_min"]),
        dt=float(p["dt"]),
        trotter_order=int(p["trotter_order"]),
    )
    psi = protocol.product_state_N(N, meter_sites, v)
    for c in range(n_coll):
        omega_M, K = sampling.draw_reset(rng, scfg, len(meter_sites))
        t1 = time.process_time()
        out["trunc_err"][c] = protocol.evolve_collision(psi, H, cfg, omega_M, K)
        out["cpu"][c] = time.process_time() - t1
        out["chi"][c] = max(psi.chi)
        out["entropy_mid"][c] = psi.entanglement_entropy()[N // 2 - 1] / np.log(2)  # bits, before the reset
        p_up, _ = protocol.measure_and_reset(psi, meter_sites, rng, cfg.svd_min)
        out["p_up_max"][c] = p_up.max()
    return out


# ------------------------------------------------------------------------------------------ recipe per N


def recipe(p: dict, N: int) -> tuple[sampling.SamplingConfig, float]:
    """(sampling config, t_M) of the recipe at this N: p['recipe'][str(N)] = {t_M, gamma, omega_max} (explicit numbers)."""
    r = p["recipe"][str(N)]
    scfg = sampling.SamplingConfig(
        gamma=float(r["gamma"]), splitting="uniform", coupling="isotropic_shared", omega_min=0.0, omega_max=float(r["omega_max"])
    )
    return scfg, float(r["t_M"])


def product_system_vector(init: str, N: int) -> np.ndarray:
    v = initial_vectors(init, N)
    out = v[0]
    for j in range(1, N):
        out = np.kron(out, v[j])
    return out


def tebd_config(
    p: dict, H: models.SpinHamiltonian, scfg, meter_sites, t_M: float, n_coll: int, chi_max: int, svd_min: float, dt: float
):
    return protocol.ProtocolConfig(
        hamiltonian=H,
        sampling=scfg,
        meter_sites=meter_sites,
        t_M=t_M,
        n_resets=n_coll,
        n_traj=1,
        seed=0,
        chi_max=int(chi_max),
        svd_min=float(svd_min),
        dt=float(dt),
        trotter_order=int(p["trotter_order"]),
    )


# ------------------------------------------------------------------------------------------ bridge (dense against TEBD)


def bridge_tasks(p: dict) -> list[dict]:
    return [
        {"task_id": f"N{int(N):02d}_seed{s}", "N": int(N), "seed": int(s)}
        for N in sorted(p["seeds"], key=int, reverse=True)
        for s in p["seeds"][N]
    ]


def bridge_run(p: dict, task: dict) -> dict:
    N, seed = task["N"], task["seed"]
    H = chain(p, N)
    meter_sites = meter_sites_of(p["meter_sites"], N)
    scfg, t_M = recipe(p, N)
    n_coll = int(p["n_collisions"][str(N)])
    t1 = time.process_time()
    d = exact.pure_trajectory(H, meter_sites, scfg, t_M, n_coll, seed, exact.all_up_system_state(N))
    out = {"dense_energy": d["energy"], "dense_outcomes": d["outcomes"], "dense_cpu": np.array(time.process_time() - t1)}
    E0 = exact.spectrum(H)[0]
    cols = exact.meters_down_columns(N)
    for k, run in enumerate(p["runs"][str(N)]):
        cfg = tebd_config(p, H, scfg, meter_sites, t_M, n_coll, run["chi_max"], run["svd_min"], p["dt"])
        t1 = time.process_time()
        m = protocol.run_trajectory(cfg, np.random.default_rng(seed), None, None, True)
        out[f"run{k}_cpu"] = np.array(time.process_time() - t1)
        out[f"run{k}_infidelity"] = 1 - np.abs(np.einsum("ni,ni->n", d["system_states"].conj(), m["vectors"][:, cols])) ** 2
        out[f"run{k}_energy"] = m["energy"] - E0
        out[f"run{k}_outcomes"] = m["outcomes"]
        out[f"run{k}_trunc_err"] = m["trunc_err"]
        out[f"run{k}_chi"] = m["chi_before_reset"]
    return out


# ------------------------------------------------------------------------------------------ Trotter error of one collision


def trotter_tasks(p: dict) -> list[dict]:
    return [
        {"task_id": f"N{N:02d}_{init}", "N": int(N), "initial": init}
        for N in sorted(p["N_values"], reverse=True)
        for init in p["initial_states"]
    ]


def trotter_run(p: dict, task: dict) -> dict:
    """One collision of the recipe at this N from a product state, for each dt in p['dts']; reference: dense evolution for
    N <= p['dense_max_N'], otherwise TEBD with dt = p['dt_reference'] (and the same chi_max). Infidelities and meter
    excitations are taken before the reset."""
    N = task["N"]
    H = chain(p, N)
    meter_sites = meter_sites_of(p["meter_sites"], N)
    scfg, t_M = recipe(p, N)
    omega_M, K = sampling.draw_reset(np.random.default_rng([int(p["seed"]), N]), scfg, len(meter_sites))
    v = initial_vectors(task["initial"], N)

    def tebd_state(dt):
        cfg = tebd_config(p, H, scfg, meter_sites, t_M, 1, p["chi_max"], p["svd_min"], dt)
        psi = protocol.product_state_N(N, meter_sites, v)
        t1 = time.process_time()
        err = protocol.evolve_collision(psi, H, cfg, omega_M, K)
        return psi, time.process_time() - t1, err

    out = {}
    if N <= int(p["dense_max_N"]):
        H_tot = exact.collision_hamiltonian(exact.merged_system_hamiltonian(H), N, meter_sites, omega_M, K)
        psi_ref = exact.evolve(H_tot, exact.embed_system_state(product_system_vector(task["initial"], N), N), t_M)
        p_ref = exact.meter_up_probabilities(psi_ref, N, meter_sites)
        overlap = lambda psi: np.vdot(psi_ref, protocol.mps_to_vector(psi))  # noqa: E731
        out["reference"] = np.array("dense")
    else:
        ref, cpu_ref, err_ref = tebd_state(float(p["dt_reference"]))
        p_ref = np.array([protocol.meter_up_probability(ref, j) for j in meter_sites])
        overlap = ref.overlap
        out |= {
            "reference": np.array(f"tebd dt = {p['dt_reference']}"),
            "reference_cpu": np.array(cpu_ref),
            "reference_trunc_err": np.array(err_ref),
        }
    infid, rel_p, cpu, trunc = [], [], [], []
    for dt in p["dts"]:
        psi, c, err = tebd_state(float(dt))
        infid.append(1 - abs(overlap(psi)) ** 2)
        p_up = np.array([protocol.meter_up_probability(psi, j) for j in meter_sites])
        rel_p.append(np.abs(p_up.sum() - p_ref.sum()) / p_ref.sum())
        cpu.append(c)
        trunc.append(err)
    return out | {
        "dts": np.array(p["dts"], dtype=float),
        "infidelity": np.array(infid),
        "rel_error_p_up": np.array(rel_p),
        "cpu": np.array(cpu),
        "trunc_err": np.array(trunc),
        "p_up_reference": p_ref,
        "t_M": np.array(t_M),
    }


# ------------------------------------------------------------------------------------------ trajectories that keep states


def dense_states_tasks(p: dict) -> list[dict]:
    return [
        {"task_id": f"N{int(N):02d}_{init}_seed{s}", "N": int(N), "initial": init, "seed": int(s)}
        for N in sorted(p["seeds"], key=int, reverse=True)
        for init in p["initial_states"]
        for s in p["seeds"][N]
    ]


def dense_states_run(p: dict, task: dict) -> dict:
    N = task["N"]
    H = chain(p, N)
    scfg, t_M = recipe(p, N)
    d = exact.pure_trajectory(
        H,
        meter_sites_of(p["meter_sites"], N),
        scfg,
        t_M,
        int(p["n_collisions"][str(N)]),
        task["seed"],
        product_system_vector(task["initial"], N),
    )
    return d | {"t_M": np.array(t_M)}


def mps_trajectories_tasks(p: dict) -> list[dict]:
    return [
        {
            "task_id": f"N{int(N):02d}_chi{chi:04d}_{init}_seed{s}",
            "N": int(N),
            "chi_max": int(chi),
            "initial": init,
            "seed": int(s),
        }
        for N in sorted(p["seeds"], key=int, reverse=True)
        for chi in sorted(p["chi_max_values"], reverse=True)
        for init in p["initial_states"]
        for s in p["seeds"][N]
    ]


def mps_trajectories_run(p: dict, task: dict) -> dict:
    N = task["N"]
    H = chain(p, N)
    meter_sites = meter_sites_of(p["meter_sites"], N)
    scfg, t_M = recipe(p, N)
    cfg = tebd_config(p, H, scfg, meter_sites, t_M, int(p["n_collisions"][str(N)]), task["chi_max"], p["svd_min"], p["dt"])
    d = p["ground_state_dmrg"]
    E0, g, _ = reference.dmrg_ground_state(H, int(d["chi_max"]), float(d["svd_min"]), float(d["max_E_err"]), int(d["max_sweeps"]))
    psi0 = protocol.product_state_N(N, meter_sites, initial_vectors(task["initial"], N))
    out = protocol.run_trajectory_from(
        cfg, psi0, np.random.default_rng(task["seed"]), protocol.embed_system_mps(g, meter_sites), None, False
    )
    return {k: v for k, v in out.items() if v is not None} | {"E0": np.array(E0), "t_M": np.array(t_M)}


JOBS = {
    "dense_trajectories": Job(dense_trajectories_tasks, dense_trajectories_run),
    "dmrg_references": Job(dmrg_references_tasks, dmrg_references_run),
    "rate_model": Job(rate_model_tasks, rate_model_run),
    "collision_benchmark": Job(collision_benchmark_tasks, collision_benchmark_run),
    "bridge": Job(bridge_tasks, bridge_run),
    "trotter": Job(trotter_tasks, trotter_run),
    "dense_states": Job(dense_states_tasks, dense_states_run),
    "mps_trajectories": Job(mps_trajectories_tasks, mps_trajectories_run),
}
