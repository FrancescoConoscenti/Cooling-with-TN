"""One density matrix per random schedule (the reference procedure) with the dense simulator (N <= 5).

Each schedule draws its own collision parameters and evolves the system density matrix with the exact
collision channel: system and meters evolve for t_M, then the meters are reset with the unconditional
channel (cooling_tn.exact.schedule_states), as in the reference implementation code/reference/.
The mean over schedules converges to the averaged map applied n times (paper 1, Eqs. 3-5).

Usage (from the project root):
    pixi run schedules --config code/results/configs/<name>.yml --workers 4

Writes data/<run_name>/ with
    params.json       the full configuration, derived quantities (E0, gap, ||H_S||), versions, git commit
    energies.csv      column t, then one column Tr[H_S rho] - E0 per schedule, one row per collision
    populations.npz   level_energies (n_levels,), level_populations (n_sched, n_coll + 1, n_levels),
                      sz_values (N + 1,), sz_populations (n_sched, n_coll + 1, N + 1)
    <run_name>.log    progress, timing
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker process; parallelism comes from the workers

import argparse
import json
import logging
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy
import yaml

import cooling_tn
from cooling_tn import exact, sampling
from many_body_trajectories import build_hamiltonian, git_commit  # same folder: shared model construction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="YAML configuration file")
    parser.add_argument("--workers", required=True, type=int, help="number of parallel worker processes")
    parser.add_argument("--data-dir", default=Path("data"), type=Path, help="parent folder of the run folder")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    run_dir = args.data_dir / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an existing run

    log = logging.getLogger("schedules")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / f"{cfg['run_name']}.log")):
        handler.setFormatter(fmt)
        log.addHandler(handler)

    H = build_hamiltonian(cfg["model"])
    meter_sites = tuple(cfg["meter_sites"])
    scfg = sampling.SamplingConfig(**cfg["sampling"])
    t_M, n_coll, n_sched = float(cfg["t_M"]), int(cfg["n_collisions"]), int(cfg["n_schedules"])
    chunk, deg_tol = int(cfg["chunk_size"]), float(cfg["degeneracy_tol"])
    spectrum = np.linalg.eigvalsh(exact.system_hamiltonian(H).toarray())
    above = spectrum[spectrum > spectrum[0] + deg_tol]
    derived = {
        "E0": float(spectrum[0]),
        "ground_state_degeneracy": int(np.sum(spectrum <= spectrum[0] + deg_tol)),
        "gap": float(above[0] - spectrum[0]),
        "spectral_norm": float(max(abs(spectrum[0]), abs(spectrum[-1]))),
        "hamiltonian": H.name,
        "n_terms": len(H.terms),
    }
    params = {
        "config": cfg,
        "derived": derived,
        "versions": {"cooling_tn": cooling_tn.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                     "python": platform.python_version()},
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
    }
    (run_dir / "params.json").write_text(json.dumps(params, indent=2))
    log.info("run %s: %s, %d meters, %d schedules x %d collisions, t_M = %g, %d workers",
             cfg["run_name"], H.name, len(meter_sites), n_sched, n_coll, t_M, args.workers)
    log.info("E0 = %.10f (degeneracy %d), gap = %.6f, ||H_S|| = %.6f",
             derived["E0"], derived["ground_state_degeneracy"], derived["gap"], derived["spectral_norm"])

    seeds = np.random.SeedSequence(cfg["seed"]).spawn(n_sched)
    energies = np.full((n_sched, n_coll + 1), np.nan)
    level_pops, sz_pops = [None] * n_sched, [None] * n_sched
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(exact.schedule_states, H, meter_sites, scfg, t_M, n_coll, s, chunk): k
                   for k, s in enumerate(seeds)}
        for done, fut in enumerate(as_completed(futures), start=1):
            k = futures[fut]
            rhos = fut.result()
            energies[k] = exact.excess_energies(H, rhos)
            level_energies, level_pops[k] = exact.level_populations(H, rhos, deg_tol)
            sz_values, sz_pops[k] = exact.sz_sector_populations(rhos, H.N)
            log.info("schedule %d done (%d/%d), final excess energy %.5f, elapsed %.0f s",
                     k, done, n_sched, energies[k, -1], time.time() - t0)
    assert not np.isnan(energies).any()

    t = t_M * np.arange(n_coll + 1)
    header = "t," + ",".join(f"sched{k}" for k in range(n_sched))
    np.savetxt(run_dir / "energies.csv", np.column_stack([t, energies.T]), delimiter=",", header=header, comments="")
    np.savez_compressed(run_dir / "populations.npz", level_energies=level_energies, level_populations=np.array(level_pops),
                        sz_values=sz_values, sz_populations=np.array(sz_pops))
    mean = energies.mean(axis=0)
    log.info("mean excess energy at t = %g: %.5f (std %.5f); written to %s", t[-1], mean[-1], energies[:, -1].std(), run_dir)


if __name__ == "__main__":
    main()
