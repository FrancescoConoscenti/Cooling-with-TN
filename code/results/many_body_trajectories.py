"""Pure-state trajectories of the cooling protocol with the dense simulator (N <= 6).

Each trajectory draws its own random schedule and Born-rule meter outcomes
(cooling_tn.exact.pure_trajectory_energies); the average over trajectories equals the
average over schedules of the density matrix (paper 1, Eq. 5).

Usage (from the project root):
    pixi run trajectories --config code/results/configs/<name>.yml --workers 4

Writes data/<run_name>/ with
    params.json       the full configuration, derived quantities (E0, gap, ||H_S||), versions, git commit
    energies.csv      column t, then one column <H_S> - E0 per trajectory, one row per collision
    <run_name>.log    progress, timing
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    # one thread per worker process; parallelism comes from the workers. Assigned, not setdefault: the cluster
    # pre-sets these variables to the job's core count, which gave every worker as many BLAS threads as cores.
    os.environ[_var] = "1"

import argparse
import json
import logging
import multiprocessing
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cooling_tn
import numpy as np
import scipy
import yaml
from cooling_tn import exact, models, sampling


def build_hamiltonian(spec: dict) -> models.SpinHamiltonian:
    """System Hamiltonian from the 'model' section of the configuration."""
    kind = spec["kind"]
    if kind == "heisenberg_chain":
        return models.heisenberg_chain(spec["N"], spec["Jx"], spec["Jy"], spec["Jz"])
    if kind == "heisenberg_square":
        Lx, Ly = spec["Lx"], spec["Ly"]
        bonds = models.square_lattice_bonds(Lx, Ly)
        return models.heisenberg_lattice(Lx * Ly, bonds, spec["Jx"], spec["Jy"], spec["Jz"], name=f"heisenberg_square_{Lx}x{Ly}")
    if kind == "heisenberg_graph":
        bonds = tuple(tuple(b) for b in spec["bonds"])
        return models.heisenberg_lattice(spec["N"], bonds, spec["Jx"], spec["Jy"], spec["Jz"], name=spec["name"])
    raise ValueError(f"unknown model kind '{kind}'")


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True)
    return out.stdout.strip() + ("+uncommitted changes" if dirty.stdout.strip() else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="YAML configuration file")
    parser.add_argument("--workers", required=True, type=int, help="number of parallel worker processes")
    parser.add_argument("--data-dir", default=Path("data"), type=Path, help="parent folder of the run folder")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    run_dir = args.data_dir / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an existing run

    log = logging.getLogger("trajectories")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / f"{cfg['run_name']}.log")):
        handler.setFormatter(fmt)
        log.addHandler(handler)

    H = build_hamiltonian(cfg["model"])
    meter_sites = tuple(cfg["meter_sites"])
    scfg = sampling.SamplingConfig(**cfg["sampling"])
    t_M, n_coll, n_traj = float(cfg["t_M"]), int(cfg["n_collisions"]), int(cfg["n_trajectories"])
    spectrum = np.linalg.eigvalsh(exact.system_hamiltonian(H).toarray())
    above = spectrum[spectrum > spectrum[0] + 1e-9]
    derived = {
        "E0": float(spectrum[0]),
        "ground_state_degeneracy": int(np.sum(spectrum <= spectrum[0] + 1e-9)),
        "gap": float(above[0] - spectrum[0]),
        "spectral_norm": float(max(abs(spectrum[0]), abs(spectrum[-1]))),
        "hamiltonian": H.name,
        "n_terms": len(H.terms),
    }
    params = {
        "config": cfg,
        "derived": derived,
        "versions": {
            "cooling_tn": cooling_tn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": platform.python_version(),
        },
        "git_commit": git_commit(),
        "command": " ".join(sys.argv),
    }
    (run_dir / "params.json").write_text(json.dumps(params, indent=2))
    log.info(
        "run %s: %s, %d meters, %d trajectories x %d collisions, t_M = %g, %d workers",
        cfg["run_name"],
        H.name,
        len(meter_sites),
        n_traj,
        n_coll,
        t_M,
        args.workers,
    )
    log.info("E0 = %.10f, gap = %.6f, ||H_S|| = %.6f", derived["E0"], derived["gap"], derived["spectral_norm"])

    seeds = np.random.SeedSequence(cfg["seed"]).spawn(n_traj)
    energies = np.full((n_traj, n_coll + 1), np.nan)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {
            pool.submit(exact.pure_trajectory_energies, H, meter_sites, scfg, t_M, n_coll, s): k for k, s in enumerate(seeds)
        }
        for done, fut in enumerate(as_completed(futures), start=1):
            k = futures[fut]
            energies[k] = fut.result()
            log.info(
                "trajectory %d done (%d/%d), final excess energy %.5f, elapsed %.0f s",
                k,
                done,
                n_traj,
                energies[k, -1],
                time.time() - t0,
            )
    assert not np.isnan(energies).any()

    t = t_M * np.arange(n_coll + 1)
    header = "t," + ",".join(f"traj{k}" for k in range(n_traj))
    np.savetxt(run_dir / "energies.csv", np.column_stack([t, energies.T]), delimiter=",", header=header, comments="")
    mean = energies.mean(axis=0)
    log.info("mean excess energy at t = %g: %.5f (std %.5f); written to %s", t[-1], mean[-1], energies[:, -1].std(), run_dir)


if __name__ == "__main__":
    main()
