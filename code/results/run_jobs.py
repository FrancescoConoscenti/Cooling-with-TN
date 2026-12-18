"""Run one job (a list of independent tasks) from a YAML configuration, in parallel, resumable.

The jobs are defined in ``jobs.py`` (next to this script): each job lists its tasks from the
``params`` section of the configuration and computes one task with package functions. Every
finished task is written at once to ``data/<run_name>/tasks/<task_id>.npz`` (``cooling_tn.runs``),
so a run stopped at the time limit of a cluster job keeps its finished tasks; ``--resume``
continues it with the same configuration. A task that raises an exception is logged with its
traceback and the other tasks go on; the run then ends with exit code 1.

Usage (from the project root; on a cluster node, --workers = number of cores):
    python code/results/run_jobs.py --config code/results/configs/<name>.yml --workers 32
    python code/results/run_jobs.py --config code/results/configs/<name>.yml --workers 32 --resume

Writes data/<run_name>/ with
    params.json       configuration, list of task ids, versions, git commit, command
    <run_name>.log    progress and timing of every task
    tasks/*.npz       one file per finished task (arrays of the result and the task description)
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
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cooling_tn
import numpy as np
import scipy
import tenpy
import yaml
from cooling_tn import runs
from jobs import JOBS
from many_body_trajectories import git_commit


def timed_task(job: str, params: dict, task: dict) -> tuple[dict, float, float]:
    """Run one task in a worker process; returns (result, CPU seconds, wall seconds)."""
    t_cpu, t_wall = time.process_time(), time.time()
    result = JOBS[job].run(params, task)
    return result, time.process_time() - t_cpu, time.time() - t_wall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="YAML configuration file")
    parser.add_argument("--workers", required=True, type=int, help="number of parallel worker processes")
    parser.add_argument("--data-dir", default=Path("data"), type=Path, help="parent folder of the run folder")
    parser.add_argument("--resume", action="store_true", help="continue an existing run with the same configuration")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    job = cfg["job"]
    if job not in JOBS:
        raise ValueError(f"unknown job '{job}'; known: {sorted(JOBS)}")
    params = cfg["params"]
    tasks = JOBS[job].tasks(params)
    task_ids = [t["task_id"] for t in tasks]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("task ids are not unique")
    run_dir = args.data_dir / cfg["run_name"]
    if args.resume:
        stored = json.loads((run_dir / "params.json").read_text())
        physics = lambda c: {k: v for k, v in c.items() if k != "slurm"}  # noqa: E731  (cluster resources may change)
        if physics(stored["config"]) != physics(cfg):
            raise ValueError(f"--resume with a configuration that differs from {run_dir / 'params.json'}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an existing run
        info = {
            "config": cfg,
            "task_ids": task_ids,
            "versions": {
                "cooling_tn": cooling_tn.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "tenpy": tenpy.__version__,
                "python": platform.python_version(),
            },
            "git_commit": git_commit(),
            "command": " ".join(sys.argv),
        }
        (run_dir / "params.json").write_text(json.dumps(info, indent=2))

    log = logging.getLogger("run_jobs")
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / f"{cfg['run_name']}.log")):
        handler.setFormatter(fmt)
        log.addHandler(handler)

    done = runs.done_task_ids(run_dir)
    pending = [t for t in tasks if t["task_id"] not in done]
    log.info(
        "run %s, job %s: %d tasks, %d done, %d to run on %d workers%s",
        cfg["run_name"],
        job,
        len(tasks),
        len(done),
        len(pending),
        args.workers,
        " (resumed)" if args.resume else "",
    )
    t0 = time.time()
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(timed_task, job, params, t): t for t in pending}
        for k, fut in enumerate(as_completed(futures), start=1):
            task = futures[fut]
            try:
                result, cpu, wall = fut.result()
            except BrokenProcessPool:  # a worker was killed (e.g. out of memory): no further task can run
                raise
            except Exception:  # log a failed task at once and keep saving the others; the run ends with an error
                failed.append(task["task_id"])
                log.exception("task %s FAILED (%d/%d)", task["task_id"], k, len(pending))
                continue
            runs.save_task(run_dir, task, result | {"cpu_seconds": cpu, "wall_seconds": wall})
            log.info(
                "task %s done (%d/%d): CPU %.0f s, wall %.0f s, elapsed %.0f s",
                task["task_id"],
                k,
                len(pending),
                cpu,
                wall,
                time.time() - t0,
            )
    if failed:
        log.error(
            "run %s: %d of %d tasks failed (repeat them with --resume): %s", cfg["run_name"], len(failed), len(pending), failed
        )
        sys.exit(1)
    log.info("run %s complete: %d tasks in %s", cfg["run_name"], len(tasks), run_dir)


if __name__ == "__main__":
    main()
