"""Results of runs on disk: one folder per run, data/<run-name>/, one file per task.

A run (``code/results/run_jobs.py``) is a list of independent tasks (one system size, one seed
range, one setting, ...). Each finished task is written at once to ``tasks/<task_id>.npz``, with
its arrays and the task description (JSON) under the key ``task``, so that a run that is stopped
(e.g. at the time limit of a cluster job) keeps every finished task and can be resumed.
``params.json`` holds the configuration of the run. The notebooks read runs with ``load_run``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TASK_DIR = "tasks"


def task_path(run_dir: Path, task_id: str) -> Path:
    if not task_id or any(c in task_id for c in "/\\ "):
        raise ValueError(f"invalid task id '{task_id}'")
    return Path(run_dir) / TASK_DIR / f"{task_id}.npz"


def save_task(run_dir: Path, task: dict, result: dict) -> Path:
    """Write the arrays of a finished task, and the task itself, to tasks/<task_id>.npz (never overwrites)."""
    path = task_path(run_dir, task["task_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} exists: a task is never written twice")
    if "task" in result:
        raise ValueError("'task' is reserved for the task description")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, task=np.array(json.dumps(task)), **{k: np.asarray(v) for k, v in result.items()})
    tmp.rename(path)  # a task file is either complete or absent
    return path


def done_task_ids(run_dir: Path) -> set[str]:
    folder = Path(run_dir) / TASK_DIR
    return {p.name[: -len(".npz")] for p in folder.glob("*.npz") if not p.name.endswith(".tmp.npz")} if folder.exists() else set()


def load_run(run_dir: Path) -> tuple[dict, list[tuple[dict, dict]]]:
    """(params, [(task, result), ...]) of a run, tasks sorted by task id; raises if the run folder is missing."""
    run_dir = Path(run_dir)
    params_file = run_dir / "params.json"
    if not params_file.exists():
        raise FileNotFoundError(f"{params_file} not found: run the job first (see the configuration and README.md)")
    params = json.loads(params_file.read_text())
    out = []
    for task_id in sorted(done_task_ids(run_dir)):
        with np.load(task_path(run_dir, task_id)) as f:
            result = {k: f[k] for k in f.files if k != "task"}
            task = json.loads(str(f["task"]))
        out.append((task, result))
    return params, out


def require_complete(params: dict, tasks: list[tuple[dict, dict]]) -> None:
    """Raise unless every task listed in params['task_ids'] is present."""
    expected = set(params["task_ids"])
    found = {t["task_id"] for t, _ in tasks}
    if expected != found:
        missing = sorted(expected - found)
        raise RuntimeError(
            f"run '{params['config']['run_name']}' incomplete: {len(missing)} of {len(expected)} tasks missing, e.g. {missing[:3]}"
        )
