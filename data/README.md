# data/

One subfolder per run, `data/<run-name>/`, written by the scripts in `code/results/`:

- `params.json`: every parameter of the run (model, protocol, sampling, numerics, seed);
- `<run-name>.log`: the log of the run (progress, timing, convergence information);
- large outputs (`*.h5`, `*.npz`): **not tracked in git** (see `.gitignore`).

Files in this folder are never edited by hand. To regenerate the large outputs of a run,
rerun the command recorded for it in the "Results log" of `README.md`; the parameters are
in its `params.json`, and the seeds make the stochastic trajectories reproducible.

Runs of `code/results/run_jobs.py` (the cluster runs of notebooks 03c, 03d, 04a and 04b) keep one file per
finished task in `data/<run-name>/tasks/*.npz` (not tracked), next to `params.json` and the log (tracked).
The notebooks read them with `cooling_tn.runs.load_run`; their cells that do so are marked [cluster] and
fail until the run folder is present (copy it back from the cluster). Notebooks 01-03 compute their own
data. The N = 6 trajectory runs `fig7*` were deleted in the clean-up of December 2026; the notebooks 01b
and 02b reproduce them exactly from the seeds in `code/results/configs/fig7*.yml`.
