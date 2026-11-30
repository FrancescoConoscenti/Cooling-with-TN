# data/

One subfolder per run, `data/<run-name>/`, written by the scripts in `code/results/`:

- `params.json`: every parameter of the run (model, protocol, sampling, numerics, seed);
- `<run-name>.log`: the log of the run (progress, timing, convergence information);
- large outputs (`*.h5`, `*.npz`): **not tracked in git** (see `.gitignore`).

Files in this folder are never edited by hand. To regenerate the large outputs of a run,
rerun the command recorded for it in the "Results log" of `README.md`; the parameters are
in its `params.json`, and the seeds make the stochastic trajectories reproducible.

No runs yet.
