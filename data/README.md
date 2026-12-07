# data/

One subfolder per run, `data/<run-name>/`, written by the scripts in `code/results/`:

- `params.json`: every parameter of the run (model, protocol, sampling, numerics, seed);
- `<run-name>.log`: the log of the run (progress, timing, convergence information);
- large outputs (`*.h5`, `*.npz`): **not tracked in git** (see `.gitignore`).

Files in this folder are never edited by hand. To regenerate the large outputs of a run,
rerun the command recorded for it in the "Results log" of `README.md`; the parameters are
in its `params.json`, and the seeds make the stochastic trajectories reproducible.

No runs are stored at present: the notebooks compute their own data. The N = 6 trajectory runs
`fig7*` were deleted in the clean-up of December 2026; the notebooks 01b and 02b reproduce them exactly
from the seeds in `code/results/configs/fig7*.yml`.

All outputs here are small text files and are tracked.
