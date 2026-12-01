# data/

One subfolder per run, `data/<run-name>/`, written by the scripts in `code/results/`:

- `params.json`: every parameter of the run (model, protocol, sampling, numerics, seed);
- `<run-name>.log`: the log of the run (progress, timing, convergence information);
- large outputs (`*.h5`, `*.npz`): **not tracked in git** (see `.gitignore`).

Files in this folder are never edited by hand. To regenerate the large outputs of a run,
rerun the command recorded for it in the "Results log" of `README.md`; the parameters are
in its `params.json`, and the seeds make the stochastic trajectories reproducible.

Runs (commands in the results log of `README.md`):

- `fig7b_xxz_chain/`: paper 1, Fig. 7b, XXZ chain N = 6, gamma = 0.03 J, 8 trajectories.
- `fig7b_xxz_chain_halfgamma/`: the same at gamma = 0.015 J.
- `fig7b_xxz_chain_early/`: the chain of `fig7b_xxz_chain/` at early times, 48 trajectories up to t = 5120/J.
- `fig7_xxz_square_2x3/`: XXZ model on the 2 x 3 square lattice, 8 trajectories.

All outputs here are small text files and are tracked.
