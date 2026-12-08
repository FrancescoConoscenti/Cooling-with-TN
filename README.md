# Cooling with tensor networks

Randomized meter-qubit cooling (Langbehn, Mouloudakis *et al.*, arXiv:2506.11964) prepares
the ground state of a many-body system without knowledge of its spectrum: each system qubit
is coupled weakly, for a time t_M, to a fresh "meter" qubit in its ground state, with a
random meter splitting omega_M > 0 and a random coupling direction, and the meters are reset
after every interaction. The source papers demonstrate the protocol with exact simulations
of up to N = 6 qubits. This project builds a tensor-network (MPS) simulator of the protocol,
with system qubit and meter merged into one site of dimension 4, to find how the cooling
time grows with system size (N = 20-100 in 1D, later 2D) and how it depends on the
coupling strength, the interaction time, the splitting distribution, frustration and
lattice geometry.

The project overview, with the physics, the methods, the status, the results, the open
uncertainties and a code map, is [`OVERVIEW.md`](OVERVIEW.md). It renders on GitHub; in VS Code,
open the Markdown preview (`Ctrl+Shift+V`); the Mermaid code map there needs the extension
"Markdown Preview Mermaid Support" (`bierner.markdown-mermaid`).

## Setup

Requires [pixi](https://pixi.sh). From the project root:

```bash
pixi install
```

The environment (Python, numpy, scipy, matplotlib, h5py, pyyaml, pytest, jupyterlab,
TeNPy) is pinned in `pixi.lock` for linux-64 and osx-arm64; add another platform with
`pixi workspace platform add <platform>`.

## Usage

```bash
pixi run test   # tests of known limits (code/cooling_tn/tests/test_limits.py), about 3 minutes
pixi run test-slow   # also the slow statistical tests (i) of the MPS trajectories, about 45 minutes on one core
pixi run lint   # ruff check --fix and ruff format on code/
pixi run lab    # JupyterLab on the first-results notebooks in code/simulations/
pixi run trajectories --config code/results/configs/<name>.yml --workers 4   # pure-state trajectories -> data/<run_name>/
```

Package `cooling_tn` (in `code/cooling_tn/`):

| module | content |
|---|---|
| `sites.py` | merged system+meter site (d = 4), qubit site (d = 2) where there is no meter, local operators, reset Kraus operators |
| `models.py` | system Hamiltonians as Pauli-term lists (chains, square lattices); tenpy models on qubit or merged sites |
| `sampling.py` | meter splittings, coupling ensembles of papers 1 and 2 (one direction shared by all meters, as in the reference implementation, or one per meter), seeded generators, quasi-Monte Carlo (Sobol) parameter samples |
| `exact.py` | dense simulator (collisions, resets, density matrix per schedule with the populations of levels and S^z sectors, pure-state trajectories, averaged map from samples and its fixed point, the averaged map of one qubit), single-site selection rule, exact single-qubit results |
| `rates.py` | rate (cascade) model: probabilities per collision of the transitions between the energy levels of H_S, their Markov chain, stationary state |
| `reference.py` | E0, spectral gap and spectral norm from ED and DMRG |
| `protocol.py` | MPS trajectories on merged sites (qubit sites where there is no meter): collision model, TEBD per collision, Born-rule measure-and-reset, ground state embedded on merged sites, diagnostics (entanglement, bond dimension, truncation error, meter excitation) |

The reference implementation of the protocol, a Python port of the Mathematica notebook
`Passive_cooling_stochastic_directions.nb`, is `code/reference/Passive_cooling_stochastic_directions.py`;
the package reproduces it exactly (test (d) in `test_limits.py`). Run it with an explicit seed and
output folder, e.g. `pixi run python code/reference/Passive_cooling_stochastic_directions.py --seed 1 --outdir data/reference_seed1`.

## Results log

For each result: the exact command and the data folder it came from.

| result | command | data |
|---|---|---|
| Single qubit: the exact averaged map and its structure, one collision, cooling and heating per collision, stationary state over (gamma, t_M), relaxation along random schedules, with plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/01_single_qubit.ipynb` | none (deterministic or seeded, stored in the notebook outputs) |
| XXZ chain N = 6 (lambda = 1.4, parameters of paper 1, Fig. 7b), gamma = 0.03 J, 8 pure-state trajectories over 2e4/J | `pixi run trajectories --config code/results/configs/fig7b_xxz_chain.yml --workers 4` | not stored (deleted in the clean-up; reproduced by notebooks 01b and 02b) |
| The same chain at early times: 48 trajectories up to t = 5120/J (independent seed), for the statistics of the first cascade steps | `pixi run trajectories --config code/results/configs/fig7b_xxz_chain_early.yml --workers 4` | not stored (deleted in the clean-up; reproduced by notebooks 01b and 02b) |
| XXZ model on the 2 x 3 square lattice, same parameters, 8 trajectories | `pixi run trajectories --config code/results/configs/fig7_xxz_square_2x3.yml --workers 4` | not stored (deleted in the clean-up; reproduced by notebooks 01b and 02b) |
| Many-body cooling with the reference procedure only (one density matrix per random schedule): N = 3 relaxation and late-time energies, N = 4 schedules at weak and strong coupling, N = 4 XXZ cascade on the 2 x 2 plaquette (Section 3; size, geometry and protocol set in its parameter cell), with plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/02_many_body.ipynb` | none: every section computes its own data (seeded, stored in the notebook outputs). executed 2026-12-04 in VS Code (Section 3 with 500 collisions); Section 3 re-executed 2026-12-07 with the plaquette only (same seeds, same plaquette results) and the clearer first-step figure |
| The three exact methods (averaged-map fixed point N = 3, density matrix per schedule N = 4, pure-state trajectories N = 6) and their results, formerly in notebook 02 | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/02b_methods.ipynb` | N = 3, 4: none (seeded, stored in the notebook outputs); N = 6: computed in the notebook (about 45 minutes with 4 workers), same seeds as the three fig7 configurations above. Outputs carried over from the earlier execution of notebook 02 (same code) |
| Rate (cascade) model: motivation, construction, and test against the exact results of notebooks 01, 02 and 02b, with plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/01b_rate_model.ipynb` | N <= 4: none (seeded, stored in the notebook outputs); N = 6: computed in the notebook (about 45 minutes with 4 workers), same seeds as the three fig7 configurations above |
| Tensor networks: mixed states and their TN representations (explanation, N = 3 illustration), TEBD on merged sites and its accuracy, MPS trajectories reproducing the single-qubit relaxation of notebook 01 and the N = 4 weak- and strong-coupling dynamics of notebook 02, one meter at the chain end with qubit sites (d = 2) elsewhere, with plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/03_tensor_networks.ipynb` | none (seeded, stored in the notebook outputs); about 55 minutes with 4 workers, executed 2026-12-07 (Section 3.3 added and executed 2026-12-08) in a cloud container (pip environment with the versions of `pixi.lock`; pixi not available there; executed cell by cell with `nbclient`, which runs the same kernel as the command shown, to keep partial outputs if the run is interrupted) |
| Tensor networks, continued: error and cost of the three representations of the mixed state (MPO of vec(rho), locally purified MPS, pure-state trajectories; MPO and purification defined in the notebook) on one N = 3 schedule, variance ratio of trajectories over one-schedule density matrices; the seven checks before larger N on the XYZ chain (bridge to dense trajectories at N = 6 and 8, Trotter error with the windows of N = 10 and 20, convergence in chi_max and svd_min, entanglement of eigenstates and trajectories, DMRG references up to N = 40 and the definition of cooled, statistics of t_eps at N = 4, cost at N = 10), with plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/03b_representations_and_checks.ipynb` | none (seeded, stored in the notebook outputs); about 45 minutes with 4 workers, executed 2026-12-08 in a cloud container (pip environment with the versions of `pixi.lock`; executed cell by cell with `nbclient`, as notebook 03; the participation-ratio cell of Section 2.4 was added after the run and executed on its own with the cells it depends on, the imports and Section 2.0) |
