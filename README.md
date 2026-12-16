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
pixi run jobs --config code/results/configs/<name>.yml --workers <cores>     # any cluster run (resumable: add --resume) -> data/<run_name>/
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
| `protocol.py` | MPS trajectories on merged sites (qubit sites where there is no meter): collision model, TEBD per collision, Born-rule measure-and-reset, trajectories from other product states, ground state embedded on merged sites, diagnostics (entanglement, bond dimension, truncation error, meter excitation) |
| `analysis.py` | cooling times from excess-energy series: crossing of the ensemble mean, first-passage times, resampled statistical errors and the number of trajectories for a given error |
| `runs.py` | run folders of `code/results/run_jobs.py`: one file per finished task, `load_run` for the notebooks |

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
| Mixed state of the protocol: MPO of vec(rho) (plain and trace-renormalized), locally purified MPS and pure-state trajectories on one N = 3 schedule in the weak regime (error, trace, positivity, CPU time), scaling of the cost with N = 3-6 (Section 3, cluster), variance ratio R of trajectories over one-schedule density matrices, parallel speed-up; MPO and purification defined in the notebook | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 code/simulations/03b_mixed_state_representations.ipynb`; Section 3 by executing the whole notebook on a cluster node with `COOLING_WORKERS=<cores>` (about 15 hours on 16 cores) | none (seeded, stored in the notebook outputs); executed 2026-12-14 in a cloud container (pip environment with the versions of `pixi.lock`; cell by cell with `nbclient`); the cells marked [cluster] compute Section 3 and are not executed yet |
| Bond dimension and TEBD: dense against MPS trajectories with the same random numbers and convergence in chi_max (N = 4 here; N = 6, 8 with 16 seeds on the cluster), Trotter error against N and dt (N = 4, 6 here; N = 4-20 on the cluster) | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 code/simulations/03c_bond_dimension_tebd.ipynb` after the runs `03c_bridge`, `03c_trotter` | `data/03c_bridge/`, `data/03c_trotter/`; executed 2026-12-14 in a cloud container (pip environment with the versions of `pixi.lock`; cell by cell with `nbclient`); the cells marked [cluster] read the runs listed below and are not executed yet |
| Entanglement along trajectories: eigenstate entanglement, spread of three initial product states over the eigenstates, eigenstates occupied by exact trajectories (N = 6 here, N = 8 on the cluster), truncated TEBD trajectories (cluster) | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 code/simulations/03d_entanglement_trajectories.ipynb` after the runs `03d_dense_states_N8`, `03d_mps_truncated` | `data/03d_dense_states_N8/`, `data/03d_mps_truncated/`; executed 2026-12-14 in a cloud container (pip environment with the versions of `pixi.lock`; cell by cell with `nbclient`); the cells marked [cluster] read the runs listed below and are not executed yet |
| Protocol parameters: target eps = 0.1 Delta_N, stationary energy E_inf ~ a N / (pi t_M) and speed of cooling from rate-model scans (N = 4-8), recipe R1, statistics of the crossing time from jump processes; DMRG to N = 40 here, to N = 100, rate model at N = 10 and 1000 dense trajectories at N = 4, 6 on the cluster | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 code/simulations/04a_protocol_parameters.ipynb` after the runs `04a_*` | `data/04a_dmrg_large_N/`, `data/04a_rate_model_N10/`, `data/04a_dense_R1_N4/`, `data/04a_dense_R1_N6/`, `data/04a_dense_R0_N4/`; executed 2026-12-14 in a cloud container (pip environment with the versions of `pixi.lock`; cell by cell with `nbclient`); the cells marked [cluster] read the runs listed below and are not executed yet |
| Cost of cooling with MPS trajectories: collisions and evolution time to cool for R1 (N = 4-20), cost per unit time from the benchmark (cluster), CPU time to cool per chi_max | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 code/simulations/04b_cost.ipynb` after the run `04b_collision_benchmark` (and those of 04a) | `data/04b_collision_benchmark/`; executed 2026-12-14 in a cloud container (pip environment with the versions of `pixi.lock`; cell by cell with `nbclient`); the cells marked [cluster] read the runs listed below and are not executed yet |

### Cluster runs

Every run is described by its configuration in `code/results/configs/`, including the cluster resources it needs
(section `slurm`: cores, memory per core, time; not part of the physics). All Slurm files are in `code/results/cluster/`,
and one script submits any runs, each with its own resources:

```bash
bash code/results/cluster/submit.sh 04a_dense_R1_N6 03c_bridge   # the named runs
bash code/results/cluster/submit.sh all                          # every configuration with a slurm section
bash code/results/cluster/submit.sh --dry-run all                # print the sbatch commands only
```

Each job runs `code/results/cluster/job.sh`: `pixi run jobs ...` for a run of `run_jobs.py` (resumed automatically if
`data/<run>/` exists, e.g. after a time limit), or the whole notebook for `03b_notebook`. Slurm logs go to
`logs/slurm/<run>-<jobid>.out` (not tracked). Each finished task is written at once to `data/<run>/tasks/`; the
`*.npz` task files are not tracked in git (see `data/README.md`): copy `data/<run>/` back from the cluster before
executing the notebooks. To change the resources of a run, edit its `slurm` section and submit again. Rough costs
(measured per collision here, extrapolated):

| run | notebook | what | CPU (rough) | longest task |
|---|---|---|---|---|
| `04a_dmrg_large_N` | 04a | DMRG references, N = 40-100, chi_max = 128 | a few hours | a few hours (N = 100) |
| `04a_rate_model_N10` | 04a, 04b | rate model at N = 10, recipes R1 and R0 | 30 minutes | 15 minutes |
| `04a_dense_R1_N4`, `04a_dense_R1_N6`, `04a_dense_R0_N4` | 04a, 04b | 1000 dense trajectories each | 1.5, 55 and 7 core-hours | minutes |
| `04b_collision_benchmark` | 04b | cost per unit time, N = 4-20, chi_max = 16-256, MPS and dense | about 20 core-hours | 2-3 hours |
| `03c_bridge` | 03c | dense against TEBD, N = 6 and 8, 16 seeds | about 17 core-hours | about 1 hour |
| `03c_trotter` | 03c | Trotter error, N = 4-20 | about 10 core-hours | several hours (N = 20, Neel) |
| `03d_dense_states_N8` | 03d | 12 exact trajectories at N = 8, states kept | about 90 core-hours | about 7.5 hours |
| `03d_mps_truncated` | 03d | truncated TEBD trajectories, N = 6 and 8 | about 120 core-hours | about 5 hours |
| `03b_notebook` | 03b | the whole notebook (Section 3: MPO against trajectories, N = 3-6) | about 15 hours on 16 cores | the whole run |
