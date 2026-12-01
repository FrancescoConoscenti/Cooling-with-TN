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
pixi run test   # tests of known limits (code/cooling_tn/tests/test_limits.py)
pixi run lab    # JupyterLab on the first-results notebooks in code/simulations/
pixi run trajectories --config code/results/configs/<name>.yml --workers 4   # pure-state trajectories -> data/<run_name>/
```

Package `cooling_tn` (in `code/cooling_tn/`):

| module | content |
|---|---|
| `sites.py` | merged system+meter site (d = 4), local operators, reset Kraus operators |
| `models.py` | system Hamiltonians as Pauli-term lists (chains, square lattices); tenpy models on qubit or merged sites |
| `sampling.py` | meter splittings, coupling ensembles of papers 1 and 2 (one direction shared by all meters, as in the reference implementation, or one per meter), seeded generators, quasi-Monte Carlo (Sobol) parameter samples |
| `exact.py` | dense simulator (collisions, resets, density matrix per schedule, pure-state trajectories, averaged map from samples and its fixed point) and exact single-qubit results |
| `reference.py` | E0, spectral gap and spectral norm from ED and DMRG |
| `protocol.py` | MPS trajectory protocol: configuration (TEBD loop not written yet) |

The reference implementation of the protocol, a Python port of the Mathematica notebook
`Passive_cooling_stochastic_directions.nb`, is `code/reference/Passive_cooling_stochastic_directions.py`;
the package reproduces it exactly (test (d) in `test_limits.py`). Run it with an explicit seed and
output folder, e.g. `pixi run python code/reference/Passive_cooling_stochastic_directions.py --seed 1 --outdir data/reference_seed1`.

## Results log

For each result: the exact command and the data folder it came from.

| result | command | data |
|---|---|---|
| Paper 1, Fig. 2: single-qubit steady state vs gamma and t_M (structure reproduced; published Fig. 2b matched only with gamma -> gamma/2, see notebook Section 5; the reference implementation gives this code's values, notebook 02), with plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/01_single_qubit_exact.ipynb` | none (deterministic, stored in the notebook outputs) |
| Check against the reference implementation (N = 3 reproduced to 1e-12; single qubit with the reference code; shared vs per-meter directions), with plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/02_reference_implementation.ipynb` | none (seeded, stored in the notebook outputs) |
| Paper 1, Fig. 7b: XXZ chain, N = 6, gamma = 0.03 J, 8 pure-state trajectories | `pixi run trajectories --config code/results/configs/fig7b_xxz_chain.yml --workers 4` | data/fig7b_xxz_chain/ |
| Same at gamma/2 (convention test, same random numbers) | `pixi run trajectories --config code/results/configs/fig7b_xxz_chain_halfgamma.yml --workers 4` | data/fig7b_xxz_chain_halfgamma/ |
| Paper 1, Fig. 7b, early times: the same chain, 48 trajectories up to t = 5120/J (independent seed) | `pixi run trajectories --config code/results/configs/fig7b_xxz_chain_early.yml --workers 4` | data/fig7b_xxz_chain_early/ |
| XXZ model on the 2 x 3 square lattice, parameters of Fig. 7b, 8 trajectories | `pixi run trajectories --config code/results/configs/fig7_xxz_square_2x3.yml --workers 4` | data/fig7_xxz_square_2x3/ |
| Paper 1, Figs. 4 (N = 3), 5 (N = 4) and 7 (from the four runs above) against the published curves, with the tests of the gamma normalization (Fig. 4) and of the omega_M window (Figs. 4d, 5), plots and comments | `pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/03_many_body.ipynb` | Figs. 4, 5: none (seeded, stored in the notebook outputs); Fig. 7: the four data folders above |
