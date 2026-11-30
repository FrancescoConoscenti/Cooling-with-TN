# Cooling with tensor networks

## Physics

A tensor-network simulator of the randomized meter-qubit cooling protocol, used to find how
the time to cool a many-body system to within eps of its ground-state energy grows with
system size N (target N = 20-100 in 1D, later 2D lattices), and how it depends on gamma,
t_M, the distribution of meter splittings, frustration and lattice geometry. The source
papers simulate N <= 6 exactly.

- Paper 1: J. Langbehn, G. Mouloudakis et al., "Universal cooling of quantum systems via
  randomized measurements", arXiv:2506.11964 (`Papers/Proof_of_principle__Measurement_induced_cooling_of_a_Qubit-7.pdf`).
- Paper 2: G. Mouloudakis, J. Langbehn et al., "Cooling to the Answer: Benchmarking
  Dissipative Ground State Preparation Against Quantum Annealing and Quantum Imaginary Time
  Evolution" (`Papers/Stochastic_cooling_dynamics__Static___Time_dependent_Hamiltonians-12.pdf`).

Protocol: H_tot = H_S + sum_i (omega_M,i / 2) tau_z,i + sum_i H_SM,i. The meters start in
|down>, interact with the system for t_M and are reset to |down>; the splittings omega_M and
the couplings are redrawn at every reset; this repeats N_qr times, and results are averaged
over trajectories. Averaged map: rho_S -> Tr_M[U(t_M) (rho_S (x) |0><0|_M) U(t_M)^dagger]
(paper 1, Eqs. 2-5).

- omega_M > 0 (positivity sets the direction of energy flow): uniform on [omega_min, omega_max]
  with omega_max ~ ||H_S|| (or 10 J), or half-Gaussian.
- Coupling ensembles: paper 1, isotropic, H_SM = (gamma/2) (n.sigma) (x) tau_x with n uniform
  on the sphere; paper 2, fixed, H_SM = gamma sum_a w_a sigma_a (x) tau_a. gamma differs by a
  factor 2 between the papers; each ensemble keeps the convention of its paper.
- Meter layouts: one meter per site (paper 1) or meters on the last k sites (paper 2).
- Cooling limit ~ max(gamma, 1/t_M): weak coupling and long interaction times give an
  effective rotating-wave approximation. Single qubit, fixed XX coupling and broad uniform
  omega_M: E_S,inf ~ gamma / (pi J(gamma t_M)), J(x) = int_0^x J_0 (paper 1, Eq. 20).
- Rate per reset: P(a <- b) ~ (pi/2) gamma^2 t_M p(Omega_ba) |<a|A|b>|^2 (paper 1, Eq. 31).
- Fidelity bound: 1 - Tr(P0 rho) <= E_S(rho) / Delta_sp (paper 1, Eq. 26).
- Static cooling of the target Hamiltonian is the default; the annealing + cooling variant
  of paper 2 is out of scope for now.

Outputs: <H_S> and excess energy eps(t) = (<H_S> - E0)/J at every reset; ground-state
fidelity; cooling time t_eps (first time eps < eps_target, e.g. 0.05), averaged over
trajectories with error bars; steady-state energy; diagnostics (entanglement entropy, bond
dimension, truncation error, meter excitation probability per reset). Reference quantities
per Hamiltonian: E0, Delta_sp, ||H_S|| (DMRG on H_S and -H_S), plus ED for small N.
Models: TFIM and XYZ/XXZ/XY Heisenberg chains (implemented); then ANNNI, Majumdar-Ghosh,
J1-J2, 2D TFIM/Heisenberg.

Decisions already taken:
- System qubit i and meter i are merged into one site of dimension d = 4: meter terms are
  on-site, so a nearest-neighbour H_S stays nearest-neighbour and TEBD applies.
- Pure-state MPS quantum trajectories are the default. The meter reset is unravelled as:
  measure tau_z with the Born rule, apply tau_x if the outcome is up (on-site, does not
  raise the bond dimension).
- The exact dense simulator (`exact.py`) is for validation at small N only.
- Later, not now: next-nearest-neighbour models via swap gates or MPO-based TDVP; 2D via a
  snake-ordered MPS with TDVP; PEPS only if needed.

## Conventions

- hbar = 1; energies in units of J (single qubit: in units of omega_S).
- Pauli matrices: sigma (system), tau (meter). Heisenberg: H = sum_i sum_a J_a sigma_a,i sigma_a,i+1;
  TFIM: H = g sum_i sigma_z,i - J sum_i sigma_x,i sigma_x,i+1 (paper 1, Eqs. 22, 27; paper 2,
  Fig. 4). Checked: the N = 4 chain with J_a = (1, 1.2, 0.7) has Delta_sp = 2.134 J as quoted
  in paper 1, Fig. 5.
- Open boundary conditions.
- Merged-site basis |s>_sys (x) |m>_meter in numpy kron order, up = 0:
  [up_up, up_down, down_up, down_down]; fixed only in `code/cooling_tn/sites.py`. The dense
  register of `exact.py` uses the same order (qubits s_0, m_0, s_1, m_1, ...).
- Coupling matrix K per meter: H_SM = sum_{a,b} K[a, b] sigma_a (x) tau_b.
- Initial state: all system spins up, all meters down.
- Every run is seeded (`sampling.trajectory_rngs`) and fully described by its config file;
  physical parameters have no default values in function signatures.

## Checks (`code/cooling_tn/tests/test_limits.py`)

- (a) merged site: operators Hermitian, kron ordering, tau_z|down> = -|down>; tenpy merged
  model equals the dense H_S (x) 1_M; initial state.
- (b) omega_M samples non-negative and bounded; same seed gives identical draws; isotropic
  directions and quadrature have the moments of the uniform sphere.
- (c) gamma = 0: <H_S> conserved, meters stay down, rho_S evolves with H_S only.
- (d) reset: Kraus completeness; channel = Tr_M[rho] (x) |down><down|; measure-and-reset
  samples average to the channel (both meter layouts); trajectory average of a full
  collision equals the Kraus channel.
- (e) single qubit: XX probabilities equal Eqs. (C37)-(C39) of paper 1; averaged-map fixed
  point equals H/(C+H); Eq. (20) within 3% for broad omega_M; Eq. (31) with the isotropic
  average 2/3 within 1%.
- (f) Delta_sp = 2.134 J for paper 1's N = 4 chain; DMRG equals ED for E0, ||H_S|| and the
  gap (TFIM N = 10, XXZ N = 12).
- (g) fidelity bound 1 - Tr(P0 rho) <= E_S(rho)/Delta_sp, tight on the two lowest levels.
- (h) TODO (needs TEBD engine): TEBD trajectory with fixed draws equals the dense one for
  N <= 6; trajectory average equals the averaged map for N <= 4.
- (i) TODO (needs TEBD engine): reproduce paper 1, Fig. 5 and paper 2, Fig. 4b.

## Layout

- `code/cooling_tn/`: the package; all physics lives here (sites, models, sampling, exact,
  reference, protocol). Reusable functions only, no hard-coded parameters.
- `code/cooling_tn/tests/`: tests of known limits (`test_limits.py`) and regressions.
- `code/simulations/`: notebooks for quick, small-scale first results; every plot is followed
  by a markdown cell commenting it. Notebooks import the package and do not redefine physics.
- `code/results/`: scripts for longer production runs (parameters from command line or config
  file, logging to console and to a log file in the run folder, outputs in `data/<run-name>/`
  with `params.json`, runnable on a cluster unchanged); final figures in `code/results/figures/`.
- `data/`: one subfolder per run, parameters and log next to the outputs; never edited by hand.
- `manuscript/` (LaTeX paper), `notes/` (LaTeX notes), `slides/`.
- `overview.html`: project overview page with embedded code map; sources in `notes/overview/`.
- `Papers/`: source PDFs (read-only).

## How to run

- `pixi install`: create the environment from `pixi.lock`
- `pixi run test`: run the tests
- `pixi run lab`: open the first-results notebooks
- No results scripts yet.

## Rules

- All physics goes in the package; notebooks and scripts only call it.
- First results go in notebooks in code/simulations/, with every plot commented in a markdown cell.
- Longer, complete runs go in scripts in code/results/, with parameters from config, logging to a log file, and outputs in data/<run-name>/.
- Run `pixi run test` after any change to the package; do not trust new results if a limit test fails.
- Never edit files in `data/` by hand.
- Record every command used to produce a result in README.md.
- Always report uncertainties and decisions taken without being sure, in the reply to the user and in the overview's "Uncertainties and decisions" section.
- Keep overview.html up to date: after any change to the package structure, new results or figures, or a change of status, update notes/overview/ and rebuild overview.html (see "Updating the overview" below).

## Updating the overview

`overview.html` is one self-contained page describing the project, with an interactive code
map. Its text is `notes/overview/overview.tex`, written following the `physics-explainer`
skill (objective tone, physics first, motivation and approximations explicit, sources named,
honesty rules) and rendered with the `render-latex-review-html` skill. The code map is
generated with the `code-map` skill (architecture mode) from `notes/overview/codemap.json`
into `notes/overview/code-map.html`. Only the sources (`overview.tex`, `codemap.json`) are
committed; the two generated pages are git-ignored.

Content of `overview.tex`: an `article` with `\title{Cooling with tensor networks: project
overview}` and `\maketitle` (no author, no date). Do not load the `physics` package (KaTeX
renders only `\ket`/`\bra` of it); define commands with `\newcommand`. Sections, adapted to
the project as it grows: Summary (question, approach, status, main results; readable on its
own), Physics (model, question, why it matters, conventions), Methods (numerical methods,
control parameters, approximations and their validity), Code map (one sentence, then a
paragraph containing only the line `CODEMAPPLACEHOLDER`), How to run (pixi tasks), Results
(figures from `code/results/figures/` with relative paths, what they show, command and data
folder of each), Uncertainties and decisions (every unclear point and every decision taken
without being sure, with alternatives and reasons; resolved items marked as resolved and
how), Open questions and further directions, References (`thebibliography`).

Build (from the project root):

```bash
# 1. code map (code-map skill)
node <code-map skill dir>/scripts/generate.mjs notes/overview/codemap.json notes/overview/code-map.html
# 2. text (render-latex-review-html skill)
python3 ~/.cache/render-latex-review-html/build_html.py notes/overview/overview.tex -o overview.html
# 3. embed the map into the page, replacing the placeholder
python3 - <<'EOF'
import base64, re
from pathlib import Path
page = Path('overview.html').read_text()
cm = base64.b64encode(Path('notes/overview/code-map.html').read_bytes()).decode()
frame = ('<iframe title="Code map" style="width:100%;height:80vh;border:1px solid #999" '
         f'src="data:text/html;base64,{cm}"></iframe>')
page, n = re.subn(r'<p>\s*CODEMAPPLACEHOLDER\s*</p>', frame, page)
assert n == 1, 'placeholder not found'
Path('overview.html').write_text(page)
EOF
```

Whenever the project changes in a way the overview describes (new or restructured package
modules, new notebooks or results scripts, new results or figures, a change of status, new
uncertainties or decisions, or open questions):

1. Edit `notes/overview/overview.tex` with minimal changes: update the affected sections only; adapt the section structure if the project has grown in a new direction.
2. Update "Uncertainties and decisions": add new ones, mark resolved ones.
3. If the code structure changed, update `notes/overview/codemap.json` (re-scan the changed parts, keep the citations real) and regenerate `code-map.html`.
4. Rebuild and re-embed (the three commands above), and check the page renders (headless screenshot if available).
5. Commit the updated sources together with the change they describe.

## Status

- Implemented and tested: merged d = 4 site, Hamiltonians (TFIM, Heisenberg family) with a
  dense and a tenpy backend, sampling of the protocol parameters, dense simulator (collision,
  measure-and-reset, exact channel, averaged map, fixed point), exact single-qubit results of
  paper 1, reference quantities from ED and DMRG.
- First results: `code/simulations/01_single_qubit_exact.ipynb` reproduces the structure of
  paper 1, Fig. 2 (single-qubit steady state vs gamma and t_M) with the dense simulator; the
  t_M-limited plateaus agree with the published curves within 3%.
- Unresolved: the published curves of paper 1, Fig. 2b match this code only with gamma -> gamma/2,
  although the code reproduces the paper's exact formulas for H_SM = (gamma/2) sigma tau_x
  (Eqs. C37-C39, 20). Possibly the numerics behind Fig. 2 used (gamma/4) sigma tau_x. To be
  clarified with the authors before comparing many-body results with paper 1, Figs. 4-7.
- Not yet written: the TEBD trajectory loop (`protocol.run_trajectory`, stub), results
  scripts, next-nearest-neighbour and 2D models. Tests (h) and (i) are skipped until then.
- Open questions: meter layout for the main study (every site or k edge meters); definition
  of "cooled" (energy threshold eps or fidelity threshold); whether hardware noise (T1, T2,
  finite meter temperature) enters a feasibility study; entanglement growth during the
  transient limiting chi; gapless models needing gamma and t_M that scale with N.
