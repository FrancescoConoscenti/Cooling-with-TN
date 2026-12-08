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
  with omega_max ~ ||H_S|| (or 10 J), or half-Gaussian. The window is chosen per system to
  contain the Bohr frequencies of a path from the initial state to the ground state.
- Coupling ensembles: paper 1, isotropic, H_SM = (gamma/2) (n.sigma) (x) tau_x with ONE unit
  vector n per reset, uniform on the sphere and shared by all meters, as in the reference
  implementation (`sampling` ensemble 'isotropic_shared'; 'isotropic_independent' draws one
  direction per meter, same averaged map to O(gamma^2)); paper 2, fixed,
  H_SM = gamma sum_a w_a sigma_a (x) tau_a. gamma differs by a factor 2 between the papers;
  each ensemble keeps the convention of its paper.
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
- The reference implementation of the protocol is
  `code/reference/Passive_cooling_stochastic_directions.py` (Python port of the Mathematica
  notebook Passive_cooling_stochastic_directions.nb). cooling_tn reproduces it with the same
  random numbers (test (d)); when the papers and the reference implementation differ, the
  reference implementation defines the protocol.
- System qubit i and meter i are merged into one site of dimension d = 4: meter terms are
  on-site, so a nearest-neighbour H_S stays nearest-neighbour and TEBD applies. A site without
  a meter (e.g. meters on the last k sites, paper 2) is a plain qubit site, d = 2
  (`sites.protocol_sites`): a meter that is never coupled stays in |down> and is left out of
  the MPS; `exact.py` keeps a meter on every site and `protocol.mps_to_vector` puts it in |down>.
- Pure-state MPS quantum trajectories are the default. The meter reset is unravelled as:
  measure tau_z with the Born rule, apply tau_x if the outcome is up (on-site, does not
  raise the bond dimension).
- The exact dense simulator (`exact.py`) is for validation at small N only.
- Results are compared only with the reference implementation, never with published figures:
  the values of gamma quoted in the papers may be reported in another convention. Published
  parameter values are used as parameters, not as benchmarks.
- Notebooks report results computed with `cooling_tn` only. The reference implementation
  defines the protocol and its agreement with `cooling_tn` is checked in the tests (check (d));
  its own results are not reported in notebooks.
- Notebook 02 (many body) uses only the procedure of the reference implementation: one system
  density matrix per random schedule, unconditional reset of the meters, mean over schedules
  (`exact.schedule_states`, computed with `cooling_tn`); N = 3, 4 and 5 (N = 6 costs ~90 s per
  collision). Notebook 02b presents the three exact methods (fixed point of the averaged map,
  density matrix per schedule, pure-state trajectories) and their results (N = 3, 4, 6).
- Notebooks 01 (single qubit), 02 and 02b (many body) explain results with exact quantities only:
  the averaged map, the spectrum, selection rules and conservation laws. The rate (cascade) model
  `rates.py` (populations of the energy levels of H_S as a Markov chain per collision, with
  resonant cooling saturating as gamma J(gamma t_M) and counter-rotating heating at second order;
  approximations made in this project, not in the papers; valid for weak coupling and resolved
  transitions) is motivated, constructed and tested against the exact results in notebook 01b.
- Notebook 03 (tensor networks) explains how the mixed state of the protocol can be represented
  with tensor networks (MPO, purification, pure-state trajectories; explanation only, trajectories
  are the method used) and how a collision is evolved with TEBD on merged sites, and reproduces
  results of notebooks 01 (single-qubit relaxation, Section 6) and 02 (N = 4 chain at weak and
  strong coupling, Section 2) with MPS trajectories (`protocol.run_trajectory`), next to the exact
  results; Section 3.3 cools the same N = 4 chain with one meter at the chain end (qubit sites,
  d = 2, elsewhere). Sizes beyond exact reach are not in the notebook (they belong in `code/results/`).
- Notebook 03b (tensor networks, continued), Part 1: compares the error and the cost of the three
  representations of the mixed state (MPO of vec(rho), locally purified MPS, pure-state
  trajectories) on one N = 3 schedule against its exact density matrix, and the extra runs that
  trajectories need over one-schedule density matrices (variance ratio R). The MPO and the
  purification are defined in the notebook itself, not in the package (decided by the user: they
  are comparisons, not tools of the project). Part 2: the seven checks before larger N, on the XYZ
  chain J_a = (1, 1.2, 0.7) with the weak-coupling setting (a meter on every site, omega_M uniform
  on [0, E_max - E0], gamma = 0.04 Delta_N, t_M = 30/J): bridge to dense trajectories with the
  same random numbers (N = 6, 8), Trotter error with the windows of N = 10 and 20, convergence in
  chi_max and svd_min, entanglement of the transient (eigenstates by ED up to N = 12), DMRG
  references and the definition of "cooled", statistics of t_eps (N = 4), cost. Short windows of
  collisions only; the complete checks belong in the production scripts. 2D lattices go in
  another notebook.
- TEBD settings of the first MPS results: Suzuki-Trotter order 4, dt = 0.2/J (one collision at
  t_M = 30/J, N = 4, omega_M <= 10 J: infidelity <= 1.4e-5; relative error of the meter excitation
  1-2e-3 at weak coupling, where it is ~0.01, and 2e-4 at strong coupling); chi_max >= 4**(N/2)
  means no truncation for N <= 6. Trotter order and dt are checked against the dense evolution
  (notebook 03, Section 2.2) whenever omega_M,max, gamma or t_M change substantially.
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
  register of `exact.py` uses the same order (qubits s_0, m_0, s_1, m_1, ...). Qubit sites (no
  meter): tenpy `SpinHalfSite(conserve=None)`, same Pauli names, up = 0.
- Coupling matrix K per meter: H_SM = sum_{a,b} K[a, b] sigma_a (x) tau_b.
- Initial state: all system spins up, all meters down.
- Every run is seeded (`sampling.trajectory_rngs`) and fully described by its config file;
  physical parameters have no default values in function signatures.

## Checks (`code/cooling_tn/tests/test_limits.py`)

- (a) merged site: operators Hermitian, kron ordering, tau_z|down> = -|down>; qubit site (no
  meter): same Pauli names, up = 0, embedded as |s>|down>; tenpy merged model and collision
  model equal the dense H_S (x) 1_M and H_tot, with meters on every site or on some sites (then
  restricted to the uncoupled meters in |down>, a subspace they do not leave); initial state;
  embedded ground state; square-lattice bonds (3 x 2 has 7 bonds,
  Ly = 1 is the chain) and heisenberg_lattice on chain bonds equals heisenberg_chain.
- (b) omega_M samples non-negative and bounded; same seed gives identical draws; isotropic
  directions and quadrature have the moments of the uniform sphere; 'isotropic_shared' gives
  all meters the same direction in one reset, 'isotropic_independent' different ones; the
  inverse-CDF map from the unit cube (quasi-Monte Carlo) gives the right splittings and
  directions, and Sobol points reproduce the sphere moments.
- (c) gamma = 0: <H_S> conserved, meters stay down, rho_S evolves with H_S only.
- (d) reset: Kraus completeness; channel = Tr_M[rho] (x) |down><down|; measure-and-reset
  samples average to the channel (both meter layouts); trajectory average of a full
  collision equals the Kraus channel; the dense channel evolution reproduces the reference
  implementation (N = 3 XYZ chain, seed 1, data in `tests/data/`) to 1e-9, through
  `exact.schedule_states`; populations of the energy levels and of the S^z sectors sum to one
  and give back the energy and S^z.
- (e) single qubit: XX probabilities equal Eqs. (C37)-(C39) of paper 1; averaged-map fixed
  point equals H/(C+H); the averaged qubit map with 3 equally spaced phi does not couple
  populations and coherences, and its fixed point is H/(C+H); Eq. (20) within 3% for broad omega_M; isotropic directions, broad omega_M: fixed point equals
  <gamma_perp^2>/(pi <gamma_perp J(gamma_perp t_M)>) (paper 1, App. C 6-7) within 3%; Eq. (31) with the isotropic
  average 2/3 within 1%; the quasi-Monte Carlo stationary energy (used for the many-body
  averaged maps) equals the quadrature value within 1%.
- (f) Delta_sp = 2.134 J for paper 1's N = 4 chain; DMRG equals ED for E0, ||H_S|| and the
  gap (TFIM N = 10, XXZ N = 12).
- (g) fidelity bound 1 - Tr(P0 rho) <= E_S(rho)/Delta_sp, tight on the two lowest levels;
  trace distance; single-site selection rule (levels reached from the all-up state of the XXZ
  chain by one Pauli operator: the six one-magnon levels).
- (h) MPS trajectories (`protocol.py`): the tenpy collision model equals the dense H_tot (check a);
  a TEBD trajectory with the same draws and measurement random numbers equals the dense one
  collision by collision (state overlap, marginal p_up, outcomes, energy; N = 1, 3, 4 with an edge
  meter, 4 with meters on sites 2 and 0 only, 6; qubit sites where there is no meter), and after each reset its bond dimension is at most that of a state of N qubits
  (the zero Schmidt values left by the reset are dropped); the average over outcomes of trajectories following one schedule equals the exact
  channel evolution of that schedule; trajectories with independent draws average to the averaged
  map (N = 2, quasi-Monte Carlo map).
- (i) slow, run with `pixi run test-slow` (about 45 min on one core): TEBD trajectories reproduce,
  within statistical errors, the mean energy of the reference implementation's procedure (N = 3,
  first 10 collisions, against 2000 dense schedules) and the dense N = 4 weak-coupling cascade of
  notebook 02 (first 20 collisions) (no comparison with published figures).
- (j) rate model: Eq. (31) limit for gamma t_M << 1; single-qubit stationary energy equals the
  exact averaged-map fixed point within 3% (t_M- and gamma-limited regimes); rates independent of
  the basis inside degenerate levels; probability conserved.

## Layout

- `code/cooling_tn/`: the package; all physics lives here (sites, models, sampling, exact,
  reference, protocol). Reusable functions only, no hard-coded parameters.
- `code/cooling_tn/tests/`: tests of known limits (`test_limits.py`) and regressions.
- `code/simulations/`: notebooks for quick, small-scale first results; every plot is followed
  by a markdown cell commenting it. Notebooks import the package and do not redefine physics
  (exception, decided by the user: the MPO and purification representations of notebook 03b).
- `code/results/`: scripts for longer production runs (parameters from command line or config
  file, logging to console and to a log file in the run folder, outputs in `data/<run-name>/`
  with `params.json`, runnable on a cluster unchanged); final figures in `code/results/figures/`.
  `many_body_trajectories.py` runs pure-state trajectories (dense, N <= 6) in parallel from a
  YAML config in `code/results/configs/`. The notebooks compute their own data (01b and 02b
  compute the N = 6 trajectories with the seeds of `code/results/configs/fig7*.yml`); they do not read `data/`.
- `data/`: one subfolder per run, parameters and log next to the outputs; never edited by hand.
- `notes/`: LaTeX notes and explanations (created when the first note is written).
- `OVERVIEW.md`: project overview with math and a Mermaid code map, readable on GitHub and in the VS Code Markdown preview.
- `code/reference/`: the reference implementation of the protocol (read-only; run it with
  `--seed` and `--outdir`, otherwise it writes next to itself).
- `Papers/`: source PDFs (read-only).

## How to run

- `pixi install`: create the environment from `pixi.lock`
- `pixi run test`: run the tests (about 3 minutes; slow tests skipped)
- `pixi run test-slow`: also run the slow statistical tests (i) (about 45 minutes on one core)
- `pixi run lint`: ruff check (safe fixes) and ruff format on `code/` (the reference implementation is excluded)
- `pixi run lab`: open the first-results notebooks
- `pixi run trajectories --config code/results/configs/<name>.yml --workers 4`: pure-state
  trajectories for one configuration, written to `data/<run_name>/` (refuses to overwrite).

## Rules

- All physics goes in the package; notebooks and scripts only call it.
- First results go in notebooks in code/simulations/, with every plot commented in a markdown cell.
- Notebooks explain results physically; checks whose only purpose is agreement (with the reference
  implementation or with published values) belong in the tests, not in notebooks.
- Longer, complete runs go in scripts in code/results/, with parameters from config, logging to a log file, and outputs in data/<run-name>/.
- Run `pixi run test` after any change to the package; do not trust new results if a limit test fails.
- Never edit files in `data/` by hand.
- Record every command used to produce a result in README.md.
- Always report uncertainties and decisions taken without being sure, in the reply to the user and in the "Uncertainties and decisions" section of OVERVIEW.md.
- Keep OVERVIEW.md up to date: after any change to the package structure, new results or figures, or a change of status, update it (see "Updating the overview" below).

## Updating the overview

`OVERVIEW.md` (project root) describes the whole project, with math and a code map. It is plain
text, committed to git, and renders directly on GitHub (MathJax for math, native Mermaid
diagrams) and in the VS Code Markdown preview (`Ctrl+Shift+V`, or `Ctrl+K V` side by side; math
by the built-in KaTeX, Mermaid with the extension "Markdown Preview Mermaid Support",
`bierner.markdown-mermaid`). The text follows the `physics-explainer` skill (objective tone,
physics first, motivation and approximations explicit, sources named, honesty rules).

Content: start with `# Cooling with tensor networks: project overview`. Sections (`##`), adapted to
the project as it grows (add, split, merge or rename where needed): Summary (question,
approach, status, main results; readable on its own), Physics (model, question, why it matters,
conventions), Methods (numerical methods, control parameters, approximations and their
validity), Code map (Mermaid diagram plus component table), How to run (pixi tasks), Results
(figures, what they show, command and data folder of each), Uncertainties and decisions (every
unclear point and every decision taken without being sure, with alternatives and reasons;
resolved items marked as resolved and how), Open questions and further directions, References.

Markdown rules (GitHub uses MathJax, VS Code uses KaTeX; write math both support):
- Inline math `$...$`; display math `$$...$$` on its own lines, with an empty line before and after.
- Standard LaTeX math only: no `\newcommand` or other macros, no `physics`-package commands
  (write `\langle \psi | H | \psi \rangle`, `[A, B]`, `\mathrm{d}x` explicitly), no `\label`/`\eqref`
  and no equation numbering: refer to equations in words. Avoid backslash-punctuation such as
  `\,` `\{` `\|` (Markdown may eat the backslash on GitHub): use `\ `, `\lbrace`, `\lVert`.
  No math containing `|` inside table cells.
- Figures: `![Short description](code/results/figures/<name>.png)` with a relative path,
  followed by a sentence saying what the figure shows. PNG or SVG, not PDF. Figures shown in
  `OVERVIEW.md` are committed.
- Links to code: relative links, e.g. [`sites.py`](code/cooling_tn/sites.py); a line anchor
  (`code/cooling_tn/sites.py#L91`) jumps to the line on GitHub.

Code map: made, and redone after every change of the code structure, with the `codemap` skill
(`/codemap`), which reads the code and writes the "Code map" section of `OVERVIEW.md`:
(1) a coloured Mermaid `flowchart LR` of the conceptually important files only (core package,
checks, first results, complete results, data, TeNPy), grouped by role, with the file name and a
one-line description inside each box, the skill's fixed palette and shapes, and a legend line
under the diagram; (2) a table with one row per node: file as a relative link (with line
anchors), role, key functions or classes. Keep the paragraph above the diagram that says which
dependencies are drawn. An interactive HTML map can be generated on request with the `code-map`
plugin.

Whenever the project changes in a way the overview describes (new or restructured package
modules, new notebooks or results scripts, new results or figures, a change of status, new
uncertainties or decisions, or open questions):

1. Edit `OVERVIEW.md` with minimal changes: update the affected sections only; adapt the section structure if the project has grown in a new direction.
2. Update "Uncertainties and decisions": add new ones, mark resolved ones.
3. If the code structure changed, redo the code map with the `codemap` skill (`/codemap`) from the actual code: diagram, legend and component table (including line anchors).
4. Check the rendering if possible: validate the Mermaid block with `npx -y @mermaid-js/mermaid-cli -i <file-with-the-block>.mmd -o <out>.svg` (in a cloud container pass a puppeteer config with `"executablePath": "/opt/pw-browsers/chromium"` and `"args": ["--no-sandbox"]` via `-p`), and render the formulas with KaTeX if available; otherwise ask the user to glance at the preview.
5. Commit `OVERVIEW.md` together with the change it describes.

## Status

- Implemented and tested: merged d = 4 site (qubit d = 2 site where there is no meter), Hamiltonians (TFIM, Heisenberg family) with a
  dense and a tenpy backend, sampling of the protocol parameters, dense simulator (collision,
  measure-and-reset, exact channel, density matrix per schedule with level and S^z-sector
  populations, averaged map, fixed point), exact single-qubit results of
  paper 1, reference quantities from ED and DMRG.
- Implemented and tested: the rate (cascade) model `rates.py`, check (j).
- Implemented and tested: the TEBD trajectory loop `protocol.run_trajectory` (collision model on
  merged sites and qubit sites without a meter, TEBD per collision, Born-rule measure-and-reset,
  optional given schedule, ground state of H_S embedded on the chain, diagnostics: entanglement, bond dimension, truncation
  error, meter excitation), checks (h) and (i).
- First results (dense, N <= 6): `code/simulations/01_single_qubit.ipynb` (the exact averaged map
  and its structure; one collision; cooling C and heating H per collision; stationary state,
  t_M-limited E ~ 0.21/t_M and gamma-limited E ~ 0.18 gamma; relaxation along random schedules),
  `code/simulations/02b_methods.ipynb` (the three exact methods and their results: N = 3
  stationary states from the averaged-map fixed point; N = 4 schedules: strong coupling gives
  mixed states, weak coupling cools with the gap transition last; N = 6 XXZ chain and 2 x 3
  lattice trajectories: staircases, at least three spin flips by S^z conservation), `code/simulations/02_many_body.ipynb` (the same
  questions with the reference procedure only: N = 3 relaxation and late-time energies, N = 4
  as in 02b, N = 4 XXZ cascade on the 2 x 2 plaquette with level and S^z-sector populations, computed
  in the notebook from a parameter cell (N <= 5); N = 3: E_S ~ 0.50/t_M and ~ 0.29 gamma; XXZ:
  sectors |S^z| = 2, 1, 0 fill one at a time; first step as in Eq. 31 with a flat window), and
  `code/simulations/01b_rate_model.ipynb` (the rate model: construction, and test against the
  exact results of notebooks 01, 02 and 02b).
- First MPS results (N <= 4): `code/simulations/03_tensor_networks.ipynb` (mixed states and their
  TN representations; TEBD on merged sites and its accuracy; MPS trajectories reproduce the
  single-qubit relaxation of notebook 01 and the N = 4 weak- and strong-coupling dynamics of
  notebook 02; one edge meter with qubit sites elsewhere cools the same chain to the same energy,
  about 3-5 times more slowly).
- Representations and checks before larger N (N <= 10 trajectories, ED to 12, DMRG to 40):
  `code/simulations/03b_representations_and_checks.ipynb` (N = 3: untruncated MPO exact, truncated
  MPO loses trace and positivity, purification exact only with K = 2^n, trajectories need R =
  3.5-14 times more runs; XYZ chain, gamma = 0.04 Delta_N, t_M = 30/J: TEBD = dense at N = 6, 8
  (infidelity grows as n^2, outcomes and energies agree); dt = 0.2/J fine for the windows of
  N <= 20; truncation lowers the energy (fake cooling), svd_min = 1e-8 cheaper than chi_max;
  eigenstate entanglement ~0.25 bit per site mid-spectrum, trajectories at N <= 12 stay among
  3-4 levels; DMRG = ED; N Delta_N drops at N = 40; degenerate level needs the level population;
  cooling limit ~0.011 J per site (rate model), so eps = Delta_N/10 unreachable from N ~ 10;
  t_eps first passage independent of eps below the gap, sigma/mu = 0.71 at N = 4 (M ~ 200);
  N = 10: 68-227 s per collision, ~1e4 core-hours per run with this recipe).
- Decided: published gamma values are not used as benchmarks (they may use another convention;
  earlier comparisons with published figures are on branch claude/zealous-meitner-jdf8mg); the
  reference implementation defines the protocol and is checked in the tests.
- Not yet written: production scripts for MPS trajectories at large N (size dependence of
  t_eps), next-nearest-neighbour models, 2D models beyond the dense square-lattice Heisenberg
  model (the 2 x 2 plaquette and the 2 x 3 lattice have bonds that are not nearest neighbours in
  the MPS order, so TEBD needs swap gates for them).
- Open questions: meter layout for the main study (every site or k edge meters); definition
  of "cooled" (energy or fidelity threshold; mean first-passage time or crossing of the mean
  energy; level population for degenerate levels; notebook 03b, Sections 2.5-2.6); scaling of
  gamma, t_M and the omega_M window with N (with gamma ~ Delta_N and fixed t_M the cooling limit
  is extensive and n_eps ~ N^3; a window of fixed width ~12 J is the first change to test);
  the gap of the XYZ chain at N >= 40 (possible quasi-degenerate doublet); entanglement of the
  transient at N >= 20; whether hardware noise (T1, T2, finite meter temperature) enters a
  feasibility study; gapless models.
