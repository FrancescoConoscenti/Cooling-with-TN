# Cooling with tensor networks: project overview

## Summary

Randomized meter-qubit cooling prepares the ground state of a quantum system without knowledge of its spectrum: every system qubit is coupled weakly, for a time $t_M$, to a fresh auxiliary ("meter") qubit prepared in its ground state, with a randomly drawn meter splitting $\omega_M > 0$ and a random coupling, and the meters are reset after each interaction [1, 2]. The source papers demonstrate the protocol with exact simulations of at most six system qubits. The question of this project is how the time needed to cool a many-body system to within $\varepsilon$ of its ground-state energy grows with the system size $N$, for $N = 20$–$100$ in one dimension and later on two-dimensional lattices, and which parameters control it: the coupling strength $\gamma$, the interaction time $t_M$, the distribution of $\omega_M$, frustration and the lattice geometry.

The approach is a matrix-product-state (MPS) simulation of stochastic trajectories in which each system qubit and its meter form one site of local dimension four, so that a nearest-neighbour chain remains a nearest-neighbour chain and time-evolving block decimation (TEBD) applies. The meter reset is unravelled into a projective measurement followed by a conditional flip, which keeps every trajectory a pure state.

Status: the package `cooling_tn` contains the merged site, the system Hamiltonians, the sampling of the protocol parameters, an exact dense simulator for validation, the exact single-qubit results of Ref. [1], and the reference quantities (ground-state energy, gap, spectral norm) from exact diagonalization and DMRG. The tests of known limits pass, and the dense simulator reproduces the reference implementation of the protocol (a Python port of the Mathematica notebook `Passive_cooling_stochastic_directions.nb`) to $10^{-12}$ with the same random numbers. The TEBD trajectory loop, which produces the actual tensor-network results, is not written yet. First results (single qubit, exact): the dense simulator reproduces the exact one-collision solution of Ref. [1] to $10^{-15}$ and the structure of its Fig. 2; the published curves of Fig. 2b correspond to half the stated coupling strength, and the reference implementation itself, run on a single qubit, gives this code's values, so the factor of two lies in the published figure (see [Results](#results)).

## Physics

### The protocol

The system Hamiltonian $H_S$ acts on $N$ qubits with Pauli operators $\sigma_a$; meter $j$ has Pauli operators $\tau_a$ and Hamiltonian $(\omega_{M,j}/2) \tau_{z,j}$ with $\omega_{M,j} > 0$, so that its ground state is $|\downarrow\rangle$. During one interaction ("collision") the total Hamiltonian is

$$
H_{\mathrm{tot}} = H_S + \sum_j \frac{\omega_{M,j}}{2} \tau_{z,j} + \sum_j H_{SM,j} ,
$$

where $H_{SM,j}$ couples meter $j$ to one system qubit. The two papers use different couplings. Ref. [1] (Eq. 24) couples every system qubit to its own meter through $H_{SM,j} = (\gamma/2) (\vec n \cdot \vec\sigma_j) \otimes \tau_{x,j}$, with one unit vector $\vec n$ drawn uniformly on the sphere at every collision and shared by all meters, as in the reference implementation of the protocol, [`Passive_cooling_stochastic_directions.py`](code/reference/Passive_cooling_stochastic_directions.py). The text of Ref. [1] (Sec. III A) can also be read as one direction per meter; to second order in $\gamma$ both readings give the same averaged map, because every term that involves two different meters contains $\langle\downarrow|\tau_x|\downarrow\rangle = 0$ (an argument made here, not in the papers). Ref. [2] (Eq. 2) couples $k$ meters to the last $k$ sites of the chain through $H_{SM,j} = \gamma \sum_a w_a \sigma_a \otimes \tau_{a,j}$ with fixed weights $w_a$. The coupling strength $\gamma$ therefore differs by a factor of two between the two papers; the code keeps the convention of each paper.

Starting from $\rho_S \otimes |\downarrow \cdots \downarrow\rangle\langle \downarrow \cdots \downarrow|$, one collision of duration $t_M$ followed by discarding the meters maps the system state to

$$
\mathcal{V}(\vec r) \rho_S = \mathrm{Tr}_M \left[ U(t_M) \left( \rho_S \otimes |\vec 0\rangle\langle \vec 0|_M \right) U^\dagger(t_M) \right], \qquad U(t_M) = e^{-i H_{\mathrm{tot}} t_M} ,
$$

where $\vec r$ collects the random parameters of that collision (Ref. [1], Eq. 2). The parameters are drawn independently at every collision, so the state averaged over realizations after $n$ collisions is $\bar{\mathcal{V}}^n \rho_S(0)$, with the averaged map $\bar{\mathcal{V}} = \int \mathrm{d}\vec r \ p(\vec r) \mathcal{V}(\vec r)$ (Eqs. 3–5). This is a collision model [3] in which both the meter splittings and the couplings are random.

### Why it cools

The mechanism identified in Ref. [1] (Secs. II C–E) is an effective rotating-wave approximation. A meter whose splitting is close to a Bohr frequency of the system exchanges an excitation with it resonantly; since the meter starts in its ground state, this exchange lowers the system energy, and the reset removes the energy and entropy. The competing counter-rotating process excites system and meter together; it is never resonant for $\omega_M > 0$ and is suppressed when the coupling is weak and the interaction long. The sign of $\omega_M$ sets the direction of energy flow: a distribution symmetric under $\omega_M \to -\omega_M$ would heat as much as it cools.

The price of not knowing the spectrum is a finite cooling limit set by the spectral resolution $\varepsilon_{\mathrm{res}} \sim \max(\gamma, 1/t_M)$. For a single qubit with a fixed $\sigma_x \tau_x$ coupling and a broad uniform distribution of $\omega_M$, Ref. [1] (Eq. 20) finds the stationary excess energy

$$
E_{S,\infty} \simeq \frac{\gamma}{\pi \mathcal{J}(\gamma t_M)}, \qquad \mathcal{J}(x) = \int_0^x J_0(u) \mathrm{d}u ,
$$

valid for $\gamma, 1/t_M \ll |\omega_S| \ll \omega_{M,\max}$; it tends to $1/(\pi t_M)$ for $\gamma t_M \ll 1$ and to $\gamma/\pi$ for $\gamma t_M \gg 1$. The cooling limit vanishes only as $\gamma \to 0$ and $t_M \to \infty$, where cooling also becomes slower: to second order in $\gamma$ the probability per collision of a transition $b \to a$ with Bohr frequency $\Omega_{ba} = E_b - E_a > 0$ is

$$
P_{a \leftarrow b} \simeq \frac{\pi}{2} \gamma^2 t_M \ p(\Omega_{ba}) \ \overline{|\langle a | A | b \rangle|^2}
$$

(Ref. [1], Eq. 31), where $p$ is the distribution of $\omega_M$ and the bar averages over the sampled coupling operators $A$. The cooling time is thus controlled by the weight of $p$ at the needed transition frequencies, by the matrix elements, by the slowest step of the cascade towards the ground state, and by the time an excitation needs to reach a meter (Ref. [1], Sec. IV B).

### The question: size dependence

For gapped chains the relevant transition energies stay finite as $N$ grows, and $\gamma$, $t_M$ need not be adjusted. If the relevant transition energies close as $\Delta \sim J/N^p$, cooling requires $t_M J \gg N^p$ and $\gamma/J \ll N^{-p}$ (Ref. [1], Sec. IV C). Ref. [1] (Fig. 6) finds no discernible growth of the cooling time with $N$ for an anisotropic Heisenberg chain up to $N = 6$, attributed to two competing effects: the ground state becomes more nonlocal, while the number of meters grows with $N$. Whether this persists at $N = 20$–$100$, for gapless or frustrated models and in two dimensions is open, and is what the tensor-network simulator is built to answer. The figure of merit is the cooling time $t_\varepsilon$, the first time at which the excess energy $\varepsilon(t) = (\langle H_S \rangle - E_0)/J$ falls below a threshold (e.g. $\varepsilon = 0.05$ as in Fig. 6 of Ref. [1]), averaged over trajectories. Low excess energy implies high ground-state fidelity once it is small compared with the gap, since $1 - \mathrm{Tr}(P_0 \rho) \le E_S(\rho)/\Delta_{\mathrm{sp}}$, with $P_0$ the projector on the ground-state manifold and $\Delta_{\mathrm{sp}}$ the gap above it (Ref. [1], Eq. 26).

### Models and conventions

Units: $\hbar = 1$, energies in units of $J$ (for a single qubit, of $\omega_S$). Hamiltonians are written with Pauli matrices and open boundary conditions, as in both papers: the Heisenberg family $H = \sum_i \sum_a J_a \sigma_{a,i} \sigma_{a,i+1}$ (Ref. [1], Eq. 22; XXZ for $J_a = (J, J, \lambda J)$, XY for $(J, \alpha J, 0)$) and the transverse-field Ising chain $H = g \sum_i \sigma_{z,i} - J \sum_i \sigma_{x,i} \sigma_{x,i+1}$ (Ref. [1], Eq. 27 at $J_{\mathrm{NNN}} = 0$; Ref. [2], Fig. 4). The Pauli normalization is fixed by a check against the gap $\Delta_{\mathrm{sp}} = 2.134 J$ quoted for the $N = 4$ chain with $J_a = (J, 1.2J, 0.7J)$ in Fig. 5 of Ref. [1]: exact diagonalization with Pauli matrices gives $2.1346 J$, with spin-1/2 operators it would give half. The initial state is all system spins up and all meters down. Further models (ANNNI, Majumdar–Ghosh, $J_1$–$J_2$, two-dimensional TFIM and Heisenberg) follow Eqs. 27–29 of Ref. [1].

## Methods

### Merged sites

System qubit $i$ and meter $i$ form one site with local basis $|s\rangle_{\mathrm{sys}} \otimes |m\rangle_{\mathrm{meter}}$ in the order $|\uparrow\uparrow\rangle, |\uparrow\downarrow\rangle, |\downarrow\uparrow\rangle, |\downarrow\downarrow\rangle$ (system first, so that every local operator is a Kronecker product $O_{\mathrm{sys}} \otimes O_{\mathrm{meter}}$). The meter splitting and the system–meter coupling then act on a single site: with the coupling written as $H_{SM} = \sum_{a,b} K_{ab} \sigma_a \otimes \tau_b$, the on-site meter Hamiltonian is

$$
h_i = \frac{\omega_{M,i}}{2} I \otimes \tau_z + \sum_{a,b} K^{(i)}_{ab} \sigma_a \otimes \tau_b ,
$$

with $I$ the identity, $K_{ax} = (\gamma/2) n_a$ for Ref. [1] and $K = \gamma \mathrm{diag}(w)$ for Ref. [2]. Bond terms involve only system operators, $(\sigma_a \otimes I)_i (\sigma_a \otimes I)_{i+1}$, so a nearest-neighbour $H_S$ gives a nearest-neighbour chain of dimension-4 sites. The alternative of interleaving system and meter qubits as separate sites would turn every bond of $H_S$ into a next-nearest-neighbour term. Sites without a meter (edge-meter layout of Ref. [2]) keep a frozen meter in $|\downarrow\rangle$.

### Trajectories

Each trajectory is a pure state. A collision is a real-time evolution with $H_{\mathrm{tot}}$ for $t_M$, followed by the reset of every meter, $\rho \mapsto \mathrm{Tr}_{\mathrm{meter}}[\rho] \otimes |\downarrow\rangle\langle\downarrow|$ (Ref. [2], Eq. 6). The reset has the two Kraus operators $I \otimes |\downarrow\rangle\langle\downarrow|$ and $I \otimes |\downarrow\rangle\langle\uparrow|$; applying one of them with its Born probability and renormalizing (measure $\tau_z$, flip the meter if the outcome is up) reproduces the reset channel exactly on average. This is the standard quantum-trajectory unravelling of a channel [4]. The reset is an on-site operation and does not increase the bond dimension; it returns all meters to a product state. Averaging over trajectories, with fresh random parameters at every collision, reproduces $\bar{\mathcal{V}}^n \rho_S(0)$ exactly; the only error of the average is statistical, of order $1/\sqrt{N_{\mathrm{traj}}}$. Ref. [1] (Sec. III C) reports error bars on the cooling time converged with fewer than 70 trajectories at $N \le 6$.

The evolution within a collision will use second-order TEBD [5, 6] with TeNPy [9]. Its errors are the Trotter error, of order $\mathrm{d}t^2$ per unit time, and the truncation error set by the maximal bond dimension $\chi_{\max}$ and the singular-value cutoff. Both must be converged: the excess energy should change by much less than its statistical error when $\mathrm{d}t$ is halved and $\chi_{\max}$ doubled. The bond dimension is expected to stay moderate because cooled states are close to ground states of gapped Hamiltonians and every reset disentangles the meters, but the entanglement generated during the transient is a risk (see [Open questions and further directions](#open-questions-and-further-directions)). A density-matrix representation (matrix product density operators [8] or a vectorized state with local dimension 16) would give $\bar{\mathcal{V}}$ directly, at a larger cost; it is kept only as a possible validation tool at small $N$.

### Validation and reference quantities

An exact dense simulator ([`exact.py`](code/cooling_tn/exact.py)) works on the same merged register for $N \le 6$ (pure states) or $N \le 3$ (propagators and density matrices). It implements one collision, the Born-rule reset and the exact reset channel, the system channel $\mathcal{V}(\vec r)$ defined above, the weighted average over sampled parameters and its fixed point. It also contains the exact single-qubit results of Ref. [1]: the transition probabilities of the $\sigma_x \tau_x$ coupling (Eqs. C37–C39), the stationary energy (Eqs. 17–18), the cooling limit of Eq. 20 and the transition probability of Eq. 31 quoted above. With the same random numbers, the dense evolution of one density matrix per random schedule reproduces the reference implementation to $10^{-12}$ (test (d) in [`test_limits.py`](code/cooling_tn/tests/test_limits.py#L295)). The future TEBD engine must reproduce single trajectories of the dense simulator with the same random draws, and its trajectory averages must reproduce the averaged map. The ground-state energy $E_0$, the gap $\Delta_{\mathrm{sp}}$ and the spectral norm $\lVert H_S \rVert = \max |E|$, which sets the width of the $\omega_M$ distribution in Ref. [1], come from exact diagonalization for small $N$ and from DMRG [7] at large $N$ (DMRG on $-H_S$ gives the top of the spectrum).

## Code map

An arrow $A \to B$ means that $B$ imports or calls $A$; arrows to or from the box stand for the package as a whole (TeNPy is used by `sites.py`, `models.py`, `reference.py` and `protocol.py`; notebook 01 imports `exact`, `models` and `sampling`, notebook 02 also `reference`, and it runs the reference implementation), and dotted arrows mark validation relations.

```mermaid
flowchart TD
    tenpy["TeNPy 1.1.1 (external)"]
    papers["Papers/: source papers 1 and 2"]

    subgraph pkg["package cooling_tn"]
        sites["sites.py: merged d=4 site, reset operators"]
        sampling["sampling.py: random omega_M and couplings"]
        models["models.py: Hamiltonians H_S, tenpy models"]
        exact["exact.py: dense simulator, exact qubit results"]
        reference["reference.py: E0, gap, norm (ED, DMRG)"]
        protocol["protocol.py: MPS trajectories (TEBD loop stub)"]
        sites --> models
        sites --> exact
        sites --> protocol
        models --> exact
        models --> reference
        models --> protocol
        sampling --> exact
        sampling --> protocol
        exact --> reference
        exact -. validation target .-> protocol
    end

    tests["tests/test_limits.py: checks (a)-(i)"]
    nb01["01_single_qubit_exact.ipynb: paper 1, Fig. 2"]
    nb02["02_reference_implementation.ipynb: check against the reference"]
    refimpl["code/reference/: reference implementation (Mathematica port)"]

    tenpy --> pkg
    pkg -->|"exact, models, sampling"| nb01
    pkg -->|"exact, models, reference, sampling"| nb02
    refimpl -->|"run as a script"| nb02
    tests -. checks .-> pkg
    refimpl -. reference values .-> tests
    papers -. reference values .-> tests
    papers -. published curves .-> nb01
    papers -. published curves .-> nb02
```

| Component | Role | Key functions and classes |
|---|---|---|
| [`sites.py`](code/cooling_tn/sites.py) | Merged system+meter site (d = 4): basis order, local operators, on-site meter Hamiltonian, reset Kraus operators | [`MergedSite`](code/cooling_tn/sites.py#L91), [`onsite_meter_hamiltonian`](code/cooling_tn/sites.py#L71), `RESET_KEEP`, `RESET_FLIP` |
| [`models.py`](code/cooling_tn/models.py) | System Hamiltonians as Pauli-term lists, turned into sparse matrices or TeNPy models on qubit or merged sites | [`SpinHamiltonian`](code/cooling_tn/models.py#L49), [`heisenberg_chain`](code/cooling_tn/models.py#L79), [`tfim_chain`](code/cooling_tn/models.py#L92), [`MergedChainModel`](code/cooling_tn/models.py#L129) |
| [`sampling.py`](code/cooling_tn/sampling.py) | Random parameters per reset: positive splittings; isotropic couplings with one direction shared by all meters (reference implementation) or one per meter; fixed couplings (paper 2); sphere quadrature; seeded generators | [`SamplingConfig`](code/cooling_tn/sampling.py#L96), [`draw_reset`](code/cooling_tn/sampling.py#L131), [`isotropic_quadrature`](code/cooling_tn/sampling.py#L59), [`trajectory_rngs`](code/cooling_tn/sampling.py#L147) |
| [`exact.py`](code/cooling_tn/exact.py) | Dense simulator on the merged register (N ≤ 6): collision, measure-and-reset, reset channel, density matrix per random schedule, averaged map and fixed point; exact single-qubit results of paper 1 | [`collision_hamiltonian`](code/cooling_tn/exact.py#L84), [`measure_and_reset_meters`](code/cooling_tn/exact.py#L214), [`channel_trajectory`](code/cooling_tn/exact.py#L314), [`averaged_system_channels`](code/cooling_tn/exact.py#L353), [`channel_fixed_point`](code/cooling_tn/exact.py#L375), [`qubit_steady_state_energies`](code/cooling_tn/exact.py#L404) |
| [`reference.py`](code/cooling_tn/reference.py) | Ground-state energy, gap and spectral norm from exact diagonalization and DMRG | [`ed_lowest_energies`](code/cooling_tn/reference.py#L32), [`ed_ground_space`](code/cooling_tn/reference.py#L63), [`dmrg_ground_state`](code/cooling_tn/reference.py#L90), [`dmrg_spectral_norm`](code/cooling_tn/reference.py#L129) |
| [`protocol.py`](code/cooling_tn/protocol.py) | MPS trajectory protocol: configuration and initial state; the TEBD loop is a documented stub | [`ProtocolConfig`](code/cooling_tn/protocol.py#L44), [`initial_state`](code/cooling_tn/protocol.py#L70), [`run_trajectory`](code/cooling_tn/protocol.py#L75) (stub) |
| [`tests/test_limits.py`](code/cooling_tn/tests/test_limits.py) | Checks (a)–(i) listed in `AGENTS.md`, including the comparison with the reference implementation (data in [`tests/data/`](code/cooling_tn/tests/data/reference_N3_seed1_mean.txt)); (h) and (i) are skipped until the TEBD loop exists | 29 passing tests, 4 skipped (TODO) |
| [`Passive_cooling_stochastic_directions.py`](code/reference/Passive_cooling_stochastic_directions.py) | Reference implementation of the protocol (Python port of the Mathematica notebook): N = 3 XYZ chain, one density matrix per random schedule | run with `--seed` and `--outdir` |
| [`01_single_qubit_exact.ipynb`](code/simulations/01_single_qubit_exact.ipynb) | Fig. 2 of paper 1 with the dense simulator: one-collision check, quadrature convergence, cuts, map, comparison with the published curves | Sections 1–5, each plot commented |
| [`02_reference_implementation.ipynb`](code/simulations/02_reference_implementation.ipynb) | Check against the reference implementation: same random numbers for N = 3, the reference code on one qubit, shared vs per-meter directions | Sections 1–3, each plot commented |

## How to run

The environment is pinned with pixi (`pixi.lock`, platforms linux-64 and osx-arm64). From the project root, `pixi install` creates it, `pixi run test` runs the tests of known limits, and `pixi run lab` opens JupyterLab on the notebooks in `code/simulations/`. There are no production scripts yet; each will get its own pixi task.

## Results

### Single qubit: Fig. 2 of Ref. [1] (notebook 01)

The first notebook, [`01_single_qubit_exact.ipynb`](code/simulations/01_single_qubit_exact.ipynb), validates the dense simulator on the single qubit of Ref. [1] (Sec. II B), $H_S = (\omega_S/2) \sigma_z$, and reproduces Fig. 2 of that paper. The computation is deterministic and its results, including the plots, are stored in the notebook outputs, without a data folder. It is produced, in about 12 minutes on one core, by

```bash
pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/01_single_qubit_exact.ipynb
```

For a fixed $\sigma_x \tau_x$ coupling, the probabilities to cool and to heat in one collision agree with the exact expressions of Ref. [1] (Eqs. C37–C39) to $10^{-15}$ for $0 < \omega_M \le 3 \omega_S$. This checks the collision Hamiltonian, the propagator, the Kraus construction and the basis order.

The stationary excess energy $E_S(\rho_\infty)$ for isotropic coupling directions and $\omega_M$ uniform on $[0.1, 3] \omega_S$ is computed as the fixed point of the exact averaged map, with a deterministic quadrature over $\omega_M$ and directions (refinement changes the energies by less than 0.3%). It has the structure of Fig. 2 of Ref. [1]: the cooling limit is set by the larger of $\gamma$ and $1/t_M$, with $E_S \approx 0.21/t_M$ (units $\omega_S = 1$) in the $t_M$-limited regime and $E_S \approx 0.18 \gamma$ in the $\gamma$-limited regime, separated by a minimum near $\gamma t_M \approx 2.4$ and damped oscillations, and there is no cooling for $\gamma \gtrsim \omega_S$. Both coefficients follow from the weak-coupling analysis of App. C 6 of Ref. [1] once the finite window of $\omega_M$ is taken into account: the heating tail is reduced by $\omega_S/(\omega_S + \omega_{\min}) - \omega_S/(\omega_S + \omega_{\max}) = 0.659$, which gives $0.659/\pi = 0.210$ and, with Eq. C84, $0.659 \cdot 8/(3\pi^2) = 0.178$. This window correction is derived here and is not stated in the paper.

The orange curves of Fig. 2b were digitized from the PDF and compared point by point. The $t_M$-limited plateaus agree within 3% ($1.90 \times 10^{-2}$, $2.15 \times 10^{-3}$, $5.46 \times 10^{-4}$ published against $1.90 \times 10^{-2}$, $2.11 \times 10^{-3}$, $5.31 \times 10^{-4}$ computed for $t_M \omega_S = 10, 100, 400$). Where $\gamma$ matters, the computed energies are larger than the published ones by factors up to four. With $\gamma \to \gamma/2$ the published points are reproduced to about 10%, except two points on steep parts of the curves (deviations of 30–50%), where the digitization is least reliable. The next subsection shows that the reference implementation gives this computation's values, not the published ones.

### Check against the reference implementation (notebook 02)

[`02_reference_implementation.ipynb`](code/simulations/02_reference_implementation.ipynb) compares this code with the reference implementation of the protocol, [`Passive_cooling_stochastic_directions.py`](code/reference/Passive_cooling_stochastic_directions.py). It runs in about 4 minutes:

```bash
pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/02_reference_implementation.ipynb
```

For the reference parameters (open XYZ chain $N = 3$ with $J_a = (1, 1.2, 0.7)$, one meter per site, $\gamma = 0.08$, $\omega_M$ uniform on $[0, 10]$, $t_M = 30$, 400 collisions, mean over 10 random schedules, seed 1), the dense simulator fed with the same random numbers reproduces the reference mean energy at all 401 times to $1.7 \times 10^{-12}$ J, for energies between 5.3 and 0.03 J. The coupling normalization, the splittings, the reset, the initial state and the energy are therefore the same in both codes. The one protocol difference was that the reference draws a single coupling direction per collision for all meters, whereas this code drew one per meter; `sampling` now provides both, and the shared direction is used from now on.

The reference code, changed only to a single qubit ($H_S = (\omega_S/2)\sigma_z$, one meter, $\omega_M$ uniform on $[0.1, 3]\omega_S$), gives stationary energies that agree with the exact values of notebook 01 at four points of Fig. 2b, with ratios between 0.993 and 1.003 and statistical errors of 0.5–4%. At the three points where the published curve lies 2.5 to 4.1 times lower, the reference code lies 2.5 to 4.1 times higher than the published value, exactly as this code does. The factor of two is therefore not in this code.

Monte Carlo estimates of the averaged one-collision map for $N = 3$ give the same stationary excess energy for a shared direction and for one direction per meter (differences of $-0.1\% \pm 0.6\%$ at $\gamma = 0.08$ and $+0.2\% \pm 0.5\%$ at $\gamma = 0.5$). The relaxation rates per collision differ by $6 \pm 3\%$ and $3 \pm 2\%$, which is not significant at this precision. This is consistent with the second-order argument given under [The protocol](#the-protocol).

No tensor-network results exist yet.

## Uncertainties and decisions

The following points were decided without being certain, or could not be verified; each lists the alternatives and the reason for the choice. Resolved items are marked as such.

- **Local basis order.** The merged site uses the Kronecker order $|\uparrow\uparrow\rangle, |\uparrow\downarrow\rangle, |\downarrow\uparrow\rangle, |\downarrow\downarrow\rangle$ (system first, up first, as TeNPy's spin-1/2 site). An ordering that groups the exchange-block states was considered and not used: no conserved charge is used (the random coupling directions break all symmetries), so no ordering offers an advantage, and the Kronecker order makes every local operator a plain `np.kron`. The order is fixed in one place ([`sites.py`](code/cooling_tn/sites.py)) and tested against the dense simulator.
- **Tensor-network library.** TeNPy was chosen over ITensors.jl and quimb: it is Python, has TEBD, TDVP and DMRG, and is already used in the group's tooling. quimb would be easier for PEPS if two-dimensional lattices beyond a snake-ordered MPS become necessary. TeNPy has no built-in channels or trajectories, so the reset is implemented on top of it with local operators (`ResetKeep`, `ResetFlip`) and must be validated against [`exact.py`](code/cooling_tn/exact.py).
- **Coupling convention.** The coupling is stored as a $3 \times 3$ matrix $K$ with $H_{SM} = \sum_{a,b} K_{ab} \sigma_a \otimes \tau_b$, which covers both papers. The parameter $\gamma$ keeps the meaning of each paper, so $\gamma$ of Ref. [1] equals twice $\gamma$ of Ref. [2] for the same coupling energy. Unifying the conventions would remove this trap but break the direct comparison with the published parameter values.
- **Environment.** The lock file covers linux-64 (cloud sessions, cluster) and osx-arm64; the operating system of the laptop used for this project is not known. pixi resolved Python 3.15, released days before the setup; no incompatibility was seen (all tests pass), but pinning an older minor version is an option if a package lags behind.
- **DMRG starting state.** DMRG without conserved charges starts from a product state with every spin along a generic direction ($\theta = 1$, $\phi = 0.7$), because a basis state such as all-up is an eigenstate of the XXZ chain and DMRG would stay in its symmetry sector. DMRG agrees with exact diagonalization for the tested models; models with a (quasi-)degenerate ground-state manifold need care when the first excited state is computed with an orthogonality constraint.
- **Test tolerances for asymptotic formulas.** The cooling limit of Eq. 20 of Ref. [1] is checked to 3% and the transition probability of Eq. 31 to 1%, with exact quadratures as reference. The tolerances follow the corrections stated in App. C 6 of Ref. [1] (relative corrections of order $\max(\omega_S, \gamma, 1/t_M)/\omega_{M,\max}$ and $1/(\omega_S t_M)$); the measured deviations were 1–2% and 0.4%.
- **Reproduction of Fig. 2 of Ref. [1].** The cut values ($\gamma/\omega_S \approx 0.5, 0.01, 0.002$ in panel a; $t_M \omega_S = 10, 100, 400$ in panel b) were read off Fig. 2c. A closer reading places the dashed cut of panel (a) at $\gamma \approx 0.02 \omega_S$ rather than the $0.01 \omega_S$ used; this changes nothing in the comparison, which is done point by point in panel (b). The average over directions uses Gauss–Legendre nodes in $\cos\theta$, and their number grows with $\gamma t_M$ (capped at 128, or 64 for the map) because Rabi oscillations make the integrand oscillate in $\theta$. Refinement changes the energies by less than 0.3%.
- **Resolved for this code: a factor of two in $\gamma$ in Fig. 2 of Ref. [1].** The published curves of Fig. 2b agree with this computation only after $\gamma \to \gamma/2$, while the $\gamma$-independent plateaus agree without any change. Resolved by notebook 02: the reference implementation, run on a single qubit, gives this code's stationary energies (ratios 0.993–1.003) and not the published ones (2.5–4.1 times larger where $\gamma$ matters). This code follows Eq. 7 of Ref. [1], $H_{SM} = (\gamma/2) \sigma(\theta, \phi) \otimes \tau_x$, like the reference implementation, and reproduces the exact results the paper derives with it (Eqs. C37–C39 and 20). The factor is therefore in the published figure: its curves correspond to a coupling $(\gamma/4) \sigma(\theta, \phi) \otimes \tau_x$ in this convention, for example through a different definition of $\gamma$ on the axis or spin-1/2 operators in the code that produced it. Which of these applies is a question for the authors. For this project, $\gamma$ is defined by the reference implementation, and many-body results are compared with the reference implementation rather than with Figs. 4–7 of Ref. [1], whose convention is not known. Separately, the black "estimate" curves of Fig. 2 lie a factor of about 5 below Eq. 10 as printed; the notebook plots Eq. 10 as printed.
- **Resolved: one coupling direction per collision, shared by all meters.** Eq. 24 of Ref. [1] writes the couplings $A_i(\theta, \phi)$ with common angles, while the text of Sec. III A calls the $A_i$ "independently and identically distributed". The reference implementation draws one direction per collision for all meters, and this code now does the same (`isotropic_shared`); the other reading stays available as `isotropic_independent`. For $N = 3$ the two give the same stationary energy within 0.6% and relaxation rates within a few percent (notebook 02); differences in the fluctuations between trajectories were not examined.
- **References.** The arXiv number of Ref. [1] (2506.11964) is taken from the project notes and could not be checked (arXiv was not reachable from the setup environment); the PDF in `Papers/` does not state it. Ref. [2] is cited from the local PDF (dated November 9, 2026), without a published reference.
- **Protocol configuration.** [`ProtocolConfig`](code/cooling_tn/protocol.py#L44) lists the parameters of a run as far as they are known now; observables, the threshold $\varepsilon$ and output options will be added with the TEBD loop.

## Open questions and further directions

Which convention produced the published Fig. 2 of Ref. [1] remains a question for the authors (see [Uncertainties and decisions](#uncertainties-and-decisions)); this code agrees with the reference implementation. The next step is the TEBD trajectory loop, validated against the dense simulator (single trajectories for $N \le 6$, averages for $N \le 4$) and against Fig. 5 of Ref. [1] and Fig. 4b of Ref. [2], followed by production scripts for the size dependence of $t_\varepsilon$. Open questions for the main study: which meter layout to use (one meter per site as in Ref. [1], or $k$ meters at the edge as in Ref. [2], where excitations must travel to the meters); whether "cooled" is defined by an energy threshold $\varepsilon$ or by a fidelity threshold; whether hardware noise (finite $T_1$, $T_2$, imperfect meter preparation, which Ref. [1], App. C 5, shows adds a finite cooling limit) enters a feasibility study; how much entanglement the transient creates, which could limit $\chi_{\max}$ before cooling sets in; and how $\gamma$ and $t_M$ must scale with $N$ for gapless models, where the relevant transition energies close.

## References

1. J. Langbehn, G. Mouloudakis, E. C. King, R. Menu, I. Gornyi, G. Morigi, Y. Gefen, and C. P. Koch, "Universal cooling of quantum systems via randomized measurements", arXiv:2506.11964 (local file [`Papers/Proof_of_principle__Measurement_induced_cooling_of_a_Qubit-7.pdf`](Papers/Proof_of_principle__Measurement_induced_cooling_of_a_Qubit-7.pdf)).
2. G. Mouloudakis, J. Langbehn, S. Campbell, Y. Gefen, I. Gornyi, and C. P. Koch, "Cooling to the Answer: Benchmarking Dissipative Ground State Preparation Against Quantum Annealing and Quantum Imaginary Time Evolution" (local file [`Papers/Stochastic_cooling_dynamics__Static___Time_dependent_Hamiltonians-12.pdf`](Papers/Stochastic_cooling_dynamics__Static___Time_dependent_Hamiltonians-12.pdf)).
3. F. Ciccarello, S. Lorenzo, V. Giovannetti, and G. M. Palma, "Quantum collision models: open system dynamics from repeated interactions", Phys. Rep. **954**, 1 (2022).
4. A. J. Daley, "Quantum trajectories and open many-body quantum systems", Adv. Phys. **63**, 77 (2014).
5. G. Vidal, "Efficient simulation of one-dimensional quantum many-body systems", Phys. Rev. Lett. **93**, 040502 (2004).
6. S. Paeckel, T. Köhler, A. Swoboda, S. R. Manmana, U. Schollwöck, and C. Hubig, "Time-evolution methods for matrix-product states", Ann. Phys. **411**, 167998 (2019).
7. U. Schollwöck, "The density-matrix renormalization group in the age of matrix product states", Ann. Phys. **326**, 96 (2011).
8. F. Verstraete, J. J. García-Ripoll, and J. I. Cirac, "Matrix product density operators: simulation of finite-temperature and dissipative systems", Phys. Rev. Lett. **93**, 207204 (2004).
9. J. Hauschild and F. Pollmann, "Efficient numerical simulations with Tensor Networks: Tensor Network Python (TeNPy)", SciPost Phys. Lect. Notes **5** (2018).
