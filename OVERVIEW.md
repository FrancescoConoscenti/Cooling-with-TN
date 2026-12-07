# Cooling with tensor networks: project overview

## Summary

Randomized meter-qubit cooling prepares the ground state of a quantum system without knowledge of its spectrum: every system qubit is coupled weakly, for a time $t_M$, to a fresh auxiliary ("meter") qubit prepared in its ground state, with a randomly drawn meter splitting $\omega_M > 0$ and a random coupling, and the meters are reset after each interaction [1, 2]. The source papers demonstrate the protocol with exact simulations of at most six system qubits. The question of this project is how the time needed to cool a many-body system to within $\varepsilon$ of its ground-state energy grows with the system size $N$, for $N = 20$–$100$ in one dimension and later on two-dimensional lattices, and which parameters control it: the coupling strength $\gamma$, the interaction time $t_M$, the distribution of $\omega_M$, frustration and the lattice geometry.

The approach is a matrix-product-state (MPS) simulation of stochastic trajectories in which each system qubit and its meter form one site of local dimension four, so that a nearest-neighbour chain remains a nearest-neighbour chain and time-evolving block decimation (TEBD) applies. The meter reset is unravelled into a projective measurement followed by a conditional flip, which keeps every trajectory a pure state.

Status: the package `cooling_tn` contains the merged site, the system Hamiltonians, the sampling of the protocol parameters, an exact dense simulator, a rate (cascade) model of the protocol, and the reference quantities (ground-state energy, gap, spectral norm) from exact diagonalization and DMRG. The tests of known limits pass. The dense simulator reproduces the reference implementation of the protocol (a Python port of the Mathematica notebook `Passive_cooling_stochastic_directions.nb`) to $10^{-12}$ with the same random numbers; this is checked in the tests, and the notebooks report only results of `cooling_tn`. The values of $\gamma$ quoted in the papers are not used as benchmarks, since they may be reported in another convention. The TEBD trajectory loop, which produces the actual tensor-network results, is not written yet.

First results (exact, $N \le 6$):

- **Notebook 01, one qubit.** The averaged map reduces exactly to a two-state Markov chain with a cooling probability $C$ and a heating probability $H$ per collision. $C$ is a resonance, growing as $\gamma^2 t_M$ and saturating as $\gamma$; $H$ is an off-resonant leak of order $\gamma^2$. This gives the two regimes of the cooling limit and the relaxation rate $C + H$.
- **Notebooks 02 and 02b, many body.** Notebook 02b presents the three exact methods (fixed point of the averaged map, one density matrix per schedule, pure-state trajectories) and their results; notebook 02 repeats the study with the procedure of the reference implementation only, for $N = 3$ and 4, computing all its data itself. For $N = 3$ it shows the two cooling limits separately: $E_S \approx 0.50J/(t_M J)$ at $\gamma = 0.03J$ and $E_S \approx 0.29\gamma$ at $t_M = 63/J$. For the XXZ model on the $2\times2$ plaquette the population passes through the $S^z_{\mathrm{tot}}$ sectors one at a time, and the first step leaves the all-up level with the probability predicted by Eq. 31 of Ref. [1] ($0.03$ per collision), landing with equal probability on every one-magnon state. Cooling is a staircase through the energy levels: the first steps are fixed by the selection rule of single-site operators and by the window of $\omega_M$; conservation of $S^z_{\mathrm{tot}}$ sets the minimal number of steps; the gap transition is the last and slowest step. At strong coupling the system ends in a mixed state close to infinite temperature.
- **Notebook 03, rate model.** A Markov chain on the energy levels, with transition probabilities computed from the spectrum, the matrix elements and the window, reproduces these results at weak coupling. It fails, as cooling itself does, when $\gamma$ reaches the level spacings.

See [Results](#results).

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

Units: $\hbar = 1$, energies in units of $J$ (for a single qubit, of $\omega_S$). Hamiltonians are written with Pauli matrices and open boundary conditions, as in both papers: the Heisenberg family $H = \sum_i \sum_a J_a \sigma_{a,i} \sigma_{a,i+1}$ (Ref. [1], Eq. 22; XXZ for $J_a = (J, J, \lambda J)$, XY for $(J, \alpha J, 0)$) and the transverse-field Ising chain $H = g \sum_i \sigma_{z,i} - J \sum_i \sigma_{x,i} \sigma_{x,i+1}$ (Ref. [1], Eq. 27 at $J_{\mathrm{NNN}} = 0$; Ref. [2], Fig. 4). The Pauli normalization is fixed by a check against the gap $\Delta_{\mathrm{sp}} = 2.134 J$ quoted for the $N = 4$ chain with $J_a = (J, 1.2J, 0.7J)$ in Fig. 5 of Ref. [1]: exact diagonalization with Pauli matrices gives $2.1346 J$, with spin-1/2 operators it would give half. The initial state is all system spins up and all meters down. The coupling strength $\gamma$ is defined as in the reference implementation, $H_{SM} = (\gamma/2)(\vec n\cdot\vec\sigma)\otimes\tau_x$. The values of $\gamma$ quoted in the figures of Ref. [1] are used as parameters but not as benchmarks, since they may be reported in another convention (see [Uncertainties and decisions](#uncertainties-and-decisions)). The window of $\omega_M$ is chosen for each system so that it contains the Bohr frequencies of a path of transitions from the initial state to the ground state (see [Uncertainties and decisions](#uncertainties-and-decisions)). Further models (ANNNI, Majumdar–Ghosh, $J_1$–$J_2$, two-dimensional TFIM and Heisenberg) follow Eqs. 27–29 of Ref. [1].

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

An exact dense simulator ([`exact.py`](code/cooling_tn/exact.py)) works on the same merged register for $N \le 6$ (pure states) or $N \le 3$ (propagators and density matrices). It implements one collision, the Born-rule reset and the exact reset channel, the system channel $\mathcal{V}(\vec r)$ defined above, the weighted average over sampled parameters and its fixed point. It also contains the exact single-qubit results of Ref. [1]: the transition probabilities of the $\sigma_x \tau_x$ coupling (Eqs. C37–C39), the stationary energy (Eqs. 17–18), the cooling limit of Eq. 20 and the transition probability of Eq. 31 quoted above. With the same random numbers, the dense evolution of one density matrix per random schedule reproduces the reference implementation to $10^{-12}$ (test (d) in [`test_limits.py`](code/cooling_tn/tests/test_limits.py#L295)). The future TEBD engine must reproduce single trajectories of the dense simulator with the same random draws, and its trajectory averages must reproduce the averaged map. The ground-state energy $E_0$, the gap $\Delta_{\mathrm{sp}}$ and the extremes of the spectrum, which guide the choice of the $\omega_M$ window, come from exact diagonalization for small $N$ and from DMRG [7] at large $N$ (DMRG on $-H_S$ gives the top of the spectrum).

### The exact averaged map

One collision with fixed parameters $r$ (splittings and direction) acts on the system as the channel $\mathcal V_r(\rho) = \sum_m K_m \rho K_m^\dagger$, with Kraus operators $K_m = \langle m|_M U_r |\vec 0\rangle_M$ for the final meter configurations $m$; $K_m$ with excited meters is the part of the evolution in which those meters have absorbed energy. Because the parameters of successive collisions are independent and the maps are linear, the average over the draws of the state after $n$ collisions is $\bar{\mathcal V}^n(\rho_0)$, so the averaged map $\bar{\mathcal V}$ and its fixed point contain all average dynamics. Writing $\rho$ as a vector, $\mathcal V_r$ is the matrix $\sum_m K_m \otimes K_m^*$, computed here from the exact propagator of system and meters, without expansion in $\gamma$ or $1/t_M$. The integral over $r$ is a quadrature: for one qubit, midpoint nodes in $\omega_M$ resolving the oscillation period $2\pi/t_M$, Gauss–Legendre nodes in $\cos\theta$ growing with $\gamma t_M$, and three equally spaced values of $\phi$, with which the populations and coherences decouple exactly (check (e)). The populations of the qubit evolve independently of its coherences: for $XX$ coupling because $H_{\mathrm{tot}}$ splits into an exchange block (cooling) and a pair block (heating), for isotropic directions because the term converting coherence into population is odd under $\vec n_\perp \to -\vec n_\perp$ and cancels in the average (Ref. [1], App. C 1–2 and 7). Its averaged map therefore acts on the populations as the Markov matrix with entries $1 - C$, $H$, $C$, $1 - H$, and $E_S(\rho_\infty) = \omega_S H/(C + H)$ (Ref. [1], Eqs. 17–18). For $N = 3$ the parameters are five-dimensional and the integral is a quasi-Monte Carlo average (next subsection).

### Many-body dynamics at small N: averaged maps, schedules and trajectories

Three dense methods are used for $N \le 6$. Stationary states are fixed points of the averaged map $\bar{\mathcal V}$, estimated as an equal-weight average of exact one-collision maps over $2^{13}$ scrambled Sobol (quasi-Monte Carlo) points of the reset parameters (three splittings and one direction for $N = 3$). Every one-dimensional projection of a Sobol set is evenly stratified, so narrow resonances in a splitting are hit a deterministic number of times; plain Monte Carlo would need far more samples at long $t_M$. Scramblings agree to better than 0.1% when $\gamma t_M \ll 1$, and within 1–6% at the hardest points ($\gamma \le 0.01J$, $t_M \approx 10^3/J$), where the resonances have width $\sim\gamma$. One eigendecomposition per sample serves all interaction times. Time series along random schedules ($N = 4$) propagate one density matrix per schedule, as the reference implementation does. For $N = 6$ the register has $4^6 = 4096$ states. One density matrix per schedule would cost tens of seconds per collision, so pure-state trajectories with Born-rule resets are used instead (1.3–1.8 s per collision with sparse propagation). Their average equals the average over schedules, but their spread between realizations is larger. These runs are made by the results script [`many_body_trajectories.py`](code/results/many_body_trajectories.py) from configuration files, with outputs in `data/<run_name>/`. Notebook 02b states the three methods precisely and gives their results. Notebook 02 uses only the second one, the procedure of the reference implementation ([`schedule_states`](code/cooling_tn/exact.py#L494)), for $N = 3$, 4 and 5. A collision costs about 1 ms at $N = 3$, 1–3 s at $N = 5$ and 90 s at $N = 6$ on one core (measured), so $N = 5$ is the largest size for it. The $N = 5$ runs are made by [`many_body_schedules.py`](code/results/many_body_schedules.py), which also stores the populations of the energy levels and of the $S^z_{\mathrm{tot}}$ sectors after every collision ([`level_populations`](code/cooling_tn/exact.py#L571), [`sz_sector_populations`](code/cooling_tn/exact.py#L587)).

### Rate (cascade) model

The random splittings and directions, together with the free evolution under $H_S$, dephase the coherences between eigenstates of different energy. The averaged dynamics then reduces to the populations $p_A$ of the energy levels $A$ of $H_S$, which change by a Markov step at every collision (secular approximation). The probability per collision of a transition from level $B$ to level $A$ follows from the single-qubit theory of Ref. [1] (App. C 6), applied to each transition. This generalization is made here and is not in the papers ([`rates.py`](code/cooling_tn/rates.py)).

For meter $i$ and direction $\vec n$, the operator $P_A (\vec n\cdot\vec\sigma_i) P_B$, with $P_A$ the projector on level $A$, has singular values $s_k$; each defines a two-level problem with Rabi frequency $\Omega_R = \gamma s_k$. A downward transition, with Bohr frequency $\Omega = E_B - E_A > 0$, is driven by the rotating part of the coupling when $\omega_M \approx \Omega$. Integrating the Rabi probability over a flat density $p$ of $\omega_M$ gives

$$
P_{A \leftarrow B} = p \ \frac{\pi}{2} \Omega_R \ \mathcal{J}(\Omega_R t_M), \qquad \mathcal{J}(x) = \int_0^x J_0(u) \mathrm{d}u .
$$

This is Eq. 31 of Ref. [1] for $\Omega_R t_M \ll 1$, and it saturates at $p \pi \Omega_R/2$ for $\Omega_R t_M \gg 1$. The part of the line outside the window is removed at second order. An upward transition, with $\Omega = E_A - E_B > 0$, needs the counter-rotating part of the coupling, which excites system and meter together, off resonance by $\Omega + \omega_M$. At second order in $\gamma$, and exactly in $t_M$,

$$
P_{A \leftarrow B} = p \ \Omega_R^2 \int \frac{\sin^2((\Omega + \omega) t_M / 2)}{(\Omega + \omega)^2} \mathrm{d}\omega ,
$$

with the integral over the window. The probabilities are averaged over isotropic directions and summed over meters. To this order every meter is an independent channel, so shared and independent directions give the same rates. For a degenerate level $B$ they are also averaged over the states of the level.

The approximations are weak coupling (escape probabilities per collision well below one), resolved transitions ($\max(\gamma, 1/t_M)$ below the spacing of the Bohr frequencies leaving a level) and dephased coherences. The model is tested against exact results in check (j) and in notebook 03:

- the qubit: within 4% of the exact stationary energy for $\gamma \le 0.1\omega_S$ at all $t_M$;
- the $N = 3$ chain: within 5% for $\gamma \le 0.1J$;
- the $N = 4$ cascade: within statistical errors.

It fails, as expected, when $\gamma$ approaches the level spacings.

## Code map

An arrow $A \to B$ means that $B$ imports or calls $A$; arrows to or from the box stand for the package as a whole. TeNPy is used by `sites.py`, `models.py`, `reference.py` and `protocol.py`. Notebooks 01, 02 and 02b import `exact`, `models` and `sampling`, notebook 03 also `rates`, and the two results scripts import `exact`, `models` and `sampling` (the schedules script also reuses the model construction of the trajectories script). Dotted arrows mark validation relations.

```mermaid
flowchart TD
    tenpy["TeNPy 1.1.1 (external)"]
    papers["Papers/: source papers 1 and 2"]

    subgraph pkg["package cooling_tn"]
        sites["sites.py: merged d=4 site, reset operators"]
        sampling["sampling.py: random omega_M and couplings"]
        models["models.py: Hamiltonians H_S, tenpy models"]
        exact["exact.py: dense simulator, exact qubit results"]
        rates["rates.py: rate (cascade) model"]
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
        exact --> rates
        sampling --> rates
        exact -. validation target .-> protocol
    end

    tests["tests/test_limits.py: checks (a)-(j)"]
    nb01["01_single_qubit.ipynb: one qubit, exact averaged map"]
    nb02["02_many_body.ipynb: reference procedure, N = 3, 4"]
    nb02b["02b_methods.ipynb: three exact methods, N = 3, 4, 6"]
    nb03["01b_rate_model.ipynb: rate model against exact results"]
    refimpl["code/reference/: reference implementation (Mathematica port)"]
    script["results/many_body_trajectories.py: N = 6 trajectories"]
    script2["results/many_body_schedules.py: N ≤ 5 density matrices (optional)"]
    configs["results/configs/*.yml"]
    data[("data/fig7*: energies.csv, params.json, log")]
    data5[("data/xxz5*: energies.csv, populations.npz, params.json, log")]

    tenpy --> pkg
    pkg -->|"exact, models, sampling"| nb01
    pkg -->|"exact, models, sampling"| nb02
    pkg -->|"exact, models, sampling"| nb02b
    pkg -->|"exact, models, rates, sampling"| nb03
    pkg -->|"exact, models, sampling"| script
    pkg -->|"exact, sampling"| script2
    script -->|"build_hamiltonian"| script2
    configs --> script
    configs --> script2
    script -->|writes| data
    script2 -->|writes| data5
    data -->|"read by"| nb02b
    data -->|"read by"| nb03
    data5 -->|"read by"| nb02
    tests -. checks .-> pkg
    refimpl -. reference values .-> tests
    papers -. reference values .-> tests
```

| Component | Role | Key functions and classes |
|---|---|---|
| [`sites.py`](code/cooling_tn/sites.py) | Merged system+meter site (d = 4): basis order, local operators, on-site meter Hamiltonian, reset Kraus operators | [`MergedSite`](code/cooling_tn/sites.py#L91), [`onsite_meter_hamiltonian`](code/cooling_tn/sites.py#L71), `RESET_KEEP`, `RESET_FLIP` |
| [`models.py`](code/cooling_tn/models.py) | System Hamiltonians as Pauli-term lists (chains and square lattices), turned into sparse matrices or TeNPy models on qubit or merged sites | [`SpinHamiltonian`](code/cooling_tn/models.py#L49), [`heisenberg_chain`](code/cooling_tn/models.py#L79), [`square_lattice_bonds`](code/cooling_tn/models.py#L92), [`heisenberg_lattice`](code/cooling_tn/models.py#L110), [`MergedChainModel`](code/cooling_tn/models.py#L163) |
| [`sampling.py`](code/cooling_tn/sampling.py) | Random parameters per reset: positive splittings; isotropic couplings with one direction shared by all meters (reference implementation) or one per meter; fixed couplings (paper 2); sphere quadrature; seeded generators; quasi-Monte Carlo (Sobol) samples | [`SamplingConfig`](code/cooling_tn/sampling.py#L98), [`draw_reset`](code/cooling_tn/sampling.py#L133), [`reset_parameters_from_unit`](code/cooling_tn/sampling.py#L168), [`sobol_unit_samples`](code/cooling_tn/sampling.py#L199) |
| [`exact.py`](code/cooling_tn/exact.py) | Dense simulator on the merged register (N ≤ 6): collision, measure-and-reset, reset channel, density matrix per schedule (the reference procedure) with the populations of the energy levels and of the S^z sectors, pure-state trajectories, averaged map from samples and its fixed point; exact single-qubit results of paper 1 | [`collision_hamiltonian`](code/cooling_tn/exact.py#L105), [`channel_trajectory`](code/cooling_tn/exact.py#L335), [`stationary_excess_energies`](code/cooling_tn/exact.py#L444), [`schedule_states`](code/cooling_tn/exact.py#L494), [`schedule_observables`](code/cooling_tn/exact.py#L545), [`level_populations`](code/cooling_tn/exact.py#L571), [`pure_trajectory_energies`](code/cooling_tn/exact.py#L603), [`qubit_steady_state_energies`](code/cooling_tn/exact.py#L688) |
| [`rates.py`](code/cooling_tn/rates.py) | Rate (cascade) model: probabilities per collision of the transitions between energy levels (resonant cooling with Rabi saturation, counter-rotating heating), their Markov chain and stationary state | [`RateModel`](code/cooling_tn/rates.py#L51), [`transition_rates`](code/cooling_tn/rates.py#L161), [`rates_from_eigensystem`](code/cooling_tn/rates.py#L113), [`evolve_populations`](code/cooling_tn/rates.py#L185), [`stationary_populations`](code/cooling_tn/rates.py#L197) |
| [`reference.py`](code/cooling_tn/reference.py) | Ground-state energy, gap and spectral norm from exact diagonalization and DMRG | [`ed_lowest_energies`](code/cooling_tn/reference.py#L32), [`ed_ground_space`](code/cooling_tn/reference.py#L63), [`dmrg_ground_state`](code/cooling_tn/reference.py#L90), [`dmrg_spectral_norm`](code/cooling_tn/reference.py#L129) |
| [`protocol.py`](code/cooling_tn/protocol.py) | MPS trajectory protocol: configuration and initial state; the TEBD loop is a documented stub | [`ProtocolConfig`](code/cooling_tn/protocol.py#L44), [`initial_state`](code/cooling_tn/protocol.py#L70), [`run_trajectory`](code/cooling_tn/protocol.py#L75) (stub) |
| [`tests/test_limits.py`](code/cooling_tn/tests/test_limits.py) | Checks (a)–(j) listed in `AGENTS.md`, including the comparison with the reference implementation (data in [`tests/data/`](code/cooling_tn/tests/data/reference_N3_seed1_mean.txt)) and the rate model; (h) and (i) are skipped until the TEBD loop exists; [`check_eq31_plaquette.py`](code/cooling_tn/tests/check_eq31_plaquette.py) is a manual check of Eq. 31 (not run by pytest) | 42 passing tests, 4 skipped (TODO) |
| [`Passive_cooling_stochastic_directions.py`](code/reference/Passive_cooling_stochastic_directions.py) | Reference implementation of the protocol (Python port of the Mathematica notebook): N = 3 XYZ chain, one density matrix per random schedule | run with `--seed` and `--outdir` |
| [`many_body_trajectories.py`](code/results/many_body_trajectories.py) | Results script: pure-state trajectories (N ≤ 6) in parallel from a YAML configuration in [`configs/`](code/results/configs); writes `data/<run_name>/` with `params.json`, `energies.csv` and a log | `build_hamiltonian`, `main`; task `pixi run trajectories` |
| [`many_body_schedules.py`](code/results/many_body_schedules.py) | Results script: one density matrix per random schedule (reference procedure, N ≤ 5) in parallel from a YAML configuration; writes `data/<run_name>/` with `params.json`, `energies.csv`, `populations.npz` (levels and S^z sectors) and a log | `main`; task `pixi run schedules` |
| [`01_single_qubit.ipynb`](code/simulations/01_single_qubit.ipynb) | One qubit: the exact averaged map and its structure, one collision, cooling and heating per collision, stationary state over (γ, t_M), relaxation along random schedules | Sections 1–5, each plot commented |
| [`02_many_body.ipynb`](code/simulations/02_many_body.ipynb) | Many-body cooling with the procedure of the reference implementation only: N = 3 relaxation and late-time energies, N = 4 schedules at weak and strong coupling, N = 4 XXZ cascade on the 2 × 2 plaquette with level and S^z-sector populations; all data computed in the notebook | Sections 1–3; Section 3 parameter cell (`X_GEOMETRIES`, `run_schedules`); each plot commented |
| [`02b_methods.ipynb`](code/simulations/02b_methods.ipynb) | The three exact methods (averaged-map fixed point, density matrix per schedule, pure-state trajectories), what each computes and shows, and their results: N = 3 stationary states, N = 4 schedules, N = 6 trajectories of the XXZ chain and 2 × 3 lattice | Sections 1–3, each plot commented |
| [`01b_rate_model.ipynb`](code/simulations/01b_rate_model.ipynb) | The rate model: motivation, step-by-step construction, and test against the exact results of notebooks 01, 02 and 02b | Sections 1–5, each plot commented |

## How to run

The environment is pinned with pixi (`pixi.lock`, platforms linux-64 and osx-arm64). From the project root, `pixi install` creates it, `pixi run test` runs the tests of known limits, and `pixi run lab` opens JupyterLab on the notebooks in `code/simulations/`. `pixi run trajectories --config code/results/configs/<name>.yml --workers 4` runs the pure-state trajectories of one configuration and writes them to `data/<run_name>/` (it refuses to overwrite an existing run); `pixi run schedules` with the same arguments runs one density matrix per random schedule (reference procedure, $N \le 5$); the commands of every run are in the results log of `README.md`.

## Results

### Single qubit (notebook 01)

[`01_single_qubit.ipynb`](code/simulations/01_single_qubit.ipynb) studies one qubit, $H_S = (\omega_S/2)\sigma_z$, with $\omega_M$ uniform on $[0.1, 3]\omega_S$ and isotropic directions. It uses the exact averaged map and the random schedules of `cooling_tn`, and runs in about 3 minutes with 4 worker processes:

```bash
pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/01_single_qubit.ipynb
```

**The averaged map.** At $\gamma = 0.1$, $t_M = 20$ the exact averaged map has no entries between populations and coherences (they are below $10^{-20}$). Its population block is the Markov matrix with $C = 0.0535$ and $H = 7.8\times10^{-4}$ per collision. Its eigenvalues are $1$, $1 - C - H = 0.946$, and a complex pair of modulus $0.952$ for the coherences, which precess by $\omega_S t_M$ and decay by 4.8% per collision. The fixed point is $E_S = H/(C + H) = 0.0144$.

**One collision.** Cooling is a resonance at $\omega_M = \omega_S$, of width $\sim 2\pi/t_M$, or $\sim\gamma$ when power broadened. Heating is the joint excitation of qubit and meter, off resonance by $\omega_M + \omega_S$, with probability below $10^{-2}$ at $\gamma = 0.1$. A ten times weaker coupling lowers the heating by 100 everywhere; the ratio $C/H$ over the window then stays the same where $\gamma t_M \lesssim 1$ (48 and 52 at $t_M = 10$) and grows where $\gamma t_M$ drops from 10 to 1 (49 to 436 at $t_M = 100$).

**Cooling and heating per collision.** $C \approx 0.35\gamma^2 t_M$ while $\gamma t_M \lesssim 0.5$, the area of a narrowing resonance. It then saturates at $C \approx 0.40$–$0.45\gamma$, after an overshoot to $0.58\gamma$ near $\gamma t_M \approx 2.5$. $H \approx 0.077\gamma^2$, independent of $t_M$. Hence $E_\infty \approx H/C \approx 0.22/t_M$ when $t_M$ limits, and $\approx 0.18\gamma$ when $\gamma$ limits. **Comparison with Ref. [1].** For a broad window, $\omega_M \in [0, 100]\ \omega_S$, the exact map follows the analytic theory of Ref. [1] (App. C 6–7) for isotropic directions, $E_\infty \simeq \langle\gamma_\perp^2\rangle / (\pi \langle\gamma_\perp \mathcal{J}(\gamma_\perp t_M)\rangle)$ with $\gamma_\perp = \gamma \sin\theta$, within about 1% (5% at $t_M = 10$); it tends to $1/(\pi t_M)$ and to $8\gamma/(3\pi^2) \approx 0.27\gamma$ (Eq. C84), the latter only for $\gamma t_M \gtrsim 30$. Ref. [1] states only the limit; the finite-$t_M$ form is assembled here from its Eqs. (C75), (C77), (C83) ([`exact.qubit_isotropic_cooling_limit_broad_finite_t`](code/cooling_tn/exact.py)). The window $[0.1, 3]\ \omega_S$ contains the whole cooling resonance but only 0.67 of the counter-rotating heating tail (detunings $1.1$ to $4\ \omega_S$), so its stationary energies are 0.67 times lower ($0.18\gamma$, $0.21/t_M$), and it cools 34 times faster per collision.

**Stationary state.** Over the $(\gamma, t_M)$ plane the two regimes meet near $\gamma t_M \approx 2.4$. The plateaus are the analytic limits of Ref. [1] times the window factor 0.659: floors $0.659/(\pi t_M)$ within 1% for $t_M \ge 30$, and $\gamma$-limited plateaus within 1% for $\gamma \le 0.01$, with a deviation growing to 23% at $\gamma = \omega_S$, where weak coupling fails. There is no cooling for $\gamma \gtrsim 3\omega_S$, where the excess energy is $0.30$–$0.64\omega_S$, around infinite temperature, nor for $t_M \lesssim 1/\omega_S$, where it is $0.38\omega_S$.

**Random schedules.** The mean of 40 schedules equals the averaged map's prediction within its statistical error at all three points: $0.0203 \pm 0.0003$ against $0.0204$, $0.0174 \pm 0.0004$ against $0.0169$, and $0.1612 \pm 0.0013$ against $0.1600$. It relaxes at the rate $C + H$. Single schedules are smooth at $\gamma t_M = 0.56$, where each collision transfers a few percent of the excitation. At $\gamma t_M = 10$ they are staircases, because a resonant collision swaps most of the excitation at once.

### Many-body cooling with the reference procedure (notebook 02)

[`02_many_body.ipynb`](code/simulations/02_many_body.ipynb) uses only the procedure of the reference implementation: one density matrix per random schedule, mean over schedules. Its $N = 4$ section is that of notebook 02b (same code, seeds and outputs). The notebook computes all its data itself and reads no files; with 4 workers the $N = 3$ section takes 308 s and the long XXZ schedules 147 s.

**Three spins (Section 1).** At $\gamma = 0.03J$ and $t_M J = 4$–$32$ the mean energy falls below $1J$ at $tJ \approx 1.1$–$1.2\times10^4$ for every $t_M$: the transition probability per collision grows as $\gamma^2 t_M$ (Eq. 31 of Ref. [1]), so the rate per unit time does not depend on $t_M$. The late-time energy is $E_S t_M = 0.49$–$0.51J$ ($t_M$-limited). At $t_M = 63/J$, $E_S/\gamma = 0.28$–$0.30$ for $\gamma \le 0.3J$ ($\gamma$-limited); for $\gamma \ge 1J$ the energy rises towards infinite temperature ($3.84J$ of $4J$ at $\gamma = 10J$). The drift check of the late-time averages is significant ($+0.005J$) for the $t_M$ cut: the preceding quarter still contains the end of the relaxation.

**XXZ cascade with four spins (Section 3).** $2\times2$ plaquette (the open chain was shown in an earlier version and removed at the user's request), $\gamma = 0.03J$, $t_M = 80/J$, window $[0, 10J]$, 8 schedules of 500 collisions. The sectors $|S^z_{\mathrm{tot}}| = 2$, 1, 0 fill one after the other ($|S^z| = 1$ peaks at about $0.55$ around $tJ \approx 5000$–$7000$). At $tJ = 4\times10^4$ the excess energy is $0.591 \pm 0.052J$, still decreasing. Half of the remaining energy sits in a seven-fold degenerate level $9.1J$ above the ground state. The first step (192 single collisions) leaves the all-up level with probability $0.030 \pm 0.006$, against $0.030$ from Eq. 31 of Ref. [1] with a flat window. Eq. 31 is derived for $\gamma t_M \ll 1$; the manual check [`check_eq31_plaquette.py`](code/cooling_tn/tests/check_eq31_plaquette.py) (exact averaged map, $2^{11}$ Sobol points, two scramblings agreeing to about 1%) gives exact/Eq. 31 $= 0.99$, $0.99$, $0.97$ and $0.84$ at $\gamma t_M = 0.08$, $0.24$, $0.8$ and $2.4$, and exact/rate model (saturated) $= 0.99$–$0.98$ throughout; at the notebook's $\gamma t_M = 2.4$ the exact escape probability is $0.025$, which the 192 first collisions ($0.030 \pm 0.006$) cannot distinguish from $0.030$; it lands on the one-magnon levels in proportion to the number of one-magnon states they contain, within errors. The size, geometries and protocol parameters come from one parameter cell; any graph with $N \le 5$ works, and the open chain and the $N = 5$ five-site cluster are given there as commented examples (about 1 hour with 4 workers for 500 collisions at $N = 5$, from 3.4 s per collision). The notebook is executed with

```bash
pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/02_many_body.ipynb
```

The results script `many_body_schedules.py` and its `xxz5_*` configurations remain available for production runs, but no notebook reads their output.

### Many-body cooling: three exact methods (notebook 02b)

[`02b_methods.ipynb`](code/simulations/02b_methods.ipynb) presents the three exact methods and follows three systems with them: the isotropic Heisenberg chain with $N = 3$ (stationary states), the anisotropic chain $J_a = (J, 1.2J, 0.7J)$ with $N = 4$ (schedules), and the XXZ model $J_a = (J, J, 1.4J)$ with $N = 6$ on a chain and on a $2\times3$ square lattice (pure-state trajectories). It runs in about 5 minutes with 4 worker processes. It reads the $N = 6$ trajectories from `data/fig7b_xxz_chain/`, `data/fig7b_xxz_chain_early/` and `data/fig7_xxz_square_2x3/`; each was made by `pixi run trajectories --config code/results/configs/<run_name>.yml --workers 4` in 15–25 minutes, with the commands in `README.md`.

```bash
pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/02b_methods.ipynb
```

The outputs of notebook 02b were carried over from the last execution of the former notebook 02, whose code cells it contains unchanged.

**Three spins.** The stationary energy has the qubit's regimes. When $t_M$ limits, $E_S \approx 0.48J/(t_M J)$; the prefactor is larger than the qubit's because heating reaches six excited states, at $4J$ and $6J$. When $\gamma$ limits, $E_S \approx 0.3\gamma$. For $\gamma \gtrsim 3J$, when the coupling exceeds the level spacing, there is no cooling and the state approaches infinite temperature, $4J$ above $E_0$.

**Four spins.** At strong coupling ($\gamma = 0.8$, $2$ and $4\Delta$) collisions do not resolve energies. The chain settles in mixed states with excess energies $1.44$, $3.82$ and $5.29J$ (infinite temperature: $6.28J$) and trace distances $0.42$–$0.89$ to the ground state. At $\gamma = 0.04\Delta$ it cools to $0.056 \pm 0.006J$ at $tJ = 9000$. The ratio of $E_S/\Delta$ to the trace distance falls to $1.1$: at late times the remaining excitation sits in the first excited level, so the gap transition is the last step of the cascade and the fidelity bound becomes tight.

**Six spins.** Single trajectories are staircases between eigenstates. $S^z_{\mathrm{tot}}$ conservation requires at least three clicks from the all-up state to the ground state; 4–7 are observed. The all-up state is left with probability $0.043 \pm 0.006$ per collision on the chain and $0.027 \pm 0.010$ on the lattice. The first jumps land on the one-magnon levels allowed by the single-site selection rule, with no preference for the size of the step. On the lattice one of these levels, at a Bohr frequency of $12.2J$, lies outside the window $[0, 10J]$ and is never reached. Within $2\times10^4/J$, 6 of 8 chain trajectories and 4 of 8 lattice trajectories reach the ground state. One chain trajectory is excited again out of the ground state by a single click.

### The rate model (notebook 03)

[`01b_rate_model.ipynb`](code/simulations/01b_rate_model.ipynb) motivates the rate model with the results of notebooks 01, 02 and 02b, constructs it step by step (see [Methods](#rate-cascade-model)), and tests it against the exact results. It runs in about 6 minutes with 4 worker processes and reads the same data folders as notebook 02b:

```bash
pixi run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 code/simulations/01b_rate_model.ipynb
```

The central step of the construction, that the area of the cooling resonance is $(\pi/2)\gamma\mathcal{J}(\gamma t_M)$, is confirmed by the one-collision simulator for $0.1 \le \gamma t_M \le 50$. Against the exact results:

- **One qubit.** $C$ is exact to $10^{-3}$. $H$ is within 0.5% at $\gamma = 0.01$ and 1–6% too small at $\gamma = 0.1$, where the second-order heating starts to miss higher orders. The stationary energy is within 4% for $\gamma \le 0.1\omega_S$ at all $t_M$. For $\gamma \ge 3\omega_S$ the model fails and predicts inversion, because it keeps cooling saturated ($\propto\gamma$) but heating perturbative ($\propto\gamma^2$).
- **Three spins.** The model is within 1% along $t_M = 63/J$ for $\gamma \le 0.07J$, and within 5% over the plane for $\gamma \le 0.1J$. It explains the prefactor $0.48$ through stationary populations of $0.0079$ and $0.0029$ in the excited levels.
- **Four spins.** The cascade is reproduced within 1.3 standard errors, for the energy and the trace distance. The slowest mode is the gap transition, $0.0224$ per collision ($1340/J$). For $\gamma \ge 0.8\Delta$ the model does not apply: its escape probabilities exceed one.
- **Six spins.** The model predicts the escape from the all-up state ($0.041$ on the chain, $0.035$ on the lattice) and equal branching over the first steps whatever their size; both agree with the trajectories within one standard error. The mean energy lies within the error bands, but runs 1–3 standard errors ahead of the 56 chain trajectories at early times. The predicted heating out of the ground state gives 0.03 expected events, against one observed.

No tensor-network results exist yet.

## Uncertainties and decisions

The following points were decided without being certain, or could not be verified; each lists the alternatives and the reason for the choice. Resolved items are marked as such.

- **Local basis order.** The merged site uses the Kronecker order $|\uparrow\uparrow\rangle, |\uparrow\downarrow\rangle, |\downarrow\uparrow\rangle, |\downarrow\downarrow\rangle$ (system first, up first, as TeNPy's spin-1/2 site). An ordering that groups the exchange-block states was considered and not used: no conserved charge is used (the random coupling directions break all symmetries), so no ordering offers an advantage, and the Kronecker order makes every local operator a plain `np.kron`. The order is fixed in one place ([`sites.py`](code/cooling_tn/sites.py)) and tested against the dense simulator.
- **Tensor-network library.** TeNPy was chosen over ITensors.jl and quimb: it is Python, has TEBD, TDVP and DMRG, and is already used in the group's tooling. quimb would be easier for PEPS if two-dimensional lattices beyond a snake-ordered MPS become necessary. TeNPy has no built-in channels or trajectories, so the reset is implemented on top of it with local operators (`ResetKeep`, `ResetFlip`) and must be validated against [`exact.py`](code/cooling_tn/exact.py).
- **Coupling convention.** The coupling is stored as a $3 \times 3$ matrix $K$ with $H_{SM} = \sum_{a,b} K_{ab} \sigma_a \otimes \tau_b$, which covers both papers. The parameter $\gamma$ keeps the meaning of each paper, so $\gamma$ of Ref. [1] equals twice $\gamma$ of Ref. [2] for the same coupling energy. Unifying the conventions would remove this trap but break the direct comparison with the published parameter values.
- **Environment.** The lock file covers linux-64 (cloud sessions, cluster) and osx-arm64; the operating system of the laptop used for this project is not known. pixi resolved Python 3.15, released days before the setup; no incompatibility was seen (all tests pass), but pinning an older minor version is an option if a package lags behind.
- **DMRG starting state.** DMRG without conserved charges starts from a product state with every spin along a generic direction ($\theta = 1$, $\phi = 0.7$), because a basis state such as all-up is an eigenstate of the XXZ chain and DMRG would stay in its symmetry sector. DMRG agrees with exact diagonalization for the tested models; models with a (quasi-)degenerate ground-state manifold need care when the first excited state is computed with an orthogonality constraint.
- **Test tolerances for asymptotic formulas.** The cooling limit of Eq. 20 of Ref. [1] and the stationary energy of the rate model are checked to 3%, and the transition probability of Eq. 31 to 1%, with exact quadratures as reference. The tolerances follow the corrections stated in App. C 6 of Ref. [1] (relative corrections of order $\max(\omega_S, \gamma, 1/t_M)/\omega_{M,\max}$ and $1/(\omega_S t_M)$); the measured deviations were 1–2% and 0.4%.
- **Decision: the reference implementation defines the protocol; the notebooks report only results of `cooling_tn`.** The agreement of `cooling_tn` with the reference implementation is checked in the tests (check (d), same random numbers, $10^{-12}$), so the notebooks do not repeat it. The values of $\gamma$ quoted in the figures of Ref. [1] may be reported in another convention: earlier comparisons, on branch `claude/zealous-meitner-jdf8mg`, found that different figures correspond to different factors relative to the reference implementation. Published parameter values are therefore used as parameters, not as benchmarks.
- **Resolved: one coupling direction per collision, shared by all meters.** Eq. 24 of Ref. [1] writes the couplings $A_i(\theta, \phi)$ with common angles, while the text of Sec. III A calls the $A_i$ "independently and identically distributed". The reference implementation draws one direction per collision for all meters, and this code now does the same (`isotropic_shared`); the other reading stays available as `isotropic_independent`. For $N = 3$ the two gave the same stationary energy within 0.6% and relaxation rates within a few percent (an earlier Monte Carlo comparison). The rate model gives identical rates for both, since to second order every meter is an independent channel. Differences in the fluctuations between trajectories were not examined.
- **Decision: the window of $\omega_M$.** The window is chosen per system so that it contains the Bohr frequencies of a path to the ground state: $[0.1, 3]\omega_S$ for the qubit, $[0, 1.1 \times (E_{\max} - E_0)]$ for $N = 3$, $[0, E_{\max} - E_0]$ for the $N = 4$ XYZ chain, and $[0, 10J]$ for the XXZ models with $N = 4$, 5 and 6 (at $N = 4$ every step of a path from the all-up state through the one-magnon levels to the ground state lies inside it, although $E_{\max} - E_0$ is $11.5J$ on the chain and $14.7J$ on the plaquette). A wider window lowers $p$ and slows every resonant transition. A narrower one closes the transitions with large Bohr frequencies, such as one of the six first steps of the $2\times3$ lattice ($\Omega = 12.2J$). How to choose the window without knowing the spectrum, at large $N$, is part of the main study.
- **Rate model.** [`rates.py`](code/cooling_tn/rates.py) assumes:
  - dephased coherences (secular approximation);
  - one two-level problem per transition and meter, with the Rabi saturation $\mathcal J$;
  - heating at second order in $\gamma$;
  - no processes with two meters in one collision;
  - uniform occupation inside degenerate levels.

  These approximations are made here and are not in the papers. The model's accuracy is measured, not assumed: 4% for the qubit at $\gamma \le 0.1\omega_S$, 5% for $N = 3$ at $\gamma \le 0.1J$, and within statistical errors for the $N = 4$ cascade and for the escape rates at $N = 6$. The mean energy of the $N = 6$ chain runs 1–3 standard errors ahead of the trajectories at early times. This is not explained; coherences between nearly degenerate levels or overlapping resonances are candidates.
- **Quasi-Monte Carlo accuracy, and a corrected reading.** The averaged maps for $N = 3$ use $2^{13}$ Sobol points; three scramblings agree within 1–6% at the hardest points ($\gamma \le 0.01J$, $t_M \approx 10^3/J$). On branch `claude/zealous-meitner-jdf8mg` the non-monotonic dependence on $t_M$ at $\gamma \le 0.01J$, variations of about 30%, was attributed to sampling noise. That reading was wrong: the variation is the oscillation of $\mathcal{J}(\gamma t_M)$ past its maximum, and the rate model reproduces it within 2%.
- **Decision: notebook 02 uses only the procedure of the reference implementation** (requested by the user); the other two methods and the results obtained with them are in notebook 02b. Consequences, each a choice made here: (1) for $N = 3$ the stationary energy is read off the late part of finite runs (time average over the last quarter of the collisions, mean over 10 schedules, standard error from the spread of the per-schedule averages, drift between the last two quarters as a convergence check); this time average assumes that the mean over schedules is stationary there, which the drift tests but cannot prove. Weak couplings and short $t_M$ ($\gamma \lesssim 0.01J$, $t_M J \lesssim 2$) need $10^5$–$10^6$ collisions and are left out. (2) The XXZ cascade (Section 3) uses $N = 4$ on the $2\times2$ plaquette only (the open chain was dropped at the user's request: its points, sector-by-sector filling and the first step, were the same as on the plaquette; what is lost is a reference showing whether the slow, degenerate level $9.1J$ above the ground state is specific to the ring), computed in the notebook (requested by the user: notebooks produce their own data and read no result files). A density matrix per schedule costs 0.06 s per collision at $N = 4$, 3.4 s at $N = 5$ and about 90 s at $N = 6$ (one core), so $N = 4$ runs in about a minute and $N = 6$ is out of reach for this method. What $N = 4$ keeps: conservation of $S^z_{\mathrm{tot}}$ forces at least two spin flips (from $S^z = 2$ to the unique $S^z = 0$ ground state, as from $5/2$ to $1/2$ at $N = 5$), and the single-site selection rule for the first step. What it loses: the plaquette is a ring of four sites, with no site of three neighbours (the earlier $N = 5$ choice, the $2\times3$ lattice without one corner, kept one), and its symmetry gives larger degeneracies (a seven-fold level at $E = 0$); $N = 4$ is further from the $N = 6$ trajectories of notebook 02b. The parameter cell allows switching back to $N = 5$ (about an hour with 4 workers). (3) The first step is measured by the populations after one collision from the all-up state, over 192 schedules; this estimate is dominated by rare resonant draws, so its error bar is itself uncertain.
- **Eq. 31 at $\gamma t_M = 2.4$.** The XXZ cascade of notebook 02 runs at $\gamma t_M = 2.4$, outside the regime of Eq. 31 of Ref. [1]. The manual check `python code/cooling_tn/tests/check_eq31_plaquette.py 11` (about 2.5 minutes with 4 workers; not a pytest test because a precision of about 1% needs $2^{11}$ points per case) shows that Eq. 31 holds within 1–3% for $\gamma t_M \le 0.8$, including the split $1/4$, $1/2$, $1/4$ of the first step over the three one-magnon levels, and overestimates the escape probability by 16% at $\gamma t_M = 2.4$, where the saturated rate model is within 2%. The landing shares stay close to the matrix-element weights at $\gamma t_M = 2.4$ ($0.265$, $0.471$, $0.261$).
- **Decision: pure-state trajectories for $N = 6$.** One density matrix per schedule ($4096 \times 4096$) would cost tens of seconds per collision (measured since: about 90 s per collision on one core). Pure-state trajectories with Born-rule resets have the same mean, but they spread more and need more realizations: 8 per run over the full time range, plus 48 at early times for the chain.
- **Decision: the two-dimensional model.** Ref. [1] shows two-dimensional cooling only for the transverse-field Ising model (Fig. 7c). The XXZ model on the open $2\times3$ square lattice, with the parameters of the $N = 6$ XXZ chain, was chosen to compare the same model in one and two dimensions. Its references are the exact ground-state energy and the rate model.
- **References.** The arXiv number of Ref. [1] (2506.11964) is taken from the project notes and could not be checked (arXiv was not reachable from the setup environment); the PDF in `Papers/` does not state it. Ref. [2] is cited from the local PDF (dated November 9, 2026), without a published reference.
- **Protocol configuration.** [`ProtocolConfig`](code/cooling_tn/protocol.py#L44) lists the parameters of a run as far as they are known now; observables, the threshold $\varepsilon$ and output options will be added with the TEBD loop.

## Open questions and further directions

The results at $N \le 6$ are explained by the cascade picture; what it implies at large $N$ is the question of the main study. The rate model suggests which quantities control the cooling time:

- the escape probabilities of the low-lying levels (the gap transition was the bottleneck at $N = 4$);
- the number of steps imposed by conservation laws (three spin flips from the polarized state at $N = 6$, of order $N/2$ in general);
- the weight of the window at the needed Bohr frequencies.

The number of steps grows with $N$, but so does the number of meters, and hence the number of channels per collision. This may be why Ref. [1] (Fig. 6) sees no growth of the cooling time up to $N = 6$; the argument is made here and is untested. At large $N$ the spectrum is not available, and these quantities must be measured in the tensor-network trajectories. The next step is the TEBD trajectory loop, validated against the dense simulator (single trajectories for $N \le 6$, averages for $N \le 4$) and the reference implementation, followed by production scripts for the size dependence of $t_\varepsilon$. Open questions for the main study: which meter layout to use (one meter per site as in Ref. [1], or $k$ meters at the edge as in Ref. [2], where excitations must travel to the meters); whether "cooled" is defined by an energy threshold $\varepsilon$ or by a fidelity threshold; whether hardware noise (finite $T_1$, $T_2$, imperfect meter preparation, which Ref. [1], App. C 5, shows adds a finite cooling limit) enters a feasibility study; how much entanglement the transient creates, which could limit $\chi_{\max}$ before cooling sets in; and how $\gamma$ and $t_M$ must scale with $N$ for gapless models, where the relevant transition energies close.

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
