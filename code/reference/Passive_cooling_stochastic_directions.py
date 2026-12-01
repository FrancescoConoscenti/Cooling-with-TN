# Written with Claude Opus 5.5 (claude-opus-5-5), an AI coding agent by Anthropic.
#
# Line-by-line Python translation of the Mathematica notebook
#     Passive_cooling_stochastic_directions.nb
# Each block below is headed by the notebook cell it reproduces ("In[n]"), and
# each statement carries the original Mathematica line as a comment where useful.
#
# Conventions carried over from the notebook:
#   * Qubit 1 is the leftmost factor of the Kronecker product (most significant
#     bit), qubits 1..Nchain are the system, Nchain+1..Nchain+Naux the auxiliaries.
#   * PauliMatrix[3] = diag(1, -1): basis index 0 has sigma_z = +1, index 1 has
#     sigma_z = -1. The notebook calls basis index 1 "|0>" (ground state of the
#     auxiliaries, since Haux = +delta/2 sigma_z).
#   * hbar = 1.
#   * Mathematica lists are 1-indexed, Python arrays 0-indexed; every index shift
#     is written out explicitly.
#
# Difference from the notebook: Mathematica's random numbers cannot be
# reproduced in Python, and the notebook sets no seed. Here the seed is explicit
# (--seed), so individual trajectories differ from the notebook's, but the
# statistics are the same.

"""XYZ chain with stochastic-direction passive cooling (Python port of the
Mathematica notebook Passive_cooling_stochastic_directions.nb).

Written with Claude Opus 5.5 (claude-opus-5-5)."""

import argparse
import os

import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt


def chop(x, tol=1e-10):
    """Mathematica Chop[x]: set real and imaginary parts with |.| < 1e-10 to 0."""
    re = 0.0 if abs(x.real) < tol else x.real
    im = 0.0 if abs(x.imag) < tol else x.imag
    return complex(re, im)


parser = argparse.ArgumentParser(
    description=__doc__,
    epilog="Written with Claude Opus 5.5 (claude-opus-5-5), an AI coding agent by Anthropic.",
)
parser.add_argument("--seed", type=int, required=True,
                    help="seed of the random number generator (recorded in the output)")
parser.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)),
                    help="folder for the figures and data (default: next to this script)")
args = parser.parse_args()
rng = np.random.default_rng(args.seed)
print(f"Random seed: {args.seed}")


# =============================================================================
# In[1]
# =============================================================================
# Clear["Global`*"];   (nothing to do in a fresh Python process)

Nchain = 3        # Number N of system spins in the open chain.
Naux = 3          # Number of auxiliary qubits.
Jx = 1            # Nearest-neighbour sigma_x sigma_x coupling.
Jy = 1.2          # Nearest-neighbour sigma_y sigma_y coupling.
Jz = 0.7          # Nearest-neighbour sigma_z sigma_z coupling.
gamma = 0.08      # Coupling scale. Note that each interaction term has prefactor gamma/2.
delta_max = 10    # Upper limit of the auxiliary splittings, sampled uniformly in [0, delta_max].
collisions = 400  # Number of interaction-and-reset cycles per trajectory.
tM = 30           # Coherent interaction time between resets; hbar = 1.
nTraj = 10        # Number of independent random schedules to average; set to 1 for one run.

dim = Nchain + Naux  # dim = Nchain + Naux;

# Dense matrices instead of SparseArray: the full space is only 2^6 = 64
# dimensional, and MatrixExp works on dense matrices anyway.
Id2 = np.eye(2, dtype=complex)                              # Id2 = SparseArray[IdentityMatrix[2]];
sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)        # σx = SparseArray[PauliMatrix[1]];
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)     # σy = SparseArray[PauliMatrix[2]];
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)       # σz = SparseArray[PauliMatrix[3]];


def operatorOnQubit(op, k):
    # operatorOnQubit[op_, k_] := KroneckerProduct[IdentityMatrix[2^(k-1)], op,
    #                                              IdentityMatrix[2^(dim-k)]];
    # k is 1-indexed, as in the notebook.
    return np.kron(np.kron(np.eye(2 ** (k - 1)), op), np.eye(2 ** (dim - k)))


# =============================================================================
# In[18]
# =============================================================================
# (* Open XYZ chain: no on-site fields and no periodic boundary bond. *)
# Hsys = Jx*Total[Table[operatorOnQubit[σx,k].operatorOnQubit[σx,k+1], {k,1,Nchain-1}]] + (same for y, z)
Hsys = (
    Jx * sum(operatorOnQubit(sigma_x, k) @ operatorOnQubit(sigma_x, k + 1) for k in range(1, Nchain))
    + Jy * sum(operatorOnQubit(sigma_y, k) @ operatorOnQubit(sigma_y, k + 1) for k in range(1, Nchain))
    + Jz * sum(operatorOnQubit(sigma_z, k) @ operatorOnQubit(sigma_z, k + 1) for k in range(1, Nchain))
)


def Aop(theta, phi):
    # Aop[θ_, φ_] := Sin[θ] Cos[φ] σx + Sin[θ] Sin[φ] σy + Cos[θ] σz;
    return (np.sin(theta) * np.cos(phi) * sigma_x
            + np.sin(theta) * np.sin(phi) * sigma_y
            + np.cos(theta) * sigma_z)


# (* Uniform sampling on the sphere *)
def sampleAngles():
    u = rng.uniform(-1, 1)            # u = RandomReal[{-1, 1}];
    theta = np.arccos(u)              # θ = ArcCos[u];
    phi = rng.uniform(0, 2 * np.pi)   # φ = RandomReal[{0, 2 Pi}];
    return theta, phi                 # {θ, φ}


# =============================================================================
# In[21]
# =============================================================================
def Hint(theta, phi):
    m = min(Nchain, Naux)                       # m = Min[Nchain, Naux];
    # couplings = If[VectorQ[γ], Take[γ, m], Table[γ, {m}]];
    if np.ndim(gamma) == 1:
        couplings = list(gamma[:m])
    else:
        couplings = [gamma] * m
    Asys = Aop(theta, phi)                      # Asys = Aop[θ, φ];
    # Total@Table[(couplings[[i]])/(2)*(operatorOnQubit[Asys,i].operatorOnQubit[σx,Nchain+i]), {i,1,m}]
    return sum((couplings[i - 1] / 2)
               * (operatorOnQubit(Asys, i) @ operatorOnQubit(sigma_x, Nchain + i))
               for i in range(1, m + 1))


def proj1(k):
    # proj1[k_] := KroneckerProduct[IdentityMatrix[2^(k-1)], {{1,0},{0,0}}, IdentityMatrix[2^(dim-k)]];
    return np.kron(np.kron(np.eye(2 ** (k - 1)), np.array([[1, 0], [0, 0]])), np.eye(2 ** (dim - k)))


def proj0(k):
    # proj0[k_] := KroneckerProduct[IdentityMatrix[2^(k-1)], {{0,0},{0,1}}, IdentityMatrix[2^(dim-k)]];
    return np.kron(np.kron(np.eye(2 ** (k - 1)), np.array([[0, 0], [0, 1]])), np.eye(2 ** (dim - k)))


mat01 = np.array([[0, 0], [1, 0]])  # mat01 := {{0,0},{1,0}};  (* |0><1| *)
mat10 = np.array([[0, 1], [0, 0]])  # mat10 := {{0,1},{0,0}};  (* |1><0| *)


def mat01On(k):
    # mat01On[k_] := KroneckerProduct[IdentityMatrix[2^(k-1)], mat01, IdentityMatrix[2^(dim-k)]];
    return np.kron(np.kron(np.eye(2 ** (k - 1)), mat01), np.eye(2 ** (dim - k)))


def mat10On(k):
    # mat10On[k_] := KroneckerProduct[IdentityMatrix[2^(k-1)], mat10, IdentityMatrix[2^(dim-k)]];
    return np.kron(np.kron(np.eye(2 ** (k - 1)), mat10), np.eye(2 ** (dim - k)))


# (* Unconditional trace-and-reset channel: no measurement outcome is sampled. *)
def resetToGround(rho, k):
    # resetToGround[ρ_, k_] := proj0[k].ρ.proj0[k] + mat01On[k].ρ.mat10On[k];
    return proj0(k) @ rho @ proj0(k) + mat01On(k) @ rho @ mat10On(k)


# (* System Hamiltonian with no auxiliaries *)
def operatorOnSys(op, k):
    # operatorOnSys[op_, k_] := KroneckerProduct[IdentityMatrix[2^(k-1)], op, IdentityMatrix[2^(Nchain-k)]];
    return np.kron(np.kron(np.eye(2 ** (k - 1)), op), np.eye(2 ** (Nchain - k)))


# HsysISO = Jx*Total[Table[operatorOnSys[σx,k].operatorOnSys[σx,k+1], {k,1,Nchain-1}]] + (same for y, z)
HsysISO = (
    Jx * sum(operatorOnSys(sigma_x, k) @ operatorOnSys(sigma_x, k + 1) for k in range(1, Nchain))
    + Jy * sum(operatorOnSys(sigma_y, k) @ operatorOnSys(sigma_y, k + 1) for k in range(1, Nchain))
    + Jz * sum(operatorOnSys(sigma_z, k) @ operatorOnSys(sigma_z, k + 1) for k in range(1, Nchain))
)
assert np.allclose(HsysISO, HsysISO.conj().T), "HsysISO is not Hermitian"
# E0 = Min[N[Eigenvalues[HsysISO]]];  (* Ground-state energy, recalculated for this chain. *)
E0 = np.min(np.linalg.eigvalsh(HsysISO))

# (* Initial state *)
# ρInitial = SparseArray[{{2^Naux, 2^Naux} -> 1.}, {2^dim, 2^dim}];
# Mathematica position 2^Naux (1-indexed) is Python index 2^Naux - 1.
rhoInitial = np.zeros((2 ** dim, 2 ** dim), dtype=complex)
rhoInitial[2 ** Naux - 1, 2 ** Naux - 1] = 1.0


# =============================================================================
# In[33]
# =============================================================================
def runTrajectory():
    rho = rhoInitial.copy()                               # ρ = ρInitial
    # lista1 = ConstantArray[{0., 0.}, collisions + 1];
    lista1 = np.zeros((collisions + 1, 2))
    # lista1[[1]] = {0., Re[Chop[Tr[ρ.Hsys]]] - E0};
    lista1[0] = [0.0, chop(np.trace(rho @ Hsys)).real - E0]

    for j in range(1, collisions + 1):                    # Do[..., {j, 1, collisions}]
        # δ = RandomVariate[UniformDistribution[{0, δmax}], Naux];
        delta = rng.uniform(0, delta_max, Naux)
        # Haux = Total[Table[(δ[[i]]/2)*operatorOnQubit[σz, Nchain + i], {i, 1, Naux}]];
        Haux = sum((delta[i - 1] / 2) * operatorOnQubit(sigma_z, Nchain + i)
                   for i in range(1, Naux + 1))
        theta, phi = sampleAngles()                       # {θ, φ} = sampleAngles[];
        H = Hsys + Haux + Hint(theta, phi)                # H = Hsys + Haux + Hint[θ, φ];
        U = scipy.linalg.expm(-1j * H * tM)               # U = MatrixExp[-I H tM];
        rho = U @ rho @ U.conj().T                        # ρ = U.ρ.ConjugateTranspose[U];
        for q in range(1, Naux + 1):                      # Do[ρ = resetToGround[ρ, Nchain + q], {q, 1, Naux}];
            rho = resetToGround(rho, Nchain + q)
        # Sanity check (not in the notebook): the evolution and the reset
        # channel are trace preserving, so Tr ρ must stay 1.
        assert abs(np.trace(rho) - 1) < 1e-8, f"Tr rho = {np.trace(rho)} at collision {j}"
        # lista1[[j + 1]] = {j*tM, Re[Chop[Tr[ρ.Hsys]]] - E0};
        lista1[j] = [j * tM, chop(np.trace(rho @ Hsys)).real - E0]

    return lista1


# lista1Traj = Monitor[Table[runTrajectory[], {trajIndex, 1, nTraj}], Row[{"Trajectory ", trajIndex, " / ", nTraj}]];
lista1Traj = []
for trajIndex in range(1, nTraj + 1):
    print(f"Trajectory {trajIndex} / {nTraj}", flush=True)
    lista1Traj.append(runTrajectory())
lista1Traj = np.array(lista1Traj)       # shape (nTraj, collisions + 1, 2)
assert lista1Traj.shape == (nTraj, collisions + 1, 2)

# lista1Mean = Transpose[{lista1Traj[[1, All, 1]], Mean[lista1Traj[[All, All, 2]]]}];
lista1Mean = np.column_stack([lista1Traj[0, :, 0], np.mean(lista1Traj[:, :, 1], axis=0)])
lista1 = lista1Mean                     # lista1 = lista1Mean;


# =============================================================================
# In[38]
# =============================================================================
# (* Thin grey curves: individual trajectories. Thick black curve: their mean. *)
# ListLinePlot[Join[lista1Traj, {lista1Mean}], Frame -> True,
#   PlotStyle -> Join[Table[Directive[GrayLevel[0.5], Thin], {nTraj}], {Directive[Black, Thick]}],
#   PlotRange -> All, FrameLabel -> {"t", "<Hsys> - E0"}, ...]
plt.rcParams.update({"font.size": 15, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"]})
fig1, ax1 = plt.subplots()
for traj in lista1Traj:
    ax1.plot(traj[:, 0], traj[:, 1], color="0.5", linewidth=0.5)
ax1.plot(lista1Mean[:, 0], lista1Mean[:, 1], color="black", linewidth=2)
ax1.set_xlabel("t")
ax1.set_ylabel("<Hsys> - E0")
fig1.tight_layout()


# =============================================================================
# In[42]
# =============================================================================
# (* Hamiltonian spectrum *)
# spectrum = Sort[Eigenvalues[N[Normal[HsysISO]]]]
spectrum = np.sort(np.linalg.eigvalsh(HsysISO))
print("spectrum =", spectrum)

# Graphics[{Black, Table[Line[{{0, energy}, {1, energy}}], {energy, spectrum}]},
#   Frame -> {{True, False}, {False, False}}, FrameLabel -> {"", "Energy"},
#   AspectRatio -> 1, ImageSize -> 400, ...]
fig2, ax2 = plt.subplots(figsize=(4.5, 4.5))
for energy in spectrum:
    ax2.plot([0, 1], [energy, energy], color="black")
ax2.set_ylabel("Energy")
ax2.set_xticks([])
for side in ("top", "right", "bottom"):
    ax2.spines[side].set_visible(False)
fig2.tight_layout()


# Save the figures and the averaged curve, then show the plots.
os.makedirs(args.outdir, exist_ok=True)
fig1.savefig(os.path.join(args.outdir, f"energy_vs_time_seed{args.seed}.png"), dpi=150)
fig2.savefig(os.path.join(args.outdir, "spectrum.png"), dpi=150)
np.savetxt(os.path.join(args.outdir, f"lista1Mean_seed{args.seed}.txt"), lista1Mean,
           header=f"t   <Hsys> - E0  (mean over nTraj={nTraj} trajectories, seed={args.seed})")
print(f"Figures and data written to {args.outdir}")
plt.show()
