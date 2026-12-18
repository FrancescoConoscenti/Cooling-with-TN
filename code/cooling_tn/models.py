"""System Hamiltonians H_S, each defined once as a sum of Pauli strings.

Conventions (paper 1: Langbehn, Mouloudakis et al., arXiv:2506.11964; paper 2:
Mouloudakis, Langbehn et al., "Cooling to the Answer"):

- Pauli matrices sigma_a, not spin-1/2 operators. Energies in units of J, hbar = 1.
- Open boundary conditions.
- Heisenberg chain (paper 1, Eq. 22):  H = sum_i sum_a J_a sigma_a,i sigma_a,i+1,
  with XXZ = (J, J, lambda J) and XY = (J, alpha J, 0).
- Transverse-field Ising chain (paper 1, Eq. 27 with J_NNN = 0; paper 2, Fig. 4):
  H = g sum_i sigma_z,i - J sum_i sigma_x,i sigma_x,i+1.
- Single qubit (paper 1, Eq. 11): H = (omega_S / 2) sigma_z.

A ``SpinHamiltonian`` is a backend-independent list of terms. It is turned into
sparse matrices in ``exact.py`` and into tenpy models here, on plain qubit sites
(``SpinHalfSite``, for DMRG references) or on the chain of the cooling protocol (merged
d = 4 sites ``MergedSite`` where a meter is attached, qubit sites elsewhere). All
backends therefore share one definition.
"""

from __future__ import annotations

from dataclasses import dataclass

from tenpy.models.lattice import Chain, TrivialLattice
from tenpy.models.model import CouplingMPOModel, NearestNeighborModel

from .sites import SYSTEM_OP_NAMES, protocol_sites, qubit_site


@dataclass(frozen=True)
class PauliTerm:
    """coef * prod_k sigma_{pauli_k} on site_k; ``ops = ((site, 'X'|'Y'|'Z'), ...)``."""

    coef: float
    ops: tuple[tuple[int, str], ...]

    def __post_init__(self) -> None:
        sites = [s for s, _ in self.ops]
        if len(sites) not in (1, 2):
            raise ValueError(f"only one- and two-site terms are supported, got {self.ops}")
        if len(set(sites)) != len(sites):
            raise ValueError(f"repeated site in term {self.ops}")
        for _, p in self.ops:
            if p not in SYSTEM_OP_NAMES:
                raise ValueError(f"unknown Pauli '{p}' in term {self.ops}")


@dataclass(frozen=True)
class SpinHamiltonian:
    """H_S = sum of ``terms`` on ``N`` system qubits (sites 0 .. N-1)."""

    name: str
    N: int
    terms: tuple[PauliTerm, ...]

    def __post_init__(self) -> None:
        if self.N < 1:
            raise ValueError(f"N must be positive, got {self.N}")
        for t in self.terms:
            for s, _ in t.ops:
                if not 0 <= s < self.N:
                    raise ValueError(f"site {s} outside chain of length {self.N}")

    def scaled(self, factor: float) -> SpinHamiltonian:
        """Return factor * H (e.g. -H to find the top of the spectrum with DMRG)."""
        return SpinHamiltonian(f"{factor}*{self.name}", self.N, tuple(PauliTerm(factor * t.coef, t.ops) for t in self.terms))

    def is_nearest_neighbour(self) -> bool:
        return all(len(t.ops) == 1 or abs(t.ops[0][0] - t.ops[1][0]) == 1 for t in self.terms)


def single_qubit(omega_S: float) -> SpinHamiltonian:
    """H = (omega_S / 2) sigma_z (paper 1, Eq. 11); |omega_S| is the gap."""
    return SpinHamiltonian(f"qubit(omega_S={omega_S})", 1, (PauliTerm(0.5 * omega_S, ((0, "Z"),)),))


def heisenberg_chain(N: int, Jx: float, Jy: float, Jz: float) -> SpinHamiltonian:
    """H = sum_i [Jx X_i X_{i+1} + Jy Y_i Y_{i+1} + Jz Z_i Z_{i+1}], OBC (paper 1, Eq. 22).

    J_a > 0 is antiferromagnetic. XXZ: (J, J, lambda J); XY: (J, alpha J, 0).
    """
    terms = []
    for i in range(N - 1):
        for p, Ja in zip("XYZ", (Jx, Jy, Jz)):
            if Ja != 0:
                terms.append(PauliTerm(Ja, ((i, p), (i + 1, p))))
    return SpinHamiltonian(f"heisenberg(N={N},J=({Jx},{Jy},{Jz}))", N, tuple(terms))


def square_lattice_bonds(Lx: int, Ly: int) -> tuple[tuple[int, int], ...]:
    """Nearest-neighbour bonds of an Lx x Ly square lattice with open boundaries.

    Site (x, y) has index x * Ly + y (column by column, so that Ly = 1 gives a chain in order).
    """
    if Lx < 1 or Ly < 1:
        raise ValueError(f"lattice sizes must be positive, got {Lx} x {Ly}")
    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            if x + 1 < Lx:
                bonds.append((i, (x + 1) * Ly + y))
            if y + 1 < Ly:
                bonds.append((i, i + 1))
    return tuple(bonds)


def heisenberg_lattice(N: int, bonds: tuple[tuple[int, int], ...], Jx: float, Jy: float, Jz: float, name: str) -> SpinHamiltonian:
    """H = sum_<ij> [Jx X_i X_j + Jy Y_i Y_j + Jz Z_i Z_j] over the given bonds (paper 1, Eq. 22 on a graph).

    Bonds that are not nearest neighbours in the site order are allowed (2D lattices): the dense
    backend handles them, the tenpy backend refuses them.
    """
    terms = []
    for i, j in bonds:
        if i == j:
            raise ValueError(f"bond ({i}, {j}) connects a site to itself")
        for p, Ja in zip("XYZ", (Jx, Jy, Jz)):
            if Ja != 0:
                terms.append(PauliTerm(Ja, ((i, p), (j, p))))
    return SpinHamiltonian(f"{name}(J=({Jx},{Jy},{Jz}))", N, tuple(terms))


def tfim_chain(N: int, J: float, g: float) -> SpinHamiltonian:
    """H = g sum_i Z_i - J sum_i X_i X_{i+1}, OBC (paper 1, Eq. 27 at J_NNN = 0; paper 2, Fig. 4)."""
    terms = [PauliTerm(g, ((i, "Z"),)) for i in range(N) if g != 0]
    terms += [PauliTerm(-J, ((i, "X"), (i + 1, "X"))) for i in range(N - 1) if J != 0]
    return SpinHamiltonian(f"tfim(N={N},J={J},g={g})", N, tuple(terms))


class _PauliTermChainModel(CouplingMPOModel, NearestNeighborModel):
    """tenpy chain model built from the ``SpinHamiltonian`` in model_params['hamiltonian'].

    Only nearest-neighbour terms (TEBD needs ``NearestNeighborModel``). Next-nearest
    neighbour models (ANNNI, Majumdar-Ghosh, J1-J2) need swap gates or MPO-based TDVP
    and are not implemented yet.
    """

    def init_terms(self, model_params) -> None:
        H: SpinHamiltonian = model_params["hamiltonian"]
        if H.N != self.lat.N_sites:
            raise ValueError(f"Hamiltonian has N={H.N}, lattice has {self.lat.N_sites} sites")
        if not H.is_nearest_neighbour():
            raise NotImplementedError("tenpy backend supports nearest-neighbour terms only")
        for t in H.terms:
            if len(t.ops) == 1:
                ((i, p),) = t.ops
                self.add_onsite_term(t.coef, i, SYSTEM_OP_NAMES[p])
            else:
                (i, p), (j, q) = sorted(t.ops)
                self.add_coupling_term(t.coef, i, j, SYSTEM_OP_NAMES[p], SYSTEM_OP_NAMES[q])


class QubitChainModel(_PauliTermChainModel):
    """H_S on plain qubit sites (d = 2), used for DMRG reference quantities."""

    def init_sites(self, model_params):
        return qubit_site()


def protocol_lattice(N: int, meter_sites: tuple[int, ...]) -> Chain | TrivialLattice:
    """Open chain (finite MPS) of the cooling protocol: ``sites.protocol_sites(N, meter_sites)``.

    With a meter on every site all sites are merged sites (d = 4) and the lattice is a tenpy ``Chain``
    (N unit cells of one site). Otherwise the sites differ from one position to the next (d = 4 with a
    meter, d = 2 without); a ``Chain`` repeats one site, so the lattice is then a ``TrivialLattice``: a
    single unit cell holding all N sites. The two differ only in tenpy's lattice labels (unit cell and
    position of each site); the MPS, its tensors and TEBD are the same. All package code therefore works
    with MPS indices (terms added by index, states built from ``lat.mps_sites()``), never with the
    lattice geometry (``pairs``, positions, ``mps2lat``), which differs between the two.
    """
    site_list = protocol_sites(N, meter_sites)  # also checks meter_sites
    if len(meter_sites) == N:  # a meter on every site: all sites are merged sites
        return Chain(N, site_list[0], bc="open", bc_MPS="finite")
    return TrivialLattice(site_list, bc="open", bc_MPS="finite")


class MergedChainModel(_PauliTermChainModel):
    """H_S (x) 1_meters on the chain of the cooling protocol (``protocol_lattice``).

    model_params: 'hamiltonian' (``SpinHamiltonian``) and 'meter_sites': merged system+meter
    sites (d = 4) there, qubit sites (d = 2) elsewhere. The meter terms (splitting and
    coupling) are on-site and redrawn at every reset; they are added by the protocol, not here.
    """

    def init_lattice(self, model_params):
        return protocol_lattice(model_params["hamiltonian"].N, tuple(model_params["meter_sites"]))


def _chain_params(H: SpinHamiltonian) -> dict:
    return {"lattice": "Chain", "L": H.N, "bc_MPS": "finite", "bc_x": "open", "hamiltonian": H}


def tenpy_qubit_model(H: SpinHamiltonian) -> QubitChainModel:
    """tenpy model of H_S on qubit sites (finite MPS, open boundaries)."""
    return QubitChainModel(_chain_params(H))


def tenpy_merged_model(H: SpinHamiltonian, meter_sites: tuple[int, ...]) -> MergedChainModel:
    """tenpy model of H_S (x) 1_meters on the protocol chain with meters on ``meter_sites`` (finite MPS, open boundaries)."""
    return MergedChainModel({"hamiltonian": H, "meter_sites": tuple(meter_sites)})
