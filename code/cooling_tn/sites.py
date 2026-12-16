"""Sites of the protocol chain: merged system + meter sites (d = 4) and qubit sites (d = 2).

A site with a meter carries one system qubit (Pauli operators sigma_a) and the meter
qubit attached to it (Pauli operators tau_a). The local basis is the tensor
product |s>_sys (x) |m>_meter in numpy ``kron`` order, with up = 0 and down = 1:

    index   label         system   meter
    0       'up_up'       up       up
    1       'up_down'     up       down
    2       'down_up'     down     up
    3       'down_down'   down     down

so every local operator is ``np.kron(system_op, meter_op)`` and sigma_z|up> = +|up>
(the same convention as tenpy's ``SpinHalfSite``). This ordering is fixed here and
nowhere else; ``exact.py`` uses the same ordering for its dense register.

The meter Hamiltonian is H_M = (omega_M / 2) tau_z with omega_M > 0, so the meter
ground state is |down> (paper 1, Eq. 8). The system-meter coupling on one site is
written as H_SM = sum_{a,b} K[a, b] sigma_a (x) tau_b with a real 3x3 coupling
matrix K (see ``sampling.py`` for the ensembles of papers 1 and 2).

Merging system qubit i and meter i into one site keeps a nearest-neighbour system
Hamiltonian nearest-neighbour: all meter terms are on-site.

A site without a meter (meters on the last k sites only, paper 2) is a plain qubit site
(d = 2, tenpy's ``SpinHalfSite``: same Pauli names, up = 0). It is the merged site with
its meter left out: a meter that is not coupled has no Hamiltonian and stays in |down>,
so the state of the chain lies in the subspace where that meter is down. ``exact.py``
keeps a meter qubit on every site; ``site_embedding`` maps a qubit site into its basis.
"""

from __future__ import annotations

import numpy as np
from tenpy.linalg import np_conserved as npc
from tenpy.networks.site import Site, SpinHalfSite

PAULI: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
AXES = ("X", "Y", "Z")  # index a = 0, 1, 2 of the coupling matrix K[a, b]
UP, DOWN = 0, 1
STATE_LABELS = ("up_up", "up_down", "down_up", "down_down")  # (system, meter)
INITIAL_LABEL = "up_down"  # system spin up, meter in its ground state |down>
QUBIT_INITIAL_LABEL = "up"  # system spin up on a qubit site (no meter)

# Operator names. The system Paulis carry the names of tenpy's SpinHalfSite, so that a
# system Hamiltonian written with these names acts identically on qubit and merged sites.
SYSTEM_OP_NAMES = {"X": "Sigmax", "Y": "Sigmay", "Z": "Sigmaz"}
METER_OP_NAMES = {"X": "Taux", "Y": "Tauy", "Z": "Tauz"}


def local_op(system: str, meter: str) -> np.ndarray:
    """Return the 4x4 operator sigma_system (x) tau_meter, e.g. ``local_op('X', 'I')``."""
    return np.kron(PAULI[system], PAULI[meter])


def _meter_ket_bra(out: int, inp: int) -> np.ndarray:
    """Return 1_sys (x) |out><inp|_meter."""
    m = np.zeros((2, 2), dtype=complex)
    m[out, inp] = 1.0
    return np.kron(PAULI["I"], m)


# Kraus operators of the meter reset R[rho] = Tr_meter[rho] (x) |down><down|:
#   K_keep = 1 (x) |down><down|   (outcome "down", nothing to do)
#   K_flip = 1 (x) |down><up|     (outcome "up", followed by tau_x)
# sum_k K_k^dagger K_k = 1. Applying them with Born-rule probabilities is the
# measure-and-reset unravelling used by the trajectory simulations.
RESET_KEEP = _meter_ket_bra(DOWN, DOWN)
RESET_FLIP = _meter_ket_bra(DOWN, UP)
METER_UP_PROJECTOR = _meter_ket_bra(UP, UP)


def onsite_meter_hamiltonian(omega_M: float, K: np.ndarray) -> np.ndarray:
    """On-site meter part of the collision Hamiltonian on one merged site.

    h = (omega_M / 2) 1 (x) tau_z + sum_{a,b} K[a, b] sigma_a (x) tau_b   (4x4)

    Paper 1, Eqs. (23)-(24) for K[:, x] = (gamma/2) n, paper 2, Eqs. (1)-(2) for
    K = gamma diag(w). System terms of H_S are not included.
    """
    K = np.asarray(K, dtype=float)
    if K.shape != (3, 3):
        raise ValueError(f"coupling matrix must have shape (3, 3), got {K.shape}")
    if omega_M < 0:
        raise ValueError(f"meter splitting must be non-negative, got {omega_M}")
    h = 0.5 * omega_M * local_op("I", "Z")
    for a, pa in enumerate(AXES):
        for b, pb in enumerate(AXES):
            h = h + K[a, b] * local_op(pa, pb)
    return h


class MergedSite(Site):
    """tenpy site for one system qubit and its meter qubit (d = 4, no conserved charges).

    Operators: ``Sigmax, Sigmay, Sigmaz`` (system Paulis), ``Taux, Tauy, Tauz`` (meter
    Paulis), ``PmeterUp`` (projector on meter up), ``ResetKeep`` and ``ResetFlip`` (the
    two Kraus operators of the meter reset, see ``RESET_KEEP`` and ``RESET_FLIP``).
    No charges are conserved: the random coupling directions break all symmetries.
    """

    def __init__(self) -> None:
        leg = npc.LegCharge.from_trivial(4)
        ops = {}
        for p in AXES:
            ops[SYSTEM_OP_NAMES[p]] = local_op(p, "I")
            ops[METER_OP_NAMES[p]] = local_op("I", p)
        ops["PmeterUp"] = METER_UP_PROJECTOR
        ops["ResetKeep"] = RESET_KEEP
        ops["ResetFlip"] = RESET_FLIP
        super().__init__(leg, list(STATE_LABELS), sort_charge=False, **ops)

    def __repr__(self) -> str:
        return "MergedSite()"


def qubit_site() -> SpinHalfSite:
    """tenpy site of a system qubit without a meter (d = 2): ``SpinHalfSite``, no conserved charges.

    Its Paulis carry the names ``SYSTEM_OP_NAMES`` and its basis is (up, down), as the system
    factor of ``MergedSite``. No charges: the random coupling directions break all symmetries.
    """
    return SpinHalfSite(conserve=None)


def protocol_sites(N: int, meter_sites: tuple[int, ...]) -> list[Site]:
    """Sites of the chain in MPS order: ``MergedSite`` (d = 4) where a meter is attached, ``qubit_site`` (d = 2) elsewhere."""
    if len(set(meter_sites)) != len(meter_sites) or not all(0 <= j < N for j in meter_sites):
        raise ValueError(f"invalid meter sites {meter_sites} for N = {N}")
    return [MergedSite() if j in meter_sites else qubit_site() for j in range(N)]


def initial_labels(site_list: list[Site]) -> list[str]:
    """State labels of the initial product state: system spin up on every site, meter (if any) in |down>."""
    return [INITIAL_LABEL if isinstance(s, MergedSite) else QUBIT_INITIAL_LABEL for s in site_list]


def site_embedding(site: Site) -> np.ndarray:
    """Isometry (4, d) from the local space of a site to the system (x) meter space of ``exact.py``.

    Identity for a ``MergedSite``; |s> -> |s>_sys (x) |down>_meter for a qubit site (merged index 2 s + 1).
    """
    if isinstance(site, MergedSite):
        return np.eye(4, dtype=complex)
    if not isinstance(site, SpinHalfSite) or site.dim != 2:
        raise ValueError(f"expected a MergedSite or a qubit site, got {site!r}")
    E = np.zeros((4, 2), dtype=complex)
    E[2 * UP + DOWN, UP] = 1.0
    E[2 * DOWN + DOWN, DOWN] = 1.0
    return E
