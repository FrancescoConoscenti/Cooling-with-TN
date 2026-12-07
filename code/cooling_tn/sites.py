"""Merged system + meter site of local dimension d = 4.

Each site of the chain carries one system qubit (Pauli operators sigma_a) and the
meter qubit attached to it (Pauli operators tau_a). The local basis is the tensor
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
"""

from __future__ import annotations

import numpy as np
from tenpy.linalg import np_conserved as npc
from tenpy.networks.site import Site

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
