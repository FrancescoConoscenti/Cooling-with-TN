"""Tensor-network simulation of randomized meter-qubit cooling of many-body systems.

Modules:
    sites      merged system+meter site (d = 4), local operators, reset Kraus operators
    models     system Hamiltonians H_S as Pauli-term lists; tenpy models on qubit or merged sites
    sampling   random meter splittings and coupling ensembles, seeded generators
    exact      dense simulator for validation (N <= 6) and exact single-qubit results
    rates      rate (cascade) model: populations of the energy levels as a Markov chain per collision
    reference  E0, spectral gap and ||H_S|| from exact diagonalization and DMRG
    protocol   MPS trajectories: collision model on merged sites, TEBD per collision, measure-and-reset
"""

__version__ = "0.1.0"
