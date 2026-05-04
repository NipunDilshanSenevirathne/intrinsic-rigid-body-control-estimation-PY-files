"""
geometric-control-lie-groups
=============================
Next-generation geometric control, estimation, and multi-agent coordination
for rigid-body systems on Lie groups.

Modules
-------
lie_group_utils       Core SO(3), SE(3) geometric operations
agles_pid             Baseline AGLES-PID (Maithripala & Berg 2015)
adaptive_agles_pid    Adaptive extension with online inertia estimation
geometric_mpc         Riemannian NMPC on SO(3)/SE(3)
invariant_ukf         Left-Invariant Unscented Kalman Filter on SO(3)
port_hamiltonian      Port-Hamiltonian IDA-PBC energy-shaping control
multiagent_consensus  Distributed attitude synchronization on SO(3)^N
"""

from .lie_group_utils import (
    hat, vee, expSO3, logSO3, expSE3, logSE3,
    adjSO3, adSO3, coadSO3, adjSE3, adSE3, coadSE3,
    project_SO3, geodesic_distance_SO3, morse_function_SO3,
    inertia_tensor_SO3, inertia_tensor_SE3,
    momentum_SO3, momentum_SE3,
    rk4_SO3, rk4_SE3,
    frechet_mean_SO3, random_SO3, random_SE3
)

from .agles_pid import (
    AGLES_PID_SO3,
    RigidBodySO3,
    simulate_agles_pid
)

from .adaptive_agles_pid import (
    AdaptiveAGLES_PID_SO3,
    inertia_from_params,
    params_from_inertia,
    regressor_matrix,
    simulate_adaptive_agles_pid
)

from .invariant_ukf import (
    LI_UKF_SO3,
    DEKF_SO3,
    simulate_ukf_vs_dekf
)

from .geometric_mpc import (
    GeometricMPC_SO3,
    simulate_geometric_mpc
)

from .port_hamiltonian import (
    LiePoisson_SO3,
    PortHamiltonian_SO3,
    IDA_PBC_SO3,
    simulate_port_hamiltonian
)

from .multiagent_consensus import (
    ConsensusGraph,
    DistributedAttitudeConsensus,
    simulate_multiagent_consensus
)

__version__ = "2.0.0"
__author__ = "Geometric Control Research Group"
