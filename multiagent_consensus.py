"""
multiagent_consensus.py
=======================
Distributed almost-global attitude synchronization for N rigid bodies
on the product manifold SO(3)^N.

Problem Statement
-----------------
N agents, each with configuration R_i in SO(3) and angular velocity
omega_i in R^3, communicate over a graph G = (V, E) with adjacency
matrix A = [a_{ij}].

Goal: design distributed control laws u_i based only on relative
attitude measurements (R_i R_j^T for neighbors j in N_i) such that:

    lim_{t->inf} ||log(R_i R_j^T)|| = 0  for all i, j

Synchronization Potential
--------------------------
The global potential function on SO(3)^N:

    Psi({R_i}) = sum_{(i,j) in E} a_{ij} * Phi(R_i R_j^T)

where Phi : SO(3) -> R_+ is a Morse function with:
    Phi(R) = tr(I_3 - R) = 2(1 - cos(theta))
    grad_R Phi(R) = vee(R - R^T)

The synchronized manifold {R_1 = ... = R_N} is the global minimum of Psi.

Distributed Control Law
------------------------
For agent i:

    u_i = -k_s * sum_{j in N_i} a_{ij} * grad_{R_i} Phi(R_i R_j^T)
          - k_d * omega_i

where grad_{R_i} Phi(R_i R_j^T) = vee(e_ij - e_ij^T), e_ij = R_i R_j^T.

This is the negative gradient flow of Psi on SO(3)^N:

    dot{R_i} = -k_s * grad_{R_i} Psi

plus damping injection -k_d * omega_i for momentum dissipation.

Convergence Analysis
--------------------
Lyapunov function: V = Psi + sum_i (1/2) omega_i^T II_i omega_i

dot{V} = -k_d sum_i ||omega_i||^2 - 2k_s Psi + O(||omega||^2)
       <= -min(k_d, 2k_s) * V  (near synchronized manifold)

Critical points of Psi on SO(3)^N correspond to balanced configurations
where each agent's weighted relative rotation sums to zero in the Lie algebra.

For a connected graph, the synchronized set {R_1 = ... = R_N} is the unique
stable critical point. All others are unstable saddle points (measure zero).

Leader-Follower Extension
--------------------------
If agent 1 is a leader with prescribed trajectory R_1(t):
    - Leader runs: u_1 from external trajectory planning
    - Followers run: distributed consensus + leader attraction term
    - The group tracks the leader almost globally

References
----------
Sarlette, A., Sepulchre, R. & Leonard, N.E. (2009).
  Autonomous rigid body attitude synchronization. Automatica, 45, 572-577.

Tron, R., Afsari, B. & Vidal, R. (2012).
  Intrinsic consensus on SO(3) with almost-global convergence. IEEE CDC.

Dorfler, F. & Bullo, F. (2014).
  Synchronization in complex networks of phase oscillators: A survey.
  Automatica, 50(6), 1539-1564.
"""

import numpy as np
from numpy.linalg import norm
import networkx as nx
from .lie_group_utils import (
    hat, vee, expSO3, logSO3, project_SO3, random_SO3, morse_function_SO3
)
from .agles_pid import RigidBodySO3


class ConsensusGraph:
    """
    Graph structure for multi-agent attitude synchronization.

    Parameters
    ----------
    N : int -- number of agents
    graph_type : str -- 'complete', 'ring', 'star', 'random', 'custom'
    edge_weight : float -- uniform edge weight a_{ij}
    adjacency : ndarray, shape (N, N) -- custom adjacency matrix
    rng_seed : int -- for random graphs
    p_erdos_renyi : float -- connection probability for random graph
    """

    def __init__(self, N, graph_type='complete', edge_weight=1.0,
                 adjacency=None, rng_seed=0, p_erdos_renyi=0.5):
        self.N = N
        self.edge_weight = edge_weight

        if adjacency is not None:
            self.A = np.array(adjacency, dtype=float)
        elif graph_type == 'complete':
            self.A = edge_weight * (np.ones((N, N)) - np.eye(N))
        elif graph_type == 'ring':
            self.A = np.zeros((N, N))
            for i in range(N):
                self.A[i, (i+1) % N] = edge_weight
                self.A[(i+1) % N, i] = edge_weight
        elif graph_type == 'star':
            self.A = np.zeros((N, N))
            for i in range(1, N):
                self.A[0, i] = edge_weight
                self.A[i, 0] = edge_weight
        elif graph_type == 'random':
            rng = np.random.default_rng(rng_seed)
            while True:
                adj = (rng.random((N, N)) < p_erdos_renyi).astype(float)
                adj = np.triu(adj, 1)
                adj = adj + adj.T
                np.fill_diagonal(adj, 0)
                G = nx.from_numpy_array(adj)
                if nx.is_connected(G):
                    self.A = adj * edge_weight
                    break
        else:
            raise ValueError(f"Unknown graph_type: {graph_type}")

        # Graph Laplacian L = D - A
        D = np.diag(self.A.sum(axis=1))
        self.L = D - self.A

        # Verify connectivity
        G = nx.from_numpy_array(self.A)
        self.is_connected = nx.is_connected(G)
        self.algebraic_connectivity = sorted(np.linalg.eigvalsh(self.L))[1]

    def neighbors(self, i):
        """Return list of neighbor indices for agent i."""
        return [j for j in range(self.N) if self.A[i, j] > 0]


class DistributedAttitudeConsensus:
    """
    Distributed attitude synchronization protocol for N agents on SO(3).

    Each agent runs a local control law based on relative attitude
    measurements from its graph neighbors.

    Parameters
    ----------
    II : ndarray, shape (3, 3) -- inertia tensor (same for all agents)
    graph : ConsensusGraph
    ks : float -- synchronization gain
    kd : float -- damping gain
    leader_id : int or None -- if set, agent leader_id tracks external reference
    """

    def __init__(self, II, graph, ks=2.0, kd=1.5, leader_id=None):
        self.II = np.array(II, dtype=float)
        self.II_inv = np.linalg.inv(self.II)
        self.graph = graph
        self.ks = ks
        self.kd = kd
        self.N = graph.N
        self.leader_id = leader_id

    def consensus_potential(self, Rs):
        """
        Global synchronization potential Psi = sum_{(i,j)} a_ij Phi(R_i R_j^T).

        Parameters
        ----------
        Rs : list of ndarray, shape (3,3) -- agent rotations

        Returns
        -------
        Psi : float
        """
        Psi = 0.0
        A = self.graph.A
        N = self.N
        for i in range(N):
            for j in range(i+1, N):
                if A[i, j] > 0:
                    e_ij = Rs[i] @ Rs[j].T
                    phi, _ = morse_function_SO3(e_ij)
                    Psi += A[i, j] * phi
        return Psi

    def compute_control(self, i, Rs, omegas, R_leader=None, omega_leader=None,
                        dot_omega_leader=None, k_leader=1.0):
        """
        Compute control torque for agent i.

        Parameters
        ----------
        i : int -- agent index
        Rs : list of ndarray (3,3) -- all agent rotations
        omegas : list of ndarray (3,) -- all agent angular velocities
        R_leader : ndarray (3,3) or None -- leader reference
        omega_leader : ndarray (3,) or None
        dot_omega_leader : ndarray (3,) or None
        k_leader : float -- leader attraction gain

        Returns
        -------
        u_i : ndarray (3,)
        """
        A = self.graph.A
        neighbors = self.graph.neighbors(i)

        # Consensus torque: negative gradient of Psi w.r.t. R_i
        u_sync = np.zeros(3)
        for j in neighbors:
            e_ij = Rs[i] @ Rs[j].T
            _, grad_phi = morse_function_SO3(e_ij)
            u_sync -= A[i, j] * grad_phi

        # Damping
        u_damp = -self.kd * (self.II @ omegas[i])

        u = self.ks * u_sync + u_damp

        # Leader tracking term (for leader-follower)
        if self.leader_id is not None and R_leader is not None:
            e_lead = Rs[i] @ R_leader.T
            _, grad_lead = morse_function_SO3(e_lead)
            u_lead_sync = -k_leader * grad_lead
            u_lead_damp = -self.kd * (self.II @ (omegas[i] - omega_leader))
            u += u_lead_sync + u_lead_damp

        return u

    def synchronization_metric(self, Rs):
        """
        Measure of synchronization: normalized sum of pairwise distances.

            S = (1 / C(N,2)) sum_{i<j} ||log(R_i R_j^T)||

        S = 0 iff all agents are synchronized.

        Parameters
        ----------
        Rs : list of ndarray

        Returns
        -------
        S : float (in [0, pi])
        """
        N = self.N
        total = 0.0
        count = 0
        for i in range(N):
            for j in range(i+1, N):
                total += norm(logSO3(Rs[i] @ Rs[j].T))
                count += 1
        return total / max(count, 1)


def simulate_multiagent_consensus(II, N, ks, kd, graph_type='complete',
                                   R0_list=None, omega0_list=None,
                                   T_sim=10.0, dt=0.01,
                                   leader_trajectory=None,
                                   edge_weight=1.0, rng_seed=42):
    """
    Simulate N-agent attitude consensus on SO(3).

    Parameters
    ----------
    II : ndarray (3,3) -- common inertia tensor
    N : int -- number of agents
    ks, kd : float -- synchronization and damping gains
    graph_type : str
    R0_list : list of ndarray (3,3) or None (random initial conditions)
    omega0_list : list of ndarray (3,) or None
    T_sim : float
    dt : float
    leader_trajectory : dict or None
        If provided: {'R_func': callable, 'omega_func': callable, 'leader_id': int}
    edge_weight : float
    rng_seed : int

    Returns
    -------
    results : dict
    """
    rng = np.random.default_rng(rng_seed)

    # Build graph
    graph = ConsensusGraph(N, graph_type=graph_type, edge_weight=edge_weight,
                            rng_seed=rng_seed)

    # Initialize agents
    if R0_list is None:
        R0_list = [random_SO3(rng) for _ in range(N)]
    if omega0_list is None:
        omega0_list = [rng.standard_normal(3) * 0.2 for _ in range(N)]

    plants = [RigidBodySO3(II, R0_list[i], omega0_list[i]) for i in range(N)]

    leader_id = None
    if leader_trajectory is not None:
        leader_id = leader_trajectory.get('leader_id', 0)

    controller = DistributedAttitudeConsensus(
        II, graph, ks, kd, leader_id=leader_id)

    M = int(T_sim / dt)
    ts = np.linspace(0, T_sim, M)

    sync_metrics = []
    psi_history = []
    all_Rs = [[] for _ in range(N)]
    all_omegas = [[] for _ in range(N)]

    for t in ts:
        Rs = [p.R.copy() for p in plants]
        omegas = [p.omega.copy() for p in plants]

        # Leader reference
        R_lead = omega_lead = d_omega_lead = None
        if leader_trajectory is not None:
            R_lead = leader_trajectory['R_func'](t)
            omega_lead = leader_trajectory.get('omega_func',
                                                lambda t: np.zeros(3))(t)

        # Compute and apply control for each agent
        for i in range(N):
            if leader_id is not None and i == leader_id:
                # Leader follows its prescribed trajectory
                u_i = np.zeros(3)  # leader controlled externally
            else:
                u_i = controller.compute_control(
                    i, Rs, omegas, R_lead, omega_lead)
            plants[i].step(u_i, dt=dt)

        # Record
        for i in range(N):
            all_Rs[i].append(plants[i].R.copy())
            all_omegas[i].append(plants[i].omega.copy())

        sync = controller.synchronization_metric([p.R for p in plants])
        psi = controller.consensus_potential([p.R for p in plants])
        sync_metrics.append(sync)
        psi_history.append(psi)

    return {
        't': ts,
        'R': [np.array(all_Rs[i]) for i in range(N)],
        'omega': [np.array(all_omegas[i]) for i in range(N)],
        'sync_metric': np.array(sync_metrics),
        'psi': np.array(psi_history),
        'graph': graph,
        'algebraic_connectivity': graph.algebraic_connectivity,
    }
