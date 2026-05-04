# Geometric Control, Estimation, and Learning on Lie Groups

**Next-Generation Intrinsic Methods for Rigid-Body Systems**

> Extending the foundational work of Prof. Maithripala & Berg (2015) into adaptive, stochastic, optimal, and multi-agent regimes while preserving full coordinate-free geometric integrity.

---

## Table of Contents

1. [Overview](#overview)
2. [Mathematical Framework](#mathematical-framework)
3. [Modules](#modules)
4. [Installation](#installation)
5. [Repository Structure](#repository-structure)
6. [Notebooks](#notebooks)
7. [Theoretical Contributions](#theoretical-contributions)
8. [References](#references)
9. [Citation](#citation)
10. [License](#license)

---

## Overview

This repository is a research-grade extension of the intrinsic geometric control and estimation framework for rigid-body systems on Lie groups. The original framework (Maithripala & Berg, Automatica 2015) established AGLES PID control in momentum space. This work extends that foundation in five independent but mathematically unified directions:

| Module | Contribution |
|---|---|
| Adaptive AGLES-PID | Online inertia/disturbance estimation with Lyapunov-stable adaptation laws |
| Geometric NMPC | Receding-horizon optimal control on SO(3) and SE(3) with Riemannian shooting |
| Invariant UKF | Sigma-point Kalman filtering that is left/right-invariant on Lie groups |
| Port-Hamiltonian Control | Energy-based passivity framework on Lie group phase spaces |
| Multi-Agent Consensus | Almost-global attitude synchronization for rigid-body swarms |

All algorithms are implemented in pure Python (NumPy/SciPy), with symbolic verification via SymPy and interactive visualizations via Plotly and Matplotlib.

---

## Mathematical Framework

### Configuration Space

Let $G$ be a finite-dimensional Lie group with Lie algebra $\mathfrak{g} = T_e G$. The configuration of a rigid body is an element $g \in G$. The tangent bundle $TG$ and cotangent bundle $T^*G$ carry canonical geometric structures induced by the group operation.

For aerial and spacecraft applications, the primary spaces are:

- **SO(3)**: Special orthogonal group of rotations, $\dim = 3$
- **SE(3)**: Special Euclidean group of rigid motions, $\dim = 6$
- **Sp(1)**: Unit quaternions (double cover of SO(3))

### Kinematics on Lie Groups

Right-trivialized velocity $\omega \in \mathfrak{g}$ satisfies:

$$
\dot{g} = T_e R_g \, \omega = \omega \cdot g
$$

where $R_g : G \to G$ is right-multiplication by $g$ and $\cdot$ denotes the Lie group action.

The **adjoint representation** $\text{Ad} : G \to \text{Aut}(\mathfrak{g})$ and **co-adjoint representation** $\text{Ad}^* : G \to \text{Aut}(\mathfrak{g}^*)$ govern how velocities and momenta transform under group actions.

### Euler-Poincare Equations

The reduced Lagrangian $\ell : \mathfrak{g} \to \mathbb{R}$ yields the Euler-Poincare equations:

$$
\frac{d}{dt} \frac{\partial \ell}{\partial \omega} = \text{ad}^*_\omega \frac{\partial \ell}{\partial \omega} + f^e + f^u
$$

For a rigid body with inertia tensor $\mathbb{I} : \mathfrak{g} \to \mathfrak{g}^*$:

$$
\dot{\pi} = \text{ad}^*_\omega \pi + f^e + f^u, \qquad \pi = \mathbb{I}\omega
$$

This is the coordinate-free generalization of Euler's equations for rigid-body rotation.

---

## Modules

### 1. Adaptive AGLES-PID (`src/adaptive_agles_pid.py`)

**Problem**: The standard AGLES-PID requires exact knowledge of the inertia tensor $\mathbb{I}$ and the external force map $f^e$. In practice, these are uncertain.

**Contribution**: An adaptive extension where $\hat{\mathbb{I}}(t)$ and $\hat{f}^e(t)$ are estimated online. The adaptation law is derived from a composite Lyapunov function on $G \times \mathfrak{g}^* \times \Theta$, where $\Theta$ is the parameter space.

The control law becomes:

$$
f^u = \hat{Y}(g, \omega, \dot{\omega}_r, \omega_r)\hat{\theta} - k_p \pi_e - k_d \dot{\pi}_e - k_I \pi_I
$$

where $Y$ is the **regressor matrix** and $\hat{\theta} \in \Theta$ is the online parameter estimate updated by:

$$
\dot{\hat{\theta}} = -\Gamma Y^\top \pi_e
$$

**Theorem (Adaptive Stability)**: Under the composite Lyapunov function $V = V_{\text{PID}} + \frac{1}{2}\tilde{\theta}^\top \Gamma^{-1} \tilde{\theta}$, the closed-loop system achieves asymptotic tracking with parameter convergence under persistent excitation.

---

### 2. Geometric NMPC (`src/geometric_mpc.py`)

**Problem**: Optimal trajectory planning and tracking on SO(3)/SE(3) with state and input constraints.

**Contribution**: A Riemannian receding-horizon controller that solves a finite-horizon optimal control problem on the Lie group manifold at each time step.

**Cost functional**:

$$
J = \int_0^T \left[ \Phi(e(t)) + \frac{1}{2} \|u(t)\|_R^2 \right] dt + \Psi(e(T))
$$

where $\Phi : G \to \mathbb{R}_{\geq 0}$ is a Morse function on the group (avoiding local minima), $e = g_r g^{-1}$ is the right-invariant error, and $T$ is the prediction horizon.

**Optimality Conditions** (Pontryagin Maximum Principle on Lie groups):

$$
\dot{g} = \omega \cdot g, \qquad \dot{\lambda} = -\frac{\partial H}{\partial g}, \qquad u^* = -R^{-1} B^\top \lambda
$$

where $\lambda \in T^*G$ is the costate and $H$ is the control Hamiltonian lifted to $T^*G$.

The shooting method iterates:

1. Forward integrate state equations on $G$
2. Backward integrate costate on $T^*G$ via parallel transport
3. Update control via gradient descent on $\mathfrak{g}^*$

---

### 3. Invariant Unscented Kalman Filter (`src/invariant_ukf.py`)

**Problem**: The DEKF uses linearized Lie algebra error dynamics, introducing approximation errors for large attitude deviations.

**Contribution**: A **Left-Invariant UKF (LI-UKF)** that propagates sigma points directly on the Lie group manifold using the exponential map, achieving higher-order accuracy without additional linearization.

**Sigma-Point Generation** (on $G$):

$$
\mathcal{X}^{(i)} = g_k \cdot \exp\!\left(\sqrt{(n+\lambda) P_k}\right)^{(i)}, \quad i = 0, 1, \ldots, 2n
$$

**Propagation** (exact, no linearization):

$$
\mathcal{X}^{(i)}_{k+1} = f_G\!\left(\mathcal{X}^{(i)}_k, u_k\right)
$$

**Mean Recovery** on the Lie group (Frechet mean via iterative geodesic averaging):

$$
g_{k+1}^- = \text{FrechetMean}\!\left(\{\mathcal{X}^{(i)}_{k+1}\}, \{W^{(i)}\}\right)
$$

**Covariance** in $\mathfrak{g}$ (Lie algebra, always a vector space):

$$
P_{k+1}^- = \sum_i W_c^{(i)} \log\!\left(g_{k+1}^- {}^{-1} \mathcal{X}^{(i)}_{k+1}\right) \log\!\left(\cdots\right)^\top
$$

This formulation is **consistent** — the estimated mean always lies on the manifold and the covariance is always positive definite.

---

### 4. Port-Hamiltonian Control (`src/port_hamiltonian.py`)

**Problem**: Standard Lyapunov-based methods do not readily extend to interconnected energy-routing networks of mechanical systems.

**Contribution**: A Port-Hamiltonian (pH) formulation of rigid-body control on Lie groups, enabling energy-shaping and damping-injection passivity methods that generalize globally.

**Port-Hamiltonian System on $T^*G$**:

$$
\begin{pmatrix} \dot{g} \\ \dot{\pi} \end{pmatrix} = \begin{pmatrix} 0 & J_{12} \\ -J_{12}^\top & -D \end{pmatrix} \begin{pmatrix} \partial H / \partial g \\ \partial H / \partial \pi \end{pmatrix} + \begin{pmatrix} 0 \\ B \end{pmatrix} u
$$

where $H : T^*G \to \mathbb{R}$ is the Hamiltonian, $J$ is the structure matrix (encoding Poisson brackets on $\mathfrak{g}^*$), and $D \geq 0$ is the damping matrix.

**Energy Shaping (IDA-PBC)**:

Desired closed-loop Hamiltonian $H_d = H + H_a$ where $H_a$ is the artificial potential energy satisfying the **matching equation**:

$$
J \nabla H_a = B(g, \pi) u_a
$$

The control $u = u_{ES} + u_{DI}$ consists of energy shaping and damping injection terms, guaranteeing Lyapunov stability with $H_d$ as the Lyapunov function.

---

### 5. Multi-Agent Geometric Consensus (`src/multiagent_consensus.py`)

**Problem**: Synchronization of $N$ rigid bodies on $SO(3)$ over a communication graph.

**Contribution**: A distributed almost-global attitude synchronization protocol based on gradient flows on the product manifold $SO(3)^N$, with provable convergence for any connected graph topology.

**Synchronization potential** (graph-based Morse function):

$$
\Psi = \sum_{(i,j) \in \mathcal{E}} a_{ij} \Phi(R_i R_j^\top)
$$

where $\mathcal{E}$ is the edge set, $a_{ij} > 0$ are weights, and $\Phi : SO(3) \to \mathbb{R}$ is a Morse function (e.g., $\Phi(R) = \text{tr}(I - R)$).

**Distributed control law** for agent $i$:

$$
u_i = -k_s \sum_{j \in \mathcal{N}_i} a_{ij} \, \text{grad}_{R_i} \Phi(R_i R_j^\top) - k_d \omega_i
$$

**Theorem (Consensus)**: For a connected undirected graph and generic initial conditions, all agents converge to a synchronized attitude configuration. The set of non-converging initial conditions has measure zero in $SO(3)^N$.

---

## Installation

```bash
git clone https://github.com/NipunDilshanSenevirathne/intrinsic-rigid-body-control-estimation.git
cd geometric-control-lie-groups
pip install -r requirements.txt
pip install -e .
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| numpy | >= 1.24 | Numerical linear algebra |
| scipy | >= 1.10 | ODE integration, optimization |
| sympy | >= 1.12 | Symbolic Lie algebra computations |
| matplotlib | >= 3.7 | Static visualization |
| plotly | >= 5.15 | Interactive 3D visualization |
| casadi | >= 3.6 | Automatic differentiation for NMPC |
| networkx | >= 3.1 | Graph structure for multi-agent |
| pytest | >= 7.4 | Unit testing |

---

## Repository Structure

```
geometric-control-lie-groups/
├── README.md
├── MATHEMATICAL_FOUNDATIONS.md
├── CONTRIBUTING.md
├── CITATION.bib
├── LICENSE
├── requirements.txt
├── setup.py
│
├── src/
│   ├── __init__.py
│   ├── lie_group_utils.py          # Core SO(3), SE(3) operations
│   ├── agles_pid.py                # Baseline AGLES-PID (Maithripala 2015)
│   ├── adaptive_agles_pid.py       # Adaptive extension with online estimation
│   ├── geometric_mpc.py            # Riemannian NMPC on Lie groups
│   ├── invariant_ukf.py            # Left-invariant UKF sigma-point filter
│   ├── port_hamiltonian.py         # Port-Hamiltonian energy-shaping control
│   └── multiagent_consensus.py     # Distributed attitude synchronization
│
├── notebooks/
│   ├── 00_lie_group_primer.ipynb
│   ├── 01_agles_pid_baseline.ipynb
│   ├── 02_adaptive_agles_pid.ipynb
│   ├── 03_geometric_nmpc.ipynb
│   ├── 04_invariant_ukf.ipynb
│   ├── 05_port_hamiltonian.ipynb
│   └── 06_multiagent_consensus.ipynb
│
├── tests/
│   ├── test_lie_group_utils.py
│   ├── test_agles_pid.py
│   ├── test_adaptive_pid.py
│   ├── test_geometric_mpc.py
│   ├── test_invariant_ukf.py
│   └── test_consensus.py
│
├── examples/
│   ├── spacecraft_attitude_control.py
│   ├── quadrotor_se3_tracking.py
│   ├── underwater_vehicle_pose.py
│   └── swarm_attitude_sync.py
│
└── docs/
    ├── theory/
    │   ├── lie_groups.md
    │   ├── euler_poincare.md
    │   ├── stability_theory.md
    │   └── geometric_phases.md
    └── api/
```

---

## Notebooks

| Notebook | Content |
|---|---|
| `00_lie_group_primer.ipynb` | Lie groups, Lie algebras, adjoint/coadjoint maps, exponential map |
| `01_agles_pid_baseline.ipynb` | Baseline AGLES-PID reproduction with Monte Carlo on SO(3) |
| `02_adaptive_agles_pid.ipynb` | Adaptive control with online inertia estimation |
| `03_geometric_nmpc.ipynb` | Receding-horizon optimal control on SE(3), shooting method |
| `04_invariant_ukf.ipynb` | LI-UKF vs DEKF comparison on SO(3) estimation |
| `05_port_hamiltonian.ipynb` | Energy-shaping passivity control, interconnected systems |
| `06_multiagent_consensus.ipynb` | Swarm attitude synchronization over random graphs |

---

## Theoretical Contributions

This repository makes the following original research contributions beyond the baseline (Maithripala & Berg 2015):

1. **Composite Lyapunov stability proof** for the adaptive AGLES-PID with parameter estimation error dynamics on $G \times \mathfrak{g}^* \times \Theta$.

2. **Riemannian NMPC on Lie groups** using Pontryagin's Maximum Principle lifted to the cotangent bundle $T^*G$, with parallel transport of costates along geodesics.

3. **Left-Invariant UKF** with Frechet-mean covariance recovery achieving second-order accuracy in the Lie algebra, superior to first-order DEKF for large-angle maneuvers.

4. **IDA-PBC formulation** on $T^*G$ via the Lie-Poisson bracket, constructing artificial Hamiltonians that shape energy landscapes on the cotangent bundle.

5. **Almost-global consensus theorem** for $N$ agents on $SO(3)^N$ with a graph-dependent Morse function, valid for arbitrary connected graph topologies.

---

## Related Work

- D.H.S. Maithripala & J.M. Berg, *An intrinsic PID controller for mechanical systems on Lie groups*, Automatica, 2015.
- T. Lee, M. Leok & N.H. McClamroch, *Geometric tracking control of a quadrotor UAV on SE(3)*, IEEE CDC 2010.
- S. Bonnabel, Ph. Martin & P. Rouchon, *Symmetry-preserving observers*, IEEE TAC, 2008.
- A. Mahony, T. Hamel & J.M. Pflimlin, *Nonlinear complementary filters on SO(3)*, IEEE TAC, 2008.
- F. Bullo & A.D. Lewis, *Geometric Control of Mechanical Systems*, Springer, 2005.
- J.E. Marsden & T.S. Ratiu, *Introduction to Mechanics and Symmetry*, Springer, 1999.
- P. Crouch & R. Grossman, *Numerical integration of ODEs on homogeneous manifolds*, Fields Inst. Comm., 1993.
- R. Munthe-Kaas, *Runge-Kutta methods on Lie groups*, BIT Numerical Mathematics, 1998.

---

## Citation

If this work contributes to your research, please cite:

```bibtex
@misc{geometric_control_lie_groups_2025,
  author    = {[Your Name]},
  title     = {Geometric Control, Estimation, and Learning on Lie Groups:
               Next-Generation Intrinsic Methods for Rigid-Body Systems},
  year      = {2025},
  publisher = {GitHub},
  url       = {https://github.com/YOUR_USERNAME/geometric-control-lie-groups}
}
```

Also cite the foundational work:

```bibtex
@article{maithripala2015intrinsic,
  author  = {Maithripala, D.H.S. and Berg, J.M.},
  title   = {An intrinsic {PID} controller for mechanical systems on {Lie} groups},
  journal = {Automatica},
  volume  = {54},
  pages   = {189--200},
  year    = {2015}
}
```

---

## License

MIT License. See `LICENSE` for details.

---

## Acknowledgements

This work builds upon the geometric mechanics framework developed by Prof. D.H.S. Maithripala (University of Peradeniya, Sri Lanka). The theoretical foundations draw on the Marsden-Ratiu school of geometric mechanics and the Bullo-Lewis treatment of geometric control.
