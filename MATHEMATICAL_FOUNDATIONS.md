# Mathematical Foundations

## Geometric Control and Estimation on Lie Groups

This document provides the complete mathematical background underlying all algorithms in this repository.

---

## 1. Lie Groups and Lie Algebras

### 1.1 Definition

A **Lie group** $G$ is a smooth manifold that is also a group, where the group operations (multiplication and inversion) are smooth maps:

$$
\mu : G \times G \to G, \quad (g, h) \mapsto gh
$$
$$
\iota : G \to G, \quad g \mapsto g^{-1}
$$

The **Lie algebra** $\mathfrak{g} = T_e G$ is the tangent space at the identity $e \in G$, equipped with the **Lie bracket** $[\cdot, \cdot] : \mathfrak{g} \times \mathfrak{g} \to \mathfrak{g}$.

### 1.2 Left and Right Translation

For $g \in G$, define:
- **Left translation**: $L_g : G \to G$, $L_g(h) = gh$
- **Right translation**: $R_g : G \to G$, $R_g(h) = hg$

A vector field $X$ on $G$ is **left-invariant** if $TL_g \cdot X(h) = X(gh)$ for all $g, h \in G$.

### 1.3 Exponential Map

The **exponential map** $\exp : \mathfrak{g} \to G$ is defined by $\exp(\xi) = \gamma(1)$, where $\gamma : \mathbb{R} \to G$ is the integral curve of the left-invariant vector field corresponding to $\xi$ with $\gamma(0) = e$.

The **logarithm** $\log : U \subset G \to \mathfrak{g}$ is the local inverse, defined on a neighborhood $U$ of $e$.

### 1.4 Adjoint and Co-adjoint Representations

The **adjoint representation** $\text{Ad} : G \to \text{Aut}(\mathfrak{g})$ is:

$$
\text{Ad}_g = T_e (L_g \circ R_{g^{-1}}) : \mathfrak{g} \to \mathfrak{g}
$$

Its infinitesimal version, the **adjoint action of** $\mathfrak{g}$ on itself:

$$
\text{ad}_\xi \eta = [\xi, \eta] \in \mathfrak{g}
$$

The **co-adjoint representation** $\text{Ad}^* : G \to \text{Aut}(\mathfrak{g}^*)$ is the transpose:

$$
\langle \text{Ad}_g^* \mu, \xi \rangle = \langle \mu, \text{Ad}_g \xi \rangle, \quad \mu \in \mathfrak{g}^*, \xi \in \mathfrak{g}
$$

---

## 2. Special Orthogonal Group SO(3)

### 2.1 Structure

$\text{SO}(3) = \{R \in \mathbb{R}^{3 \times 3} : R^\top R = I_3,\, \det(R) = 1\}$

$\dim(\text{SO}(3)) = 3$, $\mathfrak{so}(3) \cong \mathbb{R}^3$ via the hat map.

### 2.2 Hat Map and Rodrigues Formula

The **hat map** $\widehat{\cdot} : \mathbb{R}^3 \to \mathfrak{so}(3)$:

$$
\hat{\omega} = \begin{pmatrix} 0 & -\omega_3 & \omega_2 \\ \omega_3 & 0 & -\omega_1 \\ -\omega_2 & \omega_1 & 0 \end{pmatrix}
$$

satisfies $\hat{\omega} v = \omega \times v$ for all $v \in \mathbb{R}^3$.

**Rodrigues formula** (exponential map on SO(3)):

$$
\exp(\hat{\omega}) = I_3 + \frac{\sin\theta}{\theta}\hat{\omega} + \frac{1-\cos\theta}{\theta^2}\hat{\omega}^2
$$

where $\theta = \|\omega\|$.

**Logarithm** (principal branch, $\theta \in [0, \pi)$):

$$
\log(R) = \frac{\theta}{2\sin\theta}(R - R^\top), \quad \cos\theta = \frac{\text{tr}(R) - 1}{2}
$$

### 2.3 Lie Bracket and Adjoint

For $\text{SO}(3)$:

$$
[\hat{\omega}_1, \hat{\omega}_2] = \widehat{\omega_1 \times \omega_2}
$$

$$
\text{Ad}_R \omega = R\omega, \quad \text{Ad}_R^* \mu = R\mu \quad (\text{bi-invariant metric})
$$

$$
\text{ad}_\omega \xi = \omega \times \xi = \hat{\omega}\xi, \quad \text{ad}_\omega^* \mu = \omega \times \mu = \hat{\omega}\mu
$$

### 2.4 Riemannian Structure

$\text{SO}(3)$ with the bi-invariant metric $\langle A, B \rangle = \text{tr}(A^\top B)$ is a Riemannian manifold of constant positive curvature.

**Geodesic distance**: $d(R_1, R_2) = \|\log(R_1^\top R_2)\|$

**Frechet mean**: $\bar{R} = \arg\min_{R \in \text{SO}(3)} \sum_i w_i d(R, R_i)^2$

Computed via the iterative algorithm:

$$
R_{k+1} = R_k \exp\!\left(\sum_i w_i \log(R_k^\top R_i)\right)
$$

---

## 3. Special Euclidean Group SE(3)

### 3.1 Structure

$\text{SE}(3) = \text{SO}(3) \ltimes \mathbb{R}^3$ (semidirect product)

Elements as homogeneous matrices:

$$
T = \begin{pmatrix} R & p \\ 0 & 1 \end{pmatrix}, \quad R \in \text{SO}(3),\, p \in \mathbb{R}^3
$$

$\mathfrak{se}(3) \cong \mathbb{R}^6$ via:

$$
\hat{\xi} = \begin{pmatrix} \hat{\omega} & v \\ 0 & 0 \end{pmatrix}, \quad \xi = (v, \omega) \in \mathbb{R}^6
$$

### 3.2 Exponential Map on SE(3)

$$
\exp(\hat{\xi}) = \begin{pmatrix} R & Jv \\ 0 & 1 \end{pmatrix}
$$

where $R = \exp(\hat{\omega})$ and $J = I + \frac{1-\cos\theta}{\theta}\hat{n} + \frac{\theta - \sin\theta}{\theta}\hat{n}^2$ with $n = \omega/\theta$.

### 3.3 Adjoint Representation on SE(3)

$$
\text{Ad}_T = \begin{pmatrix} R & \hat{p}R \\ 0 & R \end{pmatrix} \in \mathbb{R}^{6 \times 6}
$$

$$
\text{ad}_\xi = \begin{pmatrix} \hat{\omega} & \hat{v} \\ 0 & \hat{\omega} \end{pmatrix} \in \mathbb{R}^{6 \times 6}
$$

---

## 4. Euler-Poincare Equations

### 4.1 Variational Derivation

For a left-invariant Lagrangian $L : TG \to \mathbb{R}$ that reduces to $\ell : \mathfrak{g} \to \mathbb{R}$, the **Euler-Poincare equations** are:

$$
\frac{d}{dt}\frac{\partial \ell}{\partial \xi} = \text{ad}_\xi^* \frac{\partial \ell}{\partial \xi} + f^e + f^u
$$

with reconstruction equation $\dot{g} = T_e L_g \xi$.

### 4.2 Rigid Body on SO(3)

For $\ell(\omega) = \frac{1}{2}\omega^\top \mathbb{I}\omega$:

$$
\mathbb{I}\dot{\omega} = \mathbb{I}\omega \times \omega + f^e + f^u
$$

equivalently in momentum form with $\pi = \mathbb{I}\omega$:

$$
\dot{\pi} = \pi \times \mathbb{I}^{-1}\pi + f^e + f^u = -\text{ad}_\omega^* \pi + f^e + f^u
$$

### 4.3 Rigid Body on SE(3)

Generalized inertia $\mathbf{M} = \text{diag}(mI_3, \mathbb{I})$, velocity $\xi = (v, \omega)$, momentum $\mu = \mathbf{M}\xi$:

$$
\dot{\mu} = -\text{ad}_\xi^* \mu + f^e + f^u
$$

where $\text{ad}_\xi^* = -(\text{ad}_\xi)^\top$.

---

## 5. AGLES-PID Control

### 5.1 Configuration Error

The **right-invariant configuration error** $e = g_r g^{-1} \in G$ satisfies:

$$
\dot{e} = \dot{g}_r g^{-1} - g_r g^{-1} \dot{g} g^{-1} = (\xi_r - \text{Ad}_e \xi) \cdot e
$$

The error kinematics in the Lie algebra:

$$
\dot{\xi}_e = \text{Ad}_{e^{-1}}\dot{\xi}_r - \dot{\xi} + \text{ad}_{\xi_e}\text{Ad}_{e^{-1}}\xi_r
$$

### 5.2 Momentum Error

$$
\pi_e = \text{Ad}_{e^{-1}}^* \pi_r - \pi
$$

Closed-loop error dynamics (after control substitution):

$$
\dot{\pi}_e = -k_p \,\text{grad}\,\Phi(e) - k_d \pi_e - k_I \pi_I
$$

This is a linear system in $(\pi_e, \pi_I)$ superimposed on the nonlinear manifold through the gradient term.

### 5.3 Morse Function and Almost-Global Stability

**Definition (Morse function on SO(3))**: A smooth function $\Phi : \text{SO}(3) \to \mathbb{R}_+$ such that:
- $\Phi(I) = 0$ and $\Phi(R) > 0$ for $R \neq I$
- All critical points are nondegenerate (Morse condition)
- The gradient $\text{grad}\,\Phi$ vanishes only at isolated points

**Standard choice**: $\Phi(e) = \text{tr}(I - e)$ with $\text{grad}\,\Phi(e) = \text{vee}(e - e^\top)$.

**Critical points**: $e = I$ (stable minimum), $e \in \{R : \text{tr}(R) = -1\}$ (unstable saddle, measure zero).

**Theorem (AGLES)**: The closed-loop AGLES-PID system with $k_p, k_d, k_I > 0$ and $k_d^2 > 4k_p k_I$ is:
1. **Locally exponentially stable** at the desired trajectory $g = g_r$.
2. **Almost-globally stable**: the basin of attraction excludes only a measure-zero set of initial conditions corresponding to unstable equilibria.

*Proof sketch*: Choose Lyapunov function $V = k_p \Phi(e) + \frac{1}{2}\pi_e^\top \mathbb{I}^{-1}\pi_e + \frac{k_I}{2}\|\pi_I\|^2$. Show $\dot{V} \leq -\alpha V$ near the desired equilibrium and that $\{V = c\}$ for sufficiently small $c$ lies within the basin of the Morse minimum.

---

## 6. Adaptive Extension

### 6.1 Regressor Matrix

For the rigid body with unknown inertia $\theta = \text{vec}(\mathbb{I})$, the regressor $Y(q, \dot{q}, \ddot{q}_r) \in \mathbb{R}^{3 \times 6}$ satisfies:

$$
\mathbb{I}\dot{\omega}_r + \omega \times \mathbb{I}\omega_r = Y(\omega, \omega_r, \dot{\omega}_r)\theta
$$

for all $\mathbb{I}$ and all $\omega, \omega_r, \dot{\omega}_r$.

### 6.2 Composite Lyapunov Function

Define $\tilde{\theta} = \hat{\theta} - \theta$ (parameter error). The composite Lyapunov function:

$$
V_c = k_p \Phi(e) + \frac{1}{2}\pi_e^\top \mathbb{I}^{-1}\pi_e + \frac{k_I}{2}\|\pi_I\|^2 + \frac{1}{2}\tilde{\theta}^\top \Gamma^{-1}\tilde{\theta}
$$

With adaptation law $\dot{\hat{\theta}} = -\Gamma Y^\top \pi_e$:

$$
\dot{V}_c = -k_d \pi_e^\top \mathbb{I}^{-1}\pi_e \leq 0
$$

### 6.3 Persistent Excitation

**Definition**: The reference velocity $\omega_r(t)$ is **persistently exciting** if there exist $T, \alpha_1, \alpha_2 > 0$ such that:

$$
\alpha_1 I \leq \int_t^{t+T} Y^\top(\tau) Y(\tau)\, d\tau \leq \alpha_2 I \quad \forall t \geq 0
$$

**Theorem**: Under persistent excitation, $\tilde{\theta}(t) \to 0$ exponentially.

---

## 7. Left-Invariant UKF

### 7.1 Sigma-Point Generation on SO(3)

The Merwe-Wan sigma points on SO(3):

$$
\mathcal{X}^{(0)} = R, \qquad
\mathcal{X}^{(i)} = R\exp\!\left(\sqrt{(n+\lambda)P}\,e_i\right), \quad i = 1,\ldots,n
$$
$$
\mathcal{X}^{(n+i)} = R\exp\!\left(-\sqrt{(n+\lambda)P}\,e_i\right), \quad i = 1,\ldots,n
$$

where $e_i$ is the $i$-th standard basis vector, $P \in \mathbb{R}^{3\times 3}$ is the covariance in $\mathfrak{so}(3)$, and $\lambda = \alpha^2(n+\kappa) - n$.

### 7.2 Mean Recovery (Frechet Mean)

Given propagated sigma points $\{\mathcal{X}^{(i)}_{k+1}\}$, the **weighted Frechet mean** is:

$$
\bar{R} = \arg\min_{R \in \text{SO}(3)} \sum_i W_m^{(i)} d(R, \mathcal{X}^{(i)})^2
$$

computed iteratively. This ensures $\bar{R} \in \text{SO}(3)$ exactly.

### 7.3 Covariance in the Lie Algebra

$$
P^- = \sum_i W_c^{(i)} \log\!\left(\bar{R}^{-1}\mathcal{X}^{(i)}\right)\log\!\left(\bar{R}^{-1}\mathcal{X}^{(i)}\right)^\top + Q
$$

Since $\log(R)$ takes values in $\mathbb{R}^3$ (via vee), $P^-$ is always a valid positive-definite matrix.

### 7.4 Left-Invariance Property

**Theorem**: The LI-UKF is left-invariant: if the estimate is $(R_\text{est}, P)$, then after left-multiplication by any $h \in \text{SO}(3)$, the filter operates identically on $(hR_\text{est}, P)$.

This follows because:
1. The exponential map is equivariant: $h\exp(\xi) = \exp(\text{Ad}_h\xi) h$
2. The Frechet mean is equivariant under isometries
3. The Lie algebra-based covariance is frame-independent

### 7.5 Comparison with DEKF

| Property | DEKF | LI-UKF |
|---|---|---|
| Accuracy order | First (linearization) | Second (sigma points) |
| Manifold consistency | Only if re-projected | Exact (Frechet mean) |
| Covariance validity | May lose PD | Always PD |
| Computational cost | $O(n^2)$ | $O(n^3)$ per step |
| Large-angle accuracy | Degrades | Maintained |

---

## 8. Port-Hamiltonian Framework

### 8.1 Lie-Poisson Bracket

The **Lie-Poisson bracket** on $\mathfrak{g}^*$:

$$
\{F, G\}_{LP}(\mu) = \left\langle \mu, \left[\frac{\delta F}{\delta \mu}, \frac{\delta G}{\delta \mu}\right]\right\rangle
$$

yields the Lie-Poisson equations $\dot{\mu} = \{\mu, H\}_{LP} = -\text{ad}_{\delta H/\delta\mu}^*\mu$.

### 8.2 Port-Hamiltonian Structure on T^*G

The general pH system on $T^*G$:

$$
\begin{pmatrix}\dot{g}\\\dot{\pi}\end{pmatrix} = \begin{pmatrix}0 & J_{12} \\ -J_{12}^\top & J_{22} - D\end{pmatrix}\begin{pmatrix}\partial H/\partial g\\ \partial H/\partial \pi\end{pmatrix} + \begin{pmatrix}0\\B\end{pmatrix}u
$$

**Power balance**: $\dot{H} = u^\top y - y_d^\top D y_d$ where $y = B^\top \partial H/\partial\pi$ is the collocated output and $y_d$ is related to damping.

### 8.3 IDA-PBC Matching Equation

Find $H_a(g, \pi)$ and $u_a$ such that:

$$
\begin{pmatrix}0 & J_{12}^d \\ -(J_{12}^d)^\top & J_{22}^d - D\end{pmatrix}\nabla H_d = \begin{pmatrix}0 & J_{12} \\ -J_{12}^\top & J_{22} - D\end{pmatrix}\nabla H + \begin{pmatrix}0\\B\end{pmatrix}u_a
$$

For $H_d = H + H_a$ with $H_a = k_p \Phi(g_d g^{-1})$:

$$
u_a = -k_p\,\text{grad}\,\Phi(e)
$$

This is a passivity proof of the proportional term in AGLES-PID.

---

## 9. Multi-Agent Consensus on SO(3)^N

### 9.1 Graph-Theoretic Setup

**Graph**: $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ with vertex set $\mathcal{V} = \{1,\ldots,N\}$, edge set $\mathcal{E}$.

**Laplacian**: $L = D - A$ where $D_{ii} = \sum_j a_{ij}$, $A_{ij} = a_{ji} \geq 0$.

**Algebraic connectivity**: $\lambda_2(L) > 0$ iff $\mathcal{G}$ is connected. Controls synchronization rate.

### 9.2 Synchronization Potential

$$
\Psi(\{R_i\}) = \frac{1}{2}\sum_{i,j} a_{ij}\Phi(R_i R_j^\top)
$$

**Gradient on SO(3)^N**:

$$
\text{grad}_{R_i}\Psi = \sum_{j \in \mathcal{N}_i} a_{ij}\,\text{vee}(e_{ij} - e_{ij}^\top), \quad e_{ij} = R_i R_j^\top
$$

### 9.3 Almost-Global Consensus

**Theorem** (Sarlette et al. 2009, extended):
For a connected undirected graph $\mathcal{G}$ and generic initial conditions, the system under the distributed control law:

$$
u_i = -k_s\sum_{j\in\mathcal{N}_i}a_{ij}\,\text{grad}_{R_i}\Phi(R_iR_j^\top) - k_d\mathbb{I}\omega_i
$$

converges to the synchronized manifold $\{R_1 = \cdots = R_N\}$.

*Proof outline*: $V = \Psi + \frac{1}{2}\sum_i \omega_i^\top\mathbb{I}\omega_i$ is a Lyapunov function. By LaSalle's invariance principle, $\omega_i \to 0$ and $\Psi \to \text{constant}$. At $\omega_i = 0$, $u_i = 0$ implies $\text{grad}_{R_i}\Psi = 0$. The only stable critical manifold of $\Psi$ is $\{R_1 = \cdots = R_N\}$; all others are unstable.

### 9.4 Synchronization Rate

Near synchrony (small $e_{ij}$), linearizing gives:

$$
\dot{\pi}_e \approx -(k_s \lambda_2(L) I_3 + k_d I_3)\pi_e
$$

Convergence rate: $\sigma = k_s\lambda_2(L) + k_d$.

This shows the algebraic connectivity $\lambda_2$ directly controls the synchronization speed.

---

## 10. Connections Between Frameworks

The five frameworks are mathematically unified:

$$
\text{AGLES-PID} \xrightarrow{\text{energy interpretation}} \text{Port-Hamiltonian}
$$

$$
\text{AGLES-PID} \xrightarrow{\text{online adaptation}} \text{Adaptive control}
$$

$$
\text{AGLES-PID} \xrightarrow{\text{infinite horizon}} \text{Geometric NMPC}
$$

$$
\text{DEKF} \xrightarrow{\text{sigma points on manifold}} \text{LI-UKF}
$$

$$
\text{Single agent} \xrightarrow{\text{graph coupling}} \text{Multi-agent consensus}
$$

The common thread: all algorithms respect the geometric structure of the Lie group $G$, never leaving the manifold, never introducing coordinate singularities, and preserving the intrinsic symmetries of the mechanical system.
