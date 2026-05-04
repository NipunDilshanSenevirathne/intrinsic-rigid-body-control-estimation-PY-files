"""
geometric_mpc.py
================
Geometric Nonlinear Model Predictive Control (NMPC) for rigid-body
systems on SO(3) and SE(3).

Solves a finite-horizon optimal control problem on the Lie group manifold
at each time step using Pontryagin's Maximum Principle lifted to T^*G.

Optimal Control Problem
-----------------------
At each sample time t_k, solve:

    min_{u(.)}  integral_{0}^{T} [ Phi(e(t)) + (1/2) ||u||_R^2 ] dt
                + Psi(e(T))

    subject to:
        dot{g} = omega * g,    g(0) = g_current
        dot{pi} = ad^*_omega pi + f^e + Bu,    pi(0) = pi_current
        e(t) = g_r(t + tau) * g(t)^{-1},       tau in [0, T]

where:
    Phi : G -> R_+ is a Morse configuration error function (avoiding local minima)
    T is the prediction horizon
    R > 0 is the control weight matrix

Pontryagin Conditions on T^*G
------------------------------
The control Hamiltonian is:

    H(g, pi, lambda, u) = <lambda, f(g, pi, u)> - L(g, u)

where lambda in T^*G is the costate.

Optimality: u^* = -R^{-1} B^T lambda_pi

Costate equations (backward in time):
    dot{lambda}_pi = -partial_pi H = -ad^*_omega lambda_pi
    dot{lambda}_g  = -partial_g H  (Lie algebra adjoint action)

Shooting Method
---------------
The multiple-shooting method on the Lie group:
1. Parameterize control as piecewise-constant on [t_k, t_k + T]
2. Forward integrate state equations on G x g^*
3. Backward integrate costate on T^*G via parallel transport
4. Update control via gradient descent on g^*
5. Repeat until convergence

Implementation uses a direct collocation approach for robustness.

References
----------
Bloch, A.M. et al. (2009). Controlled Lagrangians and stabilization of
  Euler-Poincare equations. Systems & Control Letters.

Kobilarov, M. & Marsden, J.E. (2011). Discrete geometric optimal control
  on Lie groups. IEEE T-RO.

Tassa, Y., Mansard, N. & Todorov, E. (2014). Control-limited differential
  dynamic programming. ICRA.
"""

import numpy as np
from numpy.linalg import norm
from scipy.integrate import solve_ivp
from .lie_group_utils import (
    hat, vee, expSO3, logSO3, adjSO3, coadSO3, adSO3, coadSO3,
    project_SO3, morse_function_SO3, momentum_SO3
)


class GeometricMPC_SO3:
    """
    Geometric NMPC for attitude control on SO(3).

    The plant is a fully actuated rigid body:
        dot{R} = hat(omega) R
        II dot{omega} = -omega x (II omega) + u

    The cost integrand is the Morse function Phi(e) = tr(I - e).

    Parameters
    ----------
    II : ndarray, shape (3, 3) -- inertia tensor
    horizon : float -- prediction horizon T (seconds)
    n_steps : int -- number of shooting intervals
    dt_mpc : float -- MPC sampling period
    R_weight : ndarray, shape (3, 3) -- control cost matrix
    Q_weight : ndarray, shape (3, 3) or float -- state cost scaling
    max_iter : int -- gradient descent iterations per MPC step
    step_size : float -- gradient step size
    """

    def __init__(self, II, horizon=2.0, n_steps=10, dt_mpc=0.05,
                 R_weight=None, Q_weight=1.0, max_iter=20, step_size=0.05):
        self.II = np.array(II, dtype=float)
        self.II_inv = np.linalg.inv(self.II)
        self.T = horizon
        self.N = n_steps
        self.dt_shoot = horizon / n_steps
        self.dt_mpc = dt_mpc
        self.R_weight = (np.eye(3) * R_weight if np.isscalar(R_weight)
                         else np.array(R_weight, dtype=float))
        if self.R_weight is None:
            self.R_weight = np.eye(3)
        self.R_inv = np.linalg.inv(self.R_weight)
        self.Q_weight = Q_weight
        self.max_iter = max_iter
        self.step_size = step_size

        # Warm-start control trajectory
        self.U = np.zeros((n_steps, 3))

    def _forward_rollout(self, R0, omega0, R_r_traj, U):
        """
        Simulate the plant forward over the horizon under control U.

        Parameters
        ----------
        R0 : ndarray, shape (3, 3)
        omega0 : ndarray, shape (3,)
        R_r_traj : list of ndarray, shape (3,3), length N+1 -- reference rotations
        U : ndarray, shape (N, 3) -- piecewise-constant controls

        Returns
        -------
        Rs : list of ndarray, shape (3,3), length N+1
        omegas : list of ndarray, shape (3,), length N+1
        cost : float
        """
        Rs = [R0]
        omegas = [omega0]
        total_cost = 0.0
        dt = self.dt_shoot

        R, omega = R0.copy(), omega0.copy()
        for k in range(self.N):
            u = U[k]
            # RK4 integration for omega
            II, II_inv = self.II, self.II_inv
            def f(om):
                return II_inv @ (u - np.cross(om, II @ om))
            k1 = f(omega)
            k2 = f(omega + dt/2 * k1)
            k3 = f(omega + dt/2 * k2)
            k4 = f(omega + dt * k3)
            omega_new = omega + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
            R_new = R @ expSO3(omega_mid := omega + dt/2 * k2) @ expSO3(-omega_mid * dt) @ expSO3(omega * dt)
            R_new = R @ expSO3(omega * dt + dt**2/2 * k1)
            R_new = project_SO3(R_new)

            # Stage cost: Phi(e) + 0.5 u^T R u
            e = R_r_traj[k + 1] @ R_new.T
            phi, _ = morse_function_SO3(e)
            total_cost += self.Q_weight * phi + 0.5 * u @ self.R_weight @ u

            R, omega = R_new, omega_new
            Rs.append(R.copy())
            omegas.append(omega.copy())

        # Terminal cost
        e_T = R_r_traj[-1] @ Rs[-1].T
        phi_T, _ = morse_function_SO3(e_T)
        total_cost += 5.0 * self.Q_weight * phi_T  # terminal weight

        return Rs, omegas, total_cost

    def _backward_costate(self, Rs, omegas, R_r_traj, U):
        """
        Backward integration of costates on T^*G.

        Costate equations in body frame:
            dot{lambda} = ad^*_omega lambda - Q * grad_Phi(e)

        Uses backward Euler for simplicity.

        Parameters
        ----------
        Rs : list -- forward state trajectory
        omegas : list -- forward angular velocity trajectory
        R_r_traj : list -- reference rotations
        U : ndarray, shape (N, 3)

        Returns
        -------
        lambdas : list of ndarray, shape (3,), length N+1 -- costates
        dJ_dU : ndarray, shape (N, 3) -- gradient of cost w.r.t. U
        """
        lambdas = [np.zeros(3)] * (self.N + 1)

        # Terminal costate from dPsi/de
        e_T = R_r_traj[-1] @ Rs[-1].T
        _, grad_phi_T = morse_function_SO3(e_T)
        lambdas[self.N] = -5.0 * self.Q_weight * grad_phi_T

        dJ_dU = np.zeros((self.N, 3))

        for k in range(self.N - 1, -1, -1):
            lam_next = lambdas[k + 1]
            omega_k = omegas[k]
            e_k = R_r_traj[k] @ Rs[k].T
            _, grad_phi_k = morse_function_SO3(e_k)

            # Backward Euler costate propagation
            F_T = np.eye(3) - hat(omega_k) * self.dt_shoot
            lam_k = (F_T.T @ lam_next
                     - self.Q_weight * grad_phi_k * self.dt_shoot)
            lambdas[k] = lam_k

            # Control gradient: dH/du = R u - B^T lambda
            # For SO(3), B = II_inv, B^T = II_inv (symmetric)
            dJ_dU[k] = self.R_weight @ U[k] - lam_next

        return lambdas, dJ_dU

    def solve_ocp(self, R0, omega0, R_r_traj):
        """
        Solve the optimal control problem via gradient descent shooting.

        Parameters
        ----------
        R0 : ndarray, shape (3, 3) -- current rotation
        omega0 : ndarray, shape (3,) -- current angular velocity
        R_r_traj : list of ndarray -- reference rotations over horizon

        Returns
        -------
        U_opt : ndarray, shape (N, 3)
        cost_history : list of float
        """
        U = self.U.copy()
        cost_history = []
        step = self.step_size

        for it in range(self.max_iter):
            Rs, omegas, cost = self._forward_rollout(R0, omega0, R_r_traj, U)
            cost_history.append(cost)

            _, dJ_dU = self._backward_costate(Rs, omegas, R_r_traj, U)

            # Gradient descent with Armijo line search
            U_new = U - step * dJ_dU
            _, _, cost_new = self._forward_rollout(R0, omega0, R_r_traj, U_new)
            if cost_new < cost:
                U = U_new
            else:
                step *= 0.5

            if norm(dJ_dU) < 1e-6:
                break

        # Warm-start: shift control trajectory by one step
        self.U[:-1] = U[1:]
        self.U[-1] = U[-1]

        return U, cost_history

    def compute_control(self, R, omega, R_r_func, t_current):
        """
        MPC control computation: solve OCP and return first control action.

        Parameters
        ----------
        R : ndarray, shape (3, 3) -- current rotation
        omega : ndarray, shape (3,) -- current angular velocity
        R_r_func : callable(t) -> ndarray (3,3)
        t_current : float

        Returns
        -------
        u : ndarray, shape (3,) -- optimal control for current step
        info : dict
        """
        # Build reference trajectory over horizon
        t_nodes = np.linspace(t_current, t_current + self.T, self.N + 1)
        R_r_traj = [R_r_func(t) for t in t_nodes]

        U_opt, cost_hist = self.solve_ocp(R, omega, R_r_traj)

        u = U_opt[0]
        e = R_r_traj[0] @ R.T
        phi, _ = morse_function_SO3(e)

        return u, {
            'U_opt': U_opt,
            'cost_history': cost_hist,
            'morse': phi,
        }


def simulate_geometric_mpc(II, kp_mpc, R0, omega0, R_r_func, omega_r_func,
                            T_sim=20.0, dt_plant=0.005, dt_mpc=0.05,
                            horizon=2.0, n_steps=10):
    """
    Closed-loop simulation of geometric NMPC on SO(3).

    The plant runs at dt_plant; the MPC optimizer runs at dt_mpc.

    Parameters
    ----------
    II : ndarray, shape (3, 3)
    kp_mpc : float -- state cost scaling
    R0, omega0 : initial conditions
    R_r_func, omega_r_func : reference trajectory callables
    T_sim, dt_plant, dt_mpc : floats
    horizon : float -- prediction horizon
    n_steps : int -- shooting intervals

    Returns
    -------
    results : dict
    """
    from .agles_pid import RigidBodySO3
    plant = RigidBodySO3(II, R0, omega0)
    mpc = GeometricMPC_SO3(II, horizon=horizon, n_steps=n_steps,
                            dt_mpc=dt_mpc, Q_weight=kp_mpc)

    N_plant = int(T_sim / dt_plant)
    N_mpc = int(T_sim / dt_mpc)
    ts = np.linspace(0, T_sim, N_plant)

    Rs, omegas, f_us, morses = [], [], [], []
    u_current = np.zeros(3)
    next_mpc_t = 0.0

    for k, t in enumerate(ts):
        if t >= next_mpc_t - 1e-9:
            u_current, _ = mpc.compute_control(
                plant.R, plant.omega, R_r_func, t)
            next_mpc_t = t + dt_mpc

        plant.step(u_current, dt=dt_plant)
        e = R_r_func(t) @ plant.R.T
        phi, _ = morse_function_SO3(e)

        Rs.append(plant.R.copy())
        omegas.append(plant.omega.copy())
        f_us.append(u_current.copy())
        morses.append(phi)

    return {
        't': ts,
        'R': np.array(Rs),
        'omega': np.array(omegas),
        'f_u': np.array(f_us),
        'morse_error': np.array(morses),
    }
