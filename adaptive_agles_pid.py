"""
adaptive_agles_pid.py
=====================
Adaptive extension of the AGLES-PID controller for rigid bodies on SO(3).

Handles unknown or time-varying inertia tensors and external disturbances
via Lyapunov-stable online parameter estimation.

Mathematical Framework
----------------------
Let theta = vec(II) in R^6 be the independent components of the symmetric
inertia tensor. The regressor matrix Y(omega, dot_omega_r, omega_r) satisfies:

    II dot_omega + omega x (II omega) = Y(omega, dot_omega_r, omega_r) theta

The composite Lyapunov function:

    V(e, pi_e, pi_I, theta_tilde) =
        k_p * Phi(e) + (1/2) pi_e^T II^{-1} pi_e
        + (k_I/2) ||pi_I||^2
        + (1/2) theta_tilde^T Gamma^{-1} theta_tilde

with theta_tilde = hat_theta - theta (estimation error), yields the
adaptation law:

    dot{hat_theta} = -Gamma Y^T pi_e

that renders dot{V} <= 0 along closed-loop trajectories.

Convergence
-----------
Under persistent excitation (PE) of the reference trajectory, the
parameter error theta_tilde -> 0 asymptotically.

References
----------
Slotine, J.J. & Li, W. (1987). On the adaptive control of robot manipulators.
Int. J. Robotics Research, 6(3), 49-59. (regressor-based adaptation)

Maithripala, D.H.S. & Berg, J.M. (2015). An intrinsic PID controller for
mechanical systems on Lie groups. Automatica, 54, 189-200.
"""

import numpy as np
from numpy.linalg import norm
from .lie_group_utils import (
    hat, vee, expSO3, logSO3, project_SO3, morse_function_SO3, momentum_SO3
)
from .agles_pid import RigidBodySO3


def inertia_from_params(theta):
    """
    Reconstruct symmetric inertia tensor from 6-vector of independent components.

        theta = [I11, I12, I13, I22, I23, I33]

    Parameters
    ----------
    theta : array_like, shape (6,)

    Returns
    -------
    II : ndarray, shape (3, 3) symmetric
    """
    t = np.asarray(theta, dtype=float)
    return np.array([
        [t[0], t[1], t[2]],
        [t[1], t[3], t[4]],
        [t[2], t[4], t[5]]
    ])


def params_from_inertia(II):
    """
    Extract 6-vector of independent inertia components.

    Parameters
    ----------
    II : ndarray, shape (3, 3)

    Returns
    -------
    theta : ndarray, shape (6,)
    """
    return np.array([
        II[0, 0], II[0, 1], II[0, 2],
        II[1, 1], II[1, 2], II[2, 2]
    ])


def regressor_matrix(omega, omega_r, dot_omega_r):
    """
    Regressor matrix Y such that:

        Y(omega, omega_r, dot_omega_r) theta = II dot_omega_r + omega x (II omega_r)

    for any symmetric II with parameter vector theta.

    Derivation uses the identity:

        (II a) x b + II (a x b) = -(a x) II b   [skew structure]

    Parameters
    ----------
    omega : ndarray, shape (3,) -- current angular velocity
    omega_r : ndarray, shape (3,) -- reference angular velocity
    dot_omega_r : ndarray, shape (3,) -- reference angular acceleration

    Returns
    -------
    Y : ndarray, shape (3, 6)
    """
    a = dot_omega_r + np.cross(omega, omega_r)  # combined acceleration term

    Y = np.zeros((3, 6))
    # Column layout: theta = [I11, I12, I13, I22, I23, I33]
    # Y theta = II (dot_omega_r + omega x omega_r) - omega x (II omega)
    # Use basis decomposition of symmetric 3x3 matrix action

    # Basis matrices for symmetric 3x3
    E = [None] * 6
    E[0] = np.array([[1,0,0],[0,0,0],[0,0,0]])  # I11
    E[1] = np.array([[0,1,0],[1,0,0],[0,0,0]])  # I12
    E[2] = np.array([[0,0,1],[0,0,0],[1,0,0]])  # I13
    E[3] = np.array([[0,0,0],[0,1,0],[0,0,0]])  # I22
    E[4] = np.array([[0,0,0],[0,0,1],[0,1,0]])  # I23
    E[5] = np.array([[0,0,0],[0,0,0],[0,0,1]])  # I33

    for k, Ek in enumerate(E):
        Y[:, k] = Ek @ a - np.cross(omega, Ek @ omega)

    return Y


class AdaptiveAGLES_PID_SO3:
    """
    Adaptive AGLES-PID controller with online inertia estimation.

    Parameters
    ----------
    theta0 : array_like, shape (6,) -- initial inertia parameter estimate
    Gamma : ndarray, shape (6, 6) -- adaptation gain matrix (positive definite)
    kp : float -- proportional gain
    kd : float -- derivative gain
    ki : float -- integral gain
    disturbance_adapt : bool -- also adapt external disturbance estimate
    """

    def __init__(self, theta0, Gamma, kp=5.0, kd=3.0, ki=0.5,
                 disturbance_adapt=False):
        self.theta_hat = np.asarray(theta0, dtype=float).copy()
        self.Gamma = np.asarray(Gamma, dtype=float)
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.disturbance_adapt = disturbance_adapt

        self.pi_I = np.zeros(3)

        if disturbance_adapt:
            self.d_hat = np.zeros(3)      # disturbance estimate
            self.Gamma_d = np.eye(3)      # disturbance adaptation gain

    def get_inertia(self):
        return inertia_from_params(self.theta_hat)

    def compute_control(self, R, omega, R_r, omega_r, dot_omega_r,
                        dt=0.01):
        """
        Compute adaptive control torque and update parameters.

        Parameters
        ----------
        R : ndarray, shape (3, 3)
        omega : ndarray, shape (3,)
        R_r : ndarray, shape (3, 3)
        omega_r : ndarray, shape (3,)
        dot_omega_r : ndarray, shape (3,)
        dt : float

        Returns
        -------
        f_u : ndarray, shape (3,)
        info : dict
        """
        II_hat = self.get_inertia()

        try:
            II_inv = np.linalg.inv(II_hat)
        except np.linalg.LinAlgError:
            II_inv = np.eye(3)

        # Current and reference momenta (using estimated inertia)
        pi = II_hat @ omega
        pi_r = II_hat @ omega_r

        # Configuration error
        e = R_r @ R.T

        # Momentum error
        pi_e = e.T @ pi_r - pi

        # Morse gradient
        _, grad_phi = morse_function_SO3(e)

        # Regressor matrix
        Y = regressor_matrix(omega, omega_r, dot_omega_r)

        # Feedforward from estimated inertia dynamics
        dot_pi_r_hat = II_hat @ dot_omega_r + np.cross(omega_r, II_hat @ omega_r)
        Ad_einv_star_dot_pi_r = e.T @ dot_pi_r_hat
        omega_e = vee(logSO3(e))
        coad_term = np.cross(omega_e, e.T @ pi_r)
        feedforward = Ad_einv_star_dot_pi_r + coad_term

        # Disturbance compensation
        if self.disturbance_adapt:
            feedforward -= self.d_hat

        # Integral update
        self.pi_I += pi_e * dt

        # Control law
        f_u = (feedforward
               - self.kp * grad_phi
               - self.kd * pi_e
               - self.ki * self.pi_I)

        # Adaptation law: dot{hat_theta} = -Gamma Y^T pi_e
        # Discretized with Euler step
        grad_theta = Y.T @ pi_e
        self.theta_hat -= dt * self.Gamma @ grad_theta

        # Project theta to ensure II_hat remains positive definite
        self._project_theta()

        if self.disturbance_adapt:
            self.d_hat += dt * self.Gamma_d @ pi_e

        info = {
            'e': e,
            'pi_e': pi_e,
            'pi_I': self.pi_I.copy(),
            'theta_hat': self.theta_hat.copy(),
            'II_hat': II_hat,
            'morse': morse_function_SO3(e)[0],
            'pi_e_norm': norm(pi_e),
        }
        return f_u, info

    def _project_theta(self, min_eig=0.01):
        """
        Project parameter estimate to maintain II_hat > 0.

        If the estimated inertia becomes non-positive-definite,
        shift eigenvalues to enforce minimum eigenvalue >= min_eig.
        """
        II = inertia_from_params(self.theta_hat)
        eigvals = np.linalg.eigvalsh(II)
        if np.any(eigvals < min_eig):
            II += (min_eig - min(eigvals)) * np.eye(3)
            self.theta_hat = params_from_inertia(II)

    def reset(self):
        self.pi_I = np.zeros(3)
        if self.disturbance_adapt:
            self.d_hat = np.zeros(3)


def simulate_adaptive_agles_pid(II_true, theta0, Gamma, kp, kd, ki,
                                 R0, omega0, R_r_func, omega_r_func,
                                 dot_omega_r_func, T_sim=15.0, dt=0.01,
                                 f_ext_func=None, disturbance_adapt=False):
    """
    Closed-loop simulation of adaptive AGLES-PID on SO(3).

    Parameters
    ----------
    II_true : ndarray, shape (3, 3) -- true (unknown) inertia tensor
    theta0 : ndarray, shape (6,) -- initial parameter estimate
    Gamma : ndarray, shape (6, 6) -- adaptation gain
    kp, kd, ki : float -- PID gains
    R0 : ndarray, shape (3, 3)
    omega0 : ndarray, shape (3,)
    R_r_func, omega_r_func, dot_omega_r_func : callables
    T_sim : float
    dt : float
    f_ext_func : callable or None
    disturbance_adapt : bool

    Returns
    -------
    results : dict
    """
    plant = RigidBodySO3(II_true, R0, omega0)
    controller = AdaptiveAGLES_PID_SO3(
        theta0, Gamma, kp, kd, ki, disturbance_adapt)

    N = int(T_sim / dt)
    ts = np.linspace(0, T_sim, N)

    theta_true = params_from_inertia(II_true)
    records = {
        't': ts,
        'R': [], 'omega': [], 'f_u': [],
        'morse_error': [], 'pi_e_norm': [],
        'theta_hat': [], 'param_error': [],
    }

    for t in ts:
        R_r = R_r_func(t)
        omega_r = omega_r_func(t)
        dot_omega_r = dot_omega_r_func(t)
        f_ext = f_ext_func(t) if f_ext_func is not None else None

        f_u, info = controller.compute_control(
            plant.R, plant.omega, R_r, omega_r, dot_omega_r, dt)
        plant.step(f_u, f_ext, dt)

        records['R'].append(plant.R.copy())
        records['omega'].append(plant.omega.copy())
        records['f_u'].append(f_u.copy())
        records['morse_error'].append(info['morse'])
        records['pi_e_norm'].append(info['pi_e_norm'])
        records['theta_hat'].append(info['theta_hat'].copy())
        records['param_error'].append(
            norm(info['theta_hat'] - theta_true))

    for key in ['R', 'omega', 'f_u', 'morse_error', 'pi_e_norm',
                'theta_hat', 'param_error']:
        records[key] = np.array(records[key])

    return records
