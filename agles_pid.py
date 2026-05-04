"""
agles_pid.py
============
Intrinsic AGLES-PID controller for fully actuated rigid-body systems
on Lie groups (Maithripala & Berg, Automatica 2015).

All computations are coordinate-free, operating directly in the
momentum space of the Lie group configuration manifold.

Control Law
-----------
The right-invariant configuration error is:

    e = g_r g^{-1}

The momentum error in the body frame:

    pi_e = Ad_{e^{-1}}^* pi_r - pi

The AGLES-PID control law:

    f^u = ( Ad_{e^{-1}}^* dot{pi}_r
            + ad_{omega_e}^* Ad_{e^{-1}}^* pi_r
            - f^e )
          - k_p * grad_Phi(e)
          - k_d * pi_e
          - k_I * pi_I

with integral state:  dot{pi}_I = pi_e

The term (-k_p * grad_Phi(e)) replaces the classical proportional error
with a Morse function gradient, ensuring almost-global convergence.

References
----------
Maithripala, D.H.S. & Berg, J.M. (2015). An intrinsic PID controller
for mechanical systems on Lie groups. Automatica, 54, 189-200.
"""

import numpy as np
from numpy.linalg import norm
from .lie_group_utils import (
    hat, vee, expSO3, logSO3, adjSO3, coadSO3, adSO3, coadSO3,
    project_SO3, morse_function_SO3, momentum_SO3, rk4_SO3
)


class AGLES_PID_SO3:
    """
    Almost-Globally Locally Exponentially Stable PID controller on SO(3).

    Models a rigid body with configuration R in SO(3), angular velocity
    omega in R^3 (body frame), and angular momentum pi = II omega.

    Parameters
    ----------
    II : ndarray, shape (3, 3)
        Inertia tensor (symmetric positive definite).
    kp : float
        Proportional gain (acts on Morse function gradient).
    kd : float
        Derivative gain (acts on momentum error).
    ki : float
        Integral gain.
    """

    def __init__(self, II, kp=5.0, kd=3.0, ki=0.5):
        self.II = np.array(II, dtype=float)
        self.II_inv = np.linalg.inv(self.II)
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.pi_I = np.zeros(3)   # integral state

    def reset(self):
        """Reset integral state."""
        self.pi_I = np.zeros(3)

    def configuration_error(self, R, R_r):
        """
        Right-invariant configuration error e = R_r R^T.

        Parameters
        ----------
        R : ndarray, shape (3, 3) -- current rotation
        R_r : ndarray, shape (3, 3) -- reference rotation

        Returns
        -------
        e : ndarray, shape (3, 3)
        """
        return R_r @ R.T

    def momentum_error(self, e, pi, pi_r):
        """
        Momentum error in body frame.

            pi_e = Ad_{e^{-1}}^* pi_r - pi
                 = e^T pi_r - pi   (for SO(3) with bi-invariant metric)

        Parameters
        ----------
        e : ndarray, shape (3, 3) -- configuration error
        pi : ndarray, shape (3,) -- current body momentum
        pi_r : ndarray, shape (3,) -- reference body momentum

        Returns
        -------
        pi_e : ndarray, shape (3,)
        """
        return e.T @ pi_r - pi

    def compute_control(self, R, omega, R_r, omega_r, dot_omega_r,
                        f_ext=None, dt=0.01):
        """
        Compute the AGLES-PID control wrench.

        Parameters
        ----------
        R : ndarray, shape (3, 3) -- current rotation
        omega : ndarray, shape (3,) -- current body angular velocity
        R_r : ndarray, shape (3, 3) -- reference rotation
        omega_r : ndarray, shape (3,) -- reference body angular velocity
        dot_omega_r : ndarray, shape (3,) -- reference body angular acceleration
        f_ext : ndarray, shape (3,) -- known external torque (default: zero)
        dt : float -- time step for integral update

        Returns
        -------
        f_u : ndarray, shape (3,) -- control torque in body frame
        info : dict -- diagnostic quantities
        """
        if f_ext is None:
            f_ext = np.zeros(3)

        II = self.II

        # Current and reference momenta
        pi = momentum_SO3(II, omega)
        pi_r = momentum_SO3(II, omega_r)

        # Configuration error
        e = self.configuration_error(R, R_r)

        # Momentum error
        pi_e = self.momentum_error(e, pi, pi_r)

        # Morse function gradient (proportional term)
        _, grad_phi = morse_function_SO3(e)

        # Reference dynamics feedforward:
        # Ad_{e^{-1}}^* dot_pi_r + ad_{omega_e}^* Ad_{e^{-1}}^* pi_r
        dot_pi_r = II @ dot_omega_r + np.cross(omega_r, II @ omega_r)
        Ad_einv_star_pi_r = e.T @ pi_r
        Ad_einv_star_dot_pi_r = e.T @ dot_pi_r

        omega_e = vee(logSO3(e))
        coad_term = np.cross(omega_e, Ad_einv_star_pi_r)

        feedforward = Ad_einv_star_dot_pi_r + coad_term - f_ext

        # Integral update (Euler step)
        self.pi_I += pi_e * dt

        # Full control law
        f_u = (feedforward
               - self.kp * grad_phi
               - self.kd * pi_e
               - self.ki * self.pi_I)

        info = {
            'e': e,
            'pi_e': pi_e,
            'pi_I': self.pi_I.copy(),
            'morse': morse_function_SO3(e)[0],
            'pi_e_norm': norm(pi_e),
        }
        return f_u, info


class RigidBodySO3:
    """
    Rigid-body plant on SO(3) with Euler-Poincare dynamics.

        dot{R} = hat(omega) R
        II dot{omega} = -omega x (II omega) + f_e + f_u

    Parameters
    ----------
    II : ndarray, shape (3, 3)
    R0 : ndarray, shape (3, 3) -- initial rotation
    omega0 : ndarray, shape (3,) -- initial angular velocity
    """

    def __init__(self, II, R0=None, omega0=None):
        self.II = np.array(II, dtype=float)
        self.II_inv = np.linalg.inv(self.II)
        self.R = project_SO3(R0) if R0 is not None else np.eye(3)
        self.omega = np.asarray(omega0, dtype=float) if omega0 is not None else np.zeros(3)
        self.t = 0.0

    def step(self, f_u, f_ext=None, dt=0.01):
        """
        Integrate one step forward using RK4 on SO(3) x R^3.

        Parameters
        ----------
        f_u : ndarray, shape (3,) -- control torque (body frame)
        f_ext : ndarray, shape (3,) -- external torque (body frame)
        dt : float

        Returns
        -------
        R : ndarray, shape (3, 3)
        omega : ndarray, shape (3,)
        """
        if f_ext is None:
            f_ext = np.zeros(3)

        II, II_inv = self.II, self.II_inv

        def omega_dot(omega, f_total):
            return II_inv @ (f_total - np.cross(omega, II @ omega))

        f_total = f_u + f_ext

        # RK4 for omega (in R^3)
        k1_w = omega_dot(self.omega, f_total)
        k2_w = omega_dot(self.omega + dt/2 * k1_w, f_total)
        k3_w = omega_dot(self.omega + dt/2 * k2_w, f_total)
        k4_w = omega_dot(self.omega + dt * k3_w, f_total)
        new_omega = self.omega + dt/6 * (k1_w + 2*k2_w + 2*k3_w + k4_w)

        # Geometric update for R on SO(3)
        omega_mid = self.omega + dt/2 * k2_w
        self.R = self.R @ expSO3(dt * omega_mid)
        self.R = project_SO3(self.R)  # re-orthogonalize periodically

        self.omega = new_omega
        self.t += dt
        return self.R.copy(), self.omega.copy()


def simulate_agles_pid(II, kp, kd, ki, R0, omega0, R_r_func, omega_r_func,
                       dot_omega_r_func, T_sim=10.0, dt=0.01, f_ext_func=None):
    """
    Closed-loop simulation of AGLES-PID on SO(3).

    Parameters
    ----------
    II : ndarray, shape (3, 3) -- inertia tensor
    kp, kd, ki : float -- PID gains
    R0 : ndarray, shape (3, 3) -- initial rotation
    omega0 : ndarray, shape (3,) -- initial angular velocity
    R_r_func : callable(t) -> ndarray (3,3)
    omega_r_func : callable(t) -> ndarray (3,)
    dot_omega_r_func : callable(t) -> ndarray (3,)
    T_sim : float -- simulation duration
    dt : float -- time step
    f_ext_func : callable(t) -> ndarray (3,) or None

    Returns
    -------
    results : dict with keys:
        't', 'R', 'omega', 'f_u', 'morse_error', 'pi_e_norm'
    """
    plant = RigidBodySO3(II, R0, omega0)
    controller = AGLES_PID_SO3(II, kp, kd, ki)

    N = int(T_sim / dt)
    ts = np.linspace(0, T_sim, N)

    Rs = []
    omegas = []
    f_us = []
    morse_errors = []
    pi_e_norms = []

    for t in ts:
        R_r = R_r_func(t)
        omega_r = omega_r_func(t)
        dot_omega_r = dot_omega_r_func(t)
        f_ext = f_ext_func(t) if f_ext_func is not None else None

        f_u, info = controller.compute_control(
            plant.R, plant.omega, R_r, omega_r, dot_omega_r, f_ext, dt)
        plant.step(f_u, f_ext, dt)

        Rs.append(plant.R.copy())
        omegas.append(plant.omega.copy())
        f_us.append(f_u.copy())
        morse_errors.append(info['morse'])
        pi_e_norms.append(info['pi_e_norm'])

    return {
        't': ts,
        'R': np.array(Rs),
        'omega': np.array(omegas),
        'f_u': np.array(f_us),
        'morse_error': np.array(morse_errors),
        'pi_e_norm': np.array(pi_e_norms),
    }
