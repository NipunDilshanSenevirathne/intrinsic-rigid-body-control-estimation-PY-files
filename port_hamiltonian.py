"""
port_hamiltonian.py
===================
Port-Hamiltonian formulation and energy-shaping control (IDA-PBC) for
rigid-body systems on Lie groups.

Port-Hamiltonian systems provide a coordinate-free, energy-based
framework that is naturally suited to passivity analysis and
interconnection of mechanical subsystems.

Port-Hamiltonian System on T^*G
--------------------------------
A port-Hamiltonian system on the cotangent bundle T^*G of a Lie group G:

    d/dt [g  ] = [  0       J_{12}  ] [ dH/dg  ]   [0]
         [pi ]   [-J_{12}^T  -D     ] [ dH/dpi ]   [B] u

where:
    H : T^*G -> R  is the Hamiltonian (total energy)
    J_{12} encodes the Lie-Poisson bracket structure of g^*
    D >= 0 is the damping (dissipation) matrix
    B is the input matrix

For SO(3):
    J_{12} = hat(omega)   (body-frame coupling)
    D = d * I_3           (isotropic damping)
    dH/dpi = omega = II^{-1} pi

Lie-Poisson Bracket on g^*
----------------------------
The Euler-Poincare equations are a special case of the Lie-Poisson
equations on g^* with Poisson bracket:

    {F, G}_{LP}(pi) = < pi, [dF/dpi, dG/dpi] >

where [.,.] is the Lie bracket on g. This gives:

    dot{pi} = -ad^*_{dH/dpi} pi = -ad^*_omega pi

IDA-PBC (Interconnection and Damping Assignment PBC)
-----------------------------------------------------
Target: design u such that the closed-loop system is pH with
desired Hamiltonian H_d = T + V_d, where V_d has a minimum at the goal.

The matching equation must be satisfied:

    J_d nabla H_d = J nabla H + B u_a

Solution for u_a (energy-shaping):
    u_a = B^+ [ (J_d - J) nabla H + (J_d) nabla H_a ]

Damping injection:
    u_DI = -K_d dH_d/dpi

Combined control:
    u = u_a + u_DI

Passivity
---------
With u = u_a + u_DI + u_ext:
    d/dt H_d = -pi^T D_d pi + pi^T B u_ext <= 0  (when u_ext = 0)

The closed-loop system is passive with storage function H_d.

References
----------
van der Schaft, A.J. (2017). L2-Gain and Passivity Techniques in
  Nonlinear Control. Springer, 3rd ed.

Ortega, R., van der Schaft, A.J., Maschke, B. & Escobar, G. (2002).
  Interconnection and damping assignment passivity-based control.
  Automatica, 38(4), 585-596.

Bloch, A.M. & Crouch, P.E. (1997). Representation of Dirac structures
  on vector spaces and nonlinear LC circuits. AMS.
"""

import numpy as np
from numpy.linalg import norm, inv
from .lie_group_utils import (
    hat, vee, expSO3, logSO3, adjSO3, morse_function_SO3, project_SO3
)


class LiePoisson_SO3:
    """
    Lie-Poisson dynamics on so(3)^* for a free rigid body.

    The reduced Hamiltonian:
        H(pi) = (1/2) pi^T II^{-1} pi = (1/2) omega^T II omega

    Lie-Poisson equations:
        dot{pi} = {pi, H}_{LP} = -ad^*_omega pi = -omega x pi

    This is exactly Euler's equations for rigid-body rotation.

    Parameters
    ----------
    II : ndarray, shape (3, 3)
    """

    def __init__(self, II):
        self.II = np.array(II, dtype=float)
        self.II_inv = inv(self.II)

    def hamiltonian(self, pi):
        """
        Kinetic energy as a function of momentum.

        H(pi) = (1/2) pi^T II^{-1} pi

        Parameters
        ----------
        pi : ndarray, shape (3,)

        Returns
        -------
        H : float
        """
        return 0.5 * pi @ self.II_inv @ pi

    def dH_dpi(self, pi):
        """
        Velocity from momentum: dH/dpi = II^{-1} pi = omega."""
        return self.II_inv @ pi

    def lie_poisson_bracket(self, F_pi, G_pi, pi):
        """
        Lie-Poisson bracket {F, G}(pi) = <pi, [dF/dpi, dG/dpi]>.

        For SO(3), [a, b] = a x b, so:
            {F, G}(pi) = pi . (dF/dpi x dG/dpi)

        Parameters
        ----------
        F_pi, G_pi : ndarray, shape (3,) -- gradients of F and G w.r.t. pi
        pi : ndarray, shape (3,)

        Returns
        -------
        bracket : float
        """
        return pi @ np.cross(F_pi, G_pi)

    def dot_pi_free(self, pi):
        """
        Free (uncontrolled) Lie-Poisson dynamics: dot{pi} = -omega x pi."""
        omega = self.dH_dpi(pi)
        return -np.cross(omega, pi)


class PortHamiltonian_SO3:
    """
    Port-Hamiltonian rigid-body system on SO(3) x so(3)^*.

    State: (R, pi) in SO(3) x R^3
    Input: u in R^3 (body-frame torque)
    Output: y = dH/dpi = omega (body-frame velocity)

    System equations:
        dot{R} = hat(omega) R
        dot{pi} = -omega x pi + u + f_ext

    The system is passive with storage function H = (1/2) pi^T II^{-1} pi:
        d/dt H = omega^T (u + f_ext)

    Parameters
    ----------
    II : ndarray, shape (3, 3)
    D_damp : ndarray, shape (3, 3) -- natural damping (>= 0)
    R0 : ndarray, shape (3, 3)
    pi0 : ndarray, shape (3,)
    """

    def __init__(self, II, D_damp=None, R0=None, pi0=None):
        self.lp = LiePoisson_SO3(II)
        self.II = II
        self.II_inv = inv(II)
        self.D = D_damp if D_damp is not None else np.zeros((3, 3))
        self.R = project_SO3(R0) if R0 is not None else np.eye(3)
        self.pi = np.asarray(pi0, dtype=float) if pi0 is not None else np.zeros(3)
        self.t = 0.0

    def output(self):
        """Collocated output y = omega = II^{-1} pi."""
        return self.II_inv @ self.pi

    def hamiltonian(self):
        return self.lp.hamiltonian(self.pi)

    def step(self, u, f_ext=None, dt=0.01):
        """
        Integrate one step using 4th-order Runge-Kutta.

        Parameters
        ----------
        u : ndarray, shape (3,)
        f_ext : ndarray, shape (3,) or None
        dt : float

        Returns
        -------
        R, pi, H
        """
        if f_ext is None:
            f_ext = np.zeros(3)

        II_inv = self.II_inv
        D = self.D

        def dot_pi(pi):
            omega = II_inv @ pi
            return (-np.cross(omega, pi)
                    - D @ omega
                    + u + f_ext)

        # RK4 for pi
        k1 = dot_pi(self.pi)
        k2 = dot_pi(self.pi + dt/2 * k1)
        k3 = dot_pi(self.pi + dt/2 * k2)
        k4 = dot_pi(self.pi + dt * k3)
        self.pi = self.pi + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

        # Geometric update for R
        omega = II_inv @ self.pi
        self.R = self.R @ expSO3(omega * dt)
        self.R = project_SO3(self.R)
        self.t += dt

        return self.R.copy(), self.pi.copy(), self.hamiltonian()


class IDA_PBC_SO3:
    """
    IDA-PBC (Interconnection and Damping Assignment Passivity-Based Control)
    for attitude stabilization on SO(3).

    Desired closed-loop Hamiltonian:
        H_d(R, pi) = V_d(R) + (1/2) pi^T II^{-1} pi

    where V_d(R) = k_p * Phi(R_d R^T) is the shaped potential energy.

    Damping injection:
        u_DI = -K_d omega

    Combined control:
        u = u_ES + u_DI = k_p * grad_Phi(e) - K_d omega

    This is equivalent to the AGLES-PID without integral action,
    but derived from energy considerations rather than Lyapunov analysis.

    Parameters
    ----------
    II : ndarray, shape (3, 3)
    kp : float -- potential shaping gain
    Kd : ndarray, shape (3, 3) -- damping injection gain
    """

    def __init__(self, II, kp=5.0, Kd=None):
        self.II = II
        self.II_inv = inv(II)
        self.kp = kp
        self.Kd = Kd if Kd is not None else 2.0 * np.eye(3)

    def desired_potential(self, R, R_d):
        """
        V_d(R) = k_p * tr(I - R_d R^T)

        Parameters
        ----------
        R : ndarray (3,3) -- current
        R_d : ndarray (3,3) -- desired

        Returns
        -------
        V_d : float
        grad_V_d : ndarray (3,) -- gradient in body frame
        """
        e = R_d @ R.T
        phi, grad_phi = morse_function_SO3(e)
        return self.kp * phi, self.kp * grad_phi

    def desired_hamiltonian(self, R, R_d, pi):
        """
        H_d = V_d(R) + T(pi)

        Parameters
        ----------
        R, R_d : ndarray (3,3)
        pi : ndarray (3,)

        Returns
        -------
        H_d : float
        """
        V_d, _ = self.desired_potential(R, R_d)
        T = 0.5 * pi @ self.II_inv @ pi
        return V_d + T

    def compute_control(self, R, pi, R_d):
        """
        Compute IDA-PBC control law.

        Parameters
        ----------
        R : ndarray (3,3) -- current rotation
        pi : ndarray (3,) -- current body momentum
        R_d : ndarray (3,3) -- desired rotation

        Returns
        -------
        u : ndarray (3,)
        info : dict
        """
        omega = self.II_inv @ pi
        _, grad_V_d = self.desired_potential(R, R_d)

        # Energy shaping: gradient of desired potential
        u_ES = -grad_V_d

        # Damping injection: dissipate kinetic energy
        u_DI = -self.Kd @ omega

        u = u_ES + u_DI

        info = {
            'u_ES': u_ES,
            'u_DI': u_DI,
            'H_d': self.desired_hamiltonian(R, R_d, pi),
            'morse': morse_function_SO3(R_d @ R.T)[0],
        }
        return u, info


def simulate_port_hamiltonian(II, kp, Kd, R0, pi0, R_d, T_sim=10.0, dt=0.01,
                               D_damp=None, f_ext_func=None):
    """
    Closed-loop IDA-PBC simulation.

    Parameters
    ----------
    II : ndarray (3,3)
    kp : float
    Kd : ndarray (3,3) or float
    R0, pi0 : initial conditions
    R_d : ndarray (3,3) -- constant desired rotation
    T_sim, dt : floats
    D_damp : ndarray (3,3) or None
    f_ext_func : callable(t) or None

    Returns
    -------
    results : dict
    """
    if np.isscalar(Kd):
        Kd = Kd * np.eye(3)

    plant = PortHamiltonian_SO3(II, D_damp, R0, pi0)
    controller = IDA_PBC_SO3(II, kp, Kd)

    N = int(T_sim / dt)
    ts = np.linspace(0, T_sim, N)

    Rs, pis, Hs, us, morses = [], [], [], [], []

    for t in ts:
        f_ext = f_ext_func(t) if f_ext_func is not None else None
        u, info = controller.compute_control(plant.R, plant.pi, R_d)
        plant.step(u, f_ext, dt)

        Rs.append(plant.R.copy())
        pis.append(plant.pi.copy())
        Hs.append(info['H_d'])
        us.append(u.copy())
        morses.append(info['morse'])

    return {
        't': ts,
        'R': np.array(Rs),
        'pi': np.array(pis),
        'H_d': np.array(Hs),
        'f_u': np.array(us),
        'morse_error': np.array(morses),
    }
