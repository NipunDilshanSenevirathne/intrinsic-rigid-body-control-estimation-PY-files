"""
lie_group_utils.py
==================
Core geometric operations on SO(3) and SE(3).

All functions operate directly on group elements and Lie algebra vectors.
No Euler angles, no quaternion ambiguities. Pure intrinsic geometry.

Mathematical Reference
----------------------
- Marsden & Ratiu, Introduction to Mechanics and Symmetry, Springer 1999
- Bullo & Lewis, Geometric Control of Mechanical Systems, Springer 2005
- Hall, Lie Groups, Lie Algebras, and Representations, Springer 2015
"""

import numpy as np
from numpy.linalg import norm, svd, matrix_power
from scipy.linalg import expm, logm


# ---------------------------------------------------------------------------
# SO(3) primitives
# ---------------------------------------------------------------------------

def hat(v):
    """
    Isomorphism hat : R^3 -> so(3).

    Maps a 3-vector v to its skew-symmetric matrix representation
    such that hat(v) w = v x w for all w in R^3.

    Parameters
    ----------
    v : array_like, shape (3,)

    Returns
    -------
    V : ndarray, shape (3, 3)
        Skew-symmetric matrix.
    """
    v = np.asarray(v, dtype=float).ravel()
    return np.array([
        [ 0.0,  -v[2],  v[1]],
        [ v[2],  0.0,  -v[0]],
        [-v[1],  v[0],  0.0]
    ])


def vee(V):
    """
    Inverse isomorphism vee : so(3) -> R^3.

    Parameters
    ----------
    V : array_like, shape (3, 3)
        Skew-symmetric matrix.

    Returns
    -------
    v : ndarray, shape (3,)
    """
    V = np.asarray(V, dtype=float)
    return np.array([V[2, 1], V[0, 2], V[1, 0]])


def expSO3(omega):
    """
    Exponential map exp : so(3) -> SO(3) via Rodrigues formula.

    For omega in R^3 (axis-angle representation of so(3)):

        exp(hat(omega)) = I + sin(th)/th * hat(omega)
                        + (1 - cos(th))/th^2 * hat(omega)^2

    where th = ||omega||.

    Parameters
    ----------
    omega : array_like, shape (3,)
        Lie algebra element (angular velocity vector).

    Returns
    -------
    R : ndarray, shape (3, 3)
        Rotation matrix in SO(3).
    """
    omega = np.asarray(omega, dtype=float).ravel()
    th = norm(omega)
    if th < 1e-10:
        return np.eye(3) + hat(omega)
    K = hat(omega / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * K @ K


def logSO3(R):
    """
    Logarithmic map log : SO(3) -> so(3).

    Returns the principal logarithm (axis-angle with ||omega|| in [0, pi]).

        log(R) = theta / (2 sin(theta)) * (R - R^T)

    where cos(theta) = (tr(R) - 1) / 2.

    Parameters
    ----------
    R : array_like, shape (3, 3)

    Returns
    -------
    omega : ndarray, shape (3,)
        Lie algebra element.
    """
    R = np.asarray(R, dtype=float)
    cos_th = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(cos_th)
    if abs(th) < 1e-10:
        return vee(0.5 * (R - R.T))
    if abs(th - np.pi) < 1e-6:
        # Near pi: use symmetric formula
        B = (R + R.T) / 2.0 - np.eye(3)
        idx = np.argmax(np.diag(B))
        axis = np.sqrt(np.maximum(B[idx, idx] + 1.0, 0.0))
        v = np.zeros(3)
        v[idx] = axis
        for j in range(3):
            if j != idx:
                v[j] = B[idx, j] / axis
        return th * v / norm(v)
    return vee(th / (2.0 * np.sin(th)) * (R - R.T))


def project_SO3(M):
    """
    Project an arbitrary 3x3 matrix onto SO(3) via SVD.

    Returns the nearest rotation matrix in Frobenius norm:

        R* = argmin_{R in SO(3)} ||M - R||_F = U diag(1,1,det(UV^T)) V^T

    Parameters
    ----------
    M : array_like, shape (3, 3)

    Returns
    -------
    R : ndarray, shape (3, 3)
    """
    U, _, Vt = svd(M)
    d = np.linalg.det(U @ Vt)
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def adjSO3(R):
    """
    Adjoint representation of SO(3): Ad_R : so(3) -> so(3).

    Ad_R(omega) = R omega  (conjugation in the Lie algebra)

    For SO(3): hat(Ad_R omega) = R hat(omega) R^T
    equivalently Ad_R = R as a matrix acting on R^3.

    Parameters
    ----------
    R : ndarray, shape (3, 3)

    Returns
    -------
    Ad_R : ndarray, shape (3, 3)
        Matrix representation of Ad_R on R^3.
    """
    return np.array(R, dtype=float)


def coadjSO3(R):
    """
    Co-adjoint representation Ad_R^* : so(3)^* -> so(3)^*.

    For SO(3) with bi-invariant metric, Ad_R^* = (Ad_R^{-T}) = R.

    Parameters
    ----------
    R : ndarray, shape (3, 3)

    Returns
    -------
    Ad_R_star : ndarray, shape (3, 3)
    """
    return np.array(R, dtype=float)


def adSO3(omega):
    """
    Adjoint action of so(3) on itself: ad_omega : so(3) -> so(3).

    ad_omega(xi) = [omega, xi] = omega x xi

    Matrix representation: ad_omega = hat(omega).

    Parameters
    ----------
    omega : array_like, shape (3,)

    Returns
    -------
    ad : ndarray, shape (3, 3)
    """
    return hat(omega)


def coadSO3(omega):
    """
    Co-adjoint action: ad_omega^* : so(3)^* -> so(3)^*.

    For SO(3): ad_omega^* mu = omega x mu = hat(omega) mu.

    Parameters
    ----------
    omega : array_like, shape (3,)

    Returns
    -------
    ad_star : ndarray, shape (3, 3)
    """
    return hat(omega)


def geodesic_distance_SO3(R1, R2):
    """
    Riemannian geodesic distance between R1, R2 in SO(3).

        d(R1, R2) = ||log(R1^T R2)||

    Parameters
    ----------
    R1, R2 : ndarray, shape (3, 3)

    Returns
    -------
    dist : float
    """
    return norm(logSO3(R1.T @ R2))


def morse_function_SO3(R, n=np.array([0, 0, 1.0])):
    """
    Morse function on SO(3) used as configuration error measure.

        Phi(R) = tr(I - R) = 2(1 - cos(theta))

    or directional variant:

        Phi_n(R) = n^T (I - R) n

    Both are non-negative, zero only at R = I, with isolated critical points.

    Parameters
    ----------
    R : ndarray, shape (3, 3)
    n : ndarray, shape (3,)  -- direction vector (default: e_3)

    Returns
    -------
    phi : float
    grad_phi : ndarray, shape (3,)  -- gradient in so(3) ~ R^3
    """
    phi = np.trace(np.eye(3) - R)
    grad_phi = vee(R - R.T)   # = 2 * vee(skew(R))
    return phi, grad_phi


# ---------------------------------------------------------------------------
# SE(3) primitives
# ---------------------------------------------------------------------------

def hat_se3(xi):
    """
    Isomorphism hat : R^6 -> se(3).

    xi = [v; omega] where v in R^3 is linear, omega in R^3 is angular.

    hat(xi) = [[hat(omega), v],
               [0,          0]]

    Parameters
    ----------
    xi : array_like, shape (6,)  -- [v; omega]

    Returns
    -------
    Xi : ndarray, shape (4, 4)
    """
    xi = np.asarray(xi, dtype=float).ravel()
    v, omega = xi[:3], xi[3:]
    Xi = np.zeros((4, 4))
    Xi[:3, :3] = hat(omega)
    Xi[:3, 3] = v
    return Xi


def vee_se3(Xi):
    """
    Inverse: vee : se(3) -> R^6.

    Parameters
    ----------
    Xi : array_like, shape (4, 4)

    Returns
    -------
    xi : ndarray, shape (6,)  -- [v; omega]
    """
    Xi = np.asarray(Xi, dtype=float)
    return np.concatenate([Xi[:3, 3], vee(Xi[:3, :3])])


def expSE3(xi):
    """
    Exponential map exp : se(3) -> SE(3).

    For xi = [v; omega] in R^6:

        exp(hat(xi)) = [[R,  J v],
                        [0,  1  ]]

    where R = exp(hat(omega)) and J is the left Jacobian of SO(3).

    Parameters
    ----------
    xi : array_like, shape (6,)  -- [v; omega]

    Returns
    -------
    T : ndarray, shape (4, 4)
        Homogeneous transformation matrix in SE(3).
    """
    xi = np.asarray(xi, dtype=float).ravel()
    v, omega = xi[:3], xi[3:]
    th = norm(omega)
    R = expSO3(omega)
    if th < 1e-10:
        J = np.eye(3)
    else:
        K = hat(omega / th)
        J = (np.eye(3)
             + (1.0 - np.cos(th)) / th * K
             + (th - np.sin(th)) / th * K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = J @ v
    return T


def logSE3(T):
    """
    Logarithmic map log : SE(3) -> se(3).

    Parameters
    ----------
    T : array_like, shape (4, 4)

    Returns
    -------
    xi : ndarray, shape (6,)  -- [v; omega]
    """
    T = np.asarray(T, dtype=float)
    R, p = T[:3, :3], T[:3, 3]
    omega = logSO3(R)
    th = norm(omega)
    if th < 1e-10:
        v = p
    else:
        K = hat(omega / th)
        J_inv = (np.eye(3)
                 - 0.5 * th * K
                 + (1.0 - th / 2.0 / np.tan(th / 2.0)) * K @ K)
        v = J_inv @ p
    return np.concatenate([v, omega])


def adjSE3(T):
    """
    Adjoint representation Ad_T : se(3) -> se(3).

    Ad_T = [[R,  hat(p) R],
            [0,  R       ]]

    as a 6x6 matrix acting on xi = [v; omega].

    Parameters
    ----------
    T : ndarray, shape (4, 4)

    Returns
    -------
    Ad : ndarray, shape (6, 6)
    """
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = hat(p) @ R
    Ad[3:, 3:] = R
    return Ad


def adSE3(xi):
    """
    Adjoint action of se(3) on itself: ad_xi.

    ad_xi = [[hat(omega),  hat(v)],
             [0,           hat(omega)]]

    Parameters
    ----------
    xi : array_like, shape (6,)  -- [v; omega]

    Returns
    -------
    ad : ndarray, shape (6, 6)
    """
    xi = np.asarray(xi, dtype=float).ravel()
    v, omega = xi[:3], xi[3:]
    ad = np.zeros((6, 6))
    ad[:3, :3] = hat(omega)
    ad[:3, 3:] = hat(v)
    ad[3:, 3:] = hat(omega)
    return ad


def coadSE3(xi):
    """
    Co-adjoint action: ad_xi^* : se(3)^* -> se(3)^*.

    ad_xi^* = -ad_xi^T

    Parameters
    ----------
    xi : array_like, shape (6,)

    Returns
    -------
    ad_star : ndarray, shape (6, 6)
    """
    return -adSE3(xi).T


# ---------------------------------------------------------------------------
# Inertia and momentum
# ---------------------------------------------------------------------------

def inertia_tensor_SO3(I_diag):
    """
    Construct inertia tensor as a symmetric positive definite 3x3 matrix.

    Parameters
    ----------
    I_diag : array_like, shape (3,)
        Principal moments of inertia [I1, I2, I3].

    Returns
    -------
    II : ndarray, shape (3, 3)
    """
    return np.diag(np.asarray(I_diag, dtype=float))


def inertia_tensor_SE3(m, I_diag):
    """
    Generalized inertia tensor for SE(3) (rigid body with mass and rotational inertia).

    Generalized inertia (locked inertia tensor):

        M = [[m I_3,  0    ],
             [0,      I_rot]]

    Parameters
    ----------
    m : float -- mass
    I_diag : array_like, shape (3,) -- principal moments

    Returns
    -------
    M : ndarray, shape (6, 6)
    """
    M = np.zeros((6, 6))
    M[:3, :3] = m * np.eye(3)
    M[3:, 3:] = np.diag(I_diag)
    return M


def momentum_SO3(II, omega):
    """
    Body angular momentum pi = II omega.

    Parameters
    ----------
    II : ndarray, shape (3, 3)
    omega : ndarray, shape (3,)

    Returns
    -------
    pi : ndarray, shape (3,)
    """
    return II @ omega


def momentum_SE3(M, xi):
    """
    Generalized body momentum mu = M xi.

    Parameters
    ----------
    M : ndarray, shape (6, 6)
    xi : ndarray, shape (6,)

    Returns
    -------
    mu : ndarray, shape (6,)
    """
    return M @ xi


# ---------------------------------------------------------------------------
# Numerical integration on Lie groups (Munthe-Kaas)
# ---------------------------------------------------------------------------

def rk4_SO3(R, omega_func, t, dt):
    """
    4th-order Runge-Kutta integration on SO(3) (Munthe-Kaas method).

    Integrates dR/dt = hat(omega(t, R)) R on SO(3).

    Parameters
    ----------
    R : ndarray, shape (3, 3) -- current rotation
    omega_func : callable(t, R) -> ndarray shape (3,)
    t : float -- current time
    dt : float -- step size

    Returns
    -------
    R_new : ndarray, shape (3, 3)
    """
    k1 = omega_func(t, R)
    k2 = omega_func(t + dt/2, R @ expSO3(dt/2 * k1))
    k3 = omega_func(t + dt/2, R @ expSO3(dt/2 * k2))
    k4 = omega_func(t + dt, R @ expSO3(dt * k3))
    omega_eff = (k1 + 2*k2 + 2*k3 + k4) / 6.0
    return R @ expSO3(dt * omega_eff)


def rk4_SE3(T, xi_func, t, dt):
    """
    4th-order Runge-Kutta on SE(3).

    Integrates dT/dt = hat_se3(xi(t, T)) T.

    Parameters
    ----------
    T : ndarray, shape (4, 4)
    xi_func : callable(t, T) -> ndarray shape (6,)
    t : float
    dt : float

    Returns
    -------
    T_new : ndarray, shape (4, 4)
    """
    k1 = xi_func(t, T)
    k2 = xi_func(t + dt/2, expSE3(dt/2 * k1) @ T)
    k3 = xi_func(t + dt/2, expSE3(dt/2 * k2) @ T)
    k4 = xi_func(t + dt, expSE3(dt * k3) @ T)
    xi_eff = (k1 + 2*k2 + 2*k3 + k4) / 6.0
    return expSE3(dt * xi_eff) @ T


# ---------------------------------------------------------------------------
# Frechet mean on SO(3)
# ---------------------------------------------------------------------------

def frechet_mean_SO3(Rs, weights=None, max_iter=50, tol=1e-10):
    """
    Iterative Frechet (Riemannian) mean on SO(3).

    Solves:  R_mean = argmin_R sum_i w_i d(R, R_i)^2

    via the gradient descent iteration:

        R_{k+1} = R_k exp( sum_i w_i log(R_k^T R_i) )

    Parameters
    ----------
    Rs : list of ndarray, each shape (3, 3)
    weights : array_like, shape (N,) -- must sum to 1 (default: uniform)
    max_iter : int
    tol : float

    Returns
    -------
    R_mean : ndarray, shape (3, 3)
    """
    N = len(Rs)
    if weights is None:
        weights = np.ones(N) / N
    weights = np.asarray(weights, dtype=float)
    R = Rs[0].copy()
    for _ in range(max_iter):
        delta = np.zeros(3)
        for i, Ri in enumerate(Rs):
            delta += weights[i] * logSO3(R.T @ Ri)
        if norm(delta) < tol:
            break
        R = R @ expSO3(delta)
    return project_SO3(R)


# ---------------------------------------------------------------------------
# Utility: random SO(3) and SE(3) elements
# ---------------------------------------------------------------------------

def random_SO3(rng=None):
    """Uniform random rotation matrix (Haar measure on SO(3))."""
    if rng is None:
        rng = np.random.default_rng()
    q = rng.standard_normal(4)
    q /= norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x**2 + y**2)]
    ])


def random_SE3(pos_scale=1.0, rng=None):
    """Random rigid-body transformation."""
    if rng is None:
        rng = np.random.default_rng()
    T = np.eye(4)
    T[:3, :3] = random_SO3(rng)
    T[:3, 3] = rng.standard_normal(3) * pos_scale
    return T
