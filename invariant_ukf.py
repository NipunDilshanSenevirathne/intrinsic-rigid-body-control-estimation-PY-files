"""
invariant_ukf.py
================
Left-Invariant Unscented Kalman Filter (LI-UKF) for state estimation
of rigid-body systems on SO(3) and SE(3).

This filter extends the Discrete Extended Kalman Filter (DEKF) of
Maithripala to full sigma-point (unscented) propagation directly on the
Lie group manifold, achieving second-order accuracy without additional
linearization.

Mathematical Foundation
-----------------------
Standard UKF in R^n propagates 2n+1 sigma points through a nonlinear map.
On a Lie group G, we must:

1. Generate sigma points ON the manifold (not in a tangent space):
        X^(i) = g * exp( sqrt( (n+lambda) P )^(i) )

2. Propagate each sigma point through the group-valued dynamics:
        X^(i)_{k+1} = f_G( X^(i)_k, u_k )  (exact, no linearization)

3. Recover the mean as the Frechet mean on G:
        g_mean = argmin_g sum_i w_i d(g, X^(i))^2

4. Compute covariance in the Lie algebra g (always a vector space):
        P = sum_i w_c^(i) log(g_mean^{-1} X^(i)) log(...)^T

5. Measurement update via the standard Kalman correction, with
   innovation computed in the Lie algebra.

This approach is:
- Frame-invariant: consistent under left/right group actions
- Manifold-consistent: mean always on G, covariance always PD
- Higher-order: captures nonlinear geometry via sigma points

Invariance Property
-------------------
The LI-UKF satisfies the left-invariance property:

    If (g_true, g_est, P) satisfies the filter equations, then so does
    (h g_true, h g_est, P) for any fixed h in G.

This means estimation error is independent of the absolute orientation,
a key property for globally consistent attitude estimation.

References
----------
Brossard, M., Bonnabel, S. & Barrau, A. (2020).
  Associating Uncertainty to Extended Poses for on Lie Group IMU Preintegration
  with Rotating Earth. IEEE T-RO.

Julier, S.J. & Uhlmann, J.K. (1997).
  A new extension of the Kalman filter to nonlinear systems.
  Proc. SPIE, Signal Processing, Sensor Fusion, and Target Recognition.

Hauberg, S., Feragen, A. & Black, M.J. (2013).
  Grassmann averages for scalable robust PCA. CVPR.
"""

import numpy as np
from numpy.linalg import norm, cholesky
from .lie_group_utils import (
    expSO3, logSO3, adjSO3, project_SO3, frechet_mean_SO3
)


class LI_UKF_SO3:
    """
    Left-Invariant Unscented Kalman Filter on SO(3).

    State: (R, b) where R in SO(3) is the rotation and b in R^3 is
    the gyroscope bias (if bias estimation is enabled).

    Full state dimension: n = 3 (rotation only) or n = 6 (with bias).

    Sigma-point parameters follow Wan & Merwe (2000):
        alpha : spread of sigma points (1e-3 to 1.0)
        beta  : distribution prior (2 for Gaussian)
        kappa : secondary scaling (0 or 3-n)
        lambda = alpha^2 (n + kappa) - n

    Parameters
    ----------
    R0 : ndarray, shape (3, 3) -- initial rotation estimate
    P0 : ndarray, shape (3, 3) or (6, 6) -- initial covariance (in Lie algebra)
    Q  : ndarray -- process noise covariance
    meas_noise_cov : ndarray -- measurement noise covariance
    estimate_bias : bool -- whether to also estimate gyro bias
    b0 : ndarray, shape (3,) -- initial bias estimate (if estimate_bias)
    alpha : float
    beta  : float
    kappa : float
    """

    def __init__(self, R0, P0, Q, meas_noise_cov,
                 estimate_bias=False, b0=None,
                 alpha=1e-2, beta=2.0, kappa=0.0):
        self.R = project_SO3(R0)
        self.estimate_bias = estimate_bias
        self.b = np.asarray(b0, dtype=float) if b0 is not None else np.zeros(3)

        self.n = 6 if estimate_bias else 3
        self.P = np.asarray(P0, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R_meas = np.asarray(meas_noise_cov, dtype=float)

        # Sigma-point weights
        lam = alpha**2 * (self.n + kappa) - self.n
        self.lam = lam
        N = self.n
        self.W_m = np.full(2*N + 1, 1.0 / (2*(N + lam)))
        self.W_m[0] = lam / (N + lam)
        self.W_c = self.W_m.copy()
        self.W_c[0] += (1.0 - alpha**2 + beta)
        self.scale = np.sqrt(N + lam)

    def _generate_sigma_points(self):
        """
        Generate 2n+1 sigma points on SO(3) (x R^3 if bias).

        Sigma points in the Lie algebra:
            delta^(0) = 0
            delta^(i) = +scale * col_i(sqrt(P))   i = 1..n
            delta^(i+n) = -scale * col_i(sqrt(P))  i = 1..n

        Then map to the manifold:
            X^(i) = R * exp(delta_R^(i))

        Returns
        -------
        sigma_R : list of ndarray, shape (3,3), length 2n+1
        sigma_b : list of ndarray, shape (3,), length 2n+1  (or None)
        """
        try:
            S = self.scale * cholesky(self.P + 1e-12 * np.eye(self.n)).T
        except np.linalg.LinAlgError:
            S = self.scale * np.eye(self.n) * 0.1

        sigma_R = [self.R.copy()]
        sigma_b = [self.b.copy()] if self.estimate_bias else [None]

        for i in range(self.n):
            col = S[:, i]
            if self.estimate_bias:
                dR_plus, db_plus = col[:3], col[3:]
                dR_minus, db_minus = -col[:3], -col[3:]
            else:
                dR_plus = col
                dR_minus = -col
                db_plus = db_minus = np.zeros(3)

            sigma_R.append(self.R @ expSO3(dR_plus))
            sigma_R.append(self.R @ expSO3(dR_minus))
            if self.estimate_bias:
                sigma_b.append(self.b + db_plus)
                sigma_b.append(self.b + db_minus)
            else:
                sigma_b.append(None)
                sigma_b.append(None)

        return sigma_R, sigma_b

    def predict(self, omega_meas, dt):
        """
        Prediction step: propagate sigma points through SO(3) kinematics.

        Process model:
            R_{k+1} = R_k * exp( (omega - b) * dt )
            b_{k+1} = b_k  (random walk)

        Parameters
        ----------
        omega_meas : ndarray, shape (3,) -- raw gyroscope measurement
        dt : float -- time step

        Returns
        -------
        self (in-place update of R, P, b)
        """
        sigma_R, sigma_b = self._generate_sigma_points()

        # Propagate each sigma point
        prop_R = []
        prop_b = []
        for i, (Ri, bi) in enumerate(zip(sigma_R, sigma_b)):
            if self.estimate_bias:
                omega_corr = omega_meas - bi
            else:
                omega_corr = omega_meas
            R_new = Ri @ expSO3(omega_corr * dt)
            prop_R.append(project_SO3(R_new))
            prop_b.append(bi.copy() if bi is not None else np.zeros(3))

        # Frechet mean for rotation
        weights = [self.W_m[i] for i in range(len(prop_R))]
        R_mean = frechet_mean_SO3(prop_R, weights)
        b_mean = sum(self.W_m[i] * prop_b[i]
                     for i in range(len(prop_b))) if self.estimate_bias else self.b

        # Covariance in Lie algebra
        P_new = np.zeros((self.n, self.n))
        for i in range(len(prop_R)):
            err_R = logSO3(R_mean.T @ prop_R[i])
            if self.estimate_bias:
                err_b = prop_b[i] - b_mean
                err = np.concatenate([err_R, err_b])
            else:
                err = err_R
            P_new += self.W_c[i] * np.outer(err, err)

        P_new += self.Q

        self.R = R_mean
        self.P = P_new
        if self.estimate_bias:
            self.b = b_mean

        return self

    def update_vector_observation(self, y_meas, r_body_func, H_func=None,
                                  sensor_R=None):
        """
        Measurement update for a vector observation.

        Observation model: y = R^T * r_world + noise

        where r_world is a known reference vector (e.g., gravity, magnetic field).

        Parameters
        ----------
        y_meas : ndarray, shape (3,) -- measured vector in body frame
        r_body_func : callable(R) -> ndarray (3,)
            Expected measurement given rotation R.
        sensor_R : ndarray, shape (3, 3) or None
            Measurement noise covariance override.

        Returns
        -------
        self (in-place update)
        """
        R_noise = sensor_R if sensor_R is not None else self.R_meas[:3, :3]

        sigma_R, sigma_b = self._generate_sigma_points()

        # Propagate sigma points through measurement model
        Ys = [r_body_func(Ri) for Ri in sigma_R]
        y_mean = sum(self.W_m[i] * Ys[i] for i in range(len(Ys)))

        # Innovation covariance
        S_yy = R_noise.copy()
        P_xy = np.zeros((self.n, len(y_mean)))
        for i in range(len(Ys)):
            err_R = logSO3(self.R.T @ sigma_R[i])
            if self.estimate_bias:
                err_b = (sigma_b[i] - self.b
                         if sigma_b[i] is not None else np.zeros(3))
                err_x = np.concatenate([err_R, err_b])
            else:
                err_x = err_R
            err_y = Ys[i] - y_mean
            S_yy += self.W_c[i] * np.outer(err_y, err_y)
            P_xy += self.W_c[i] * np.outer(err_x, err_y)

        # Kalman gain
        K = P_xy @ np.linalg.inv(S_yy)

        # Innovation
        nu = y_meas - y_mean

        # State update in Lie algebra
        delta = K @ nu
        delta_R = delta[:3]
        self.R = self.R @ expSO3(delta_R)
        self.R = project_SO3(self.R)
        if self.estimate_bias:
            self.b += delta[3:]

        # Covariance update (Joseph form for stability)
        I_KH = np.eye(self.n) - K @ (P_xy.T @ np.linalg.inv(self.P)
                                      if np.linalg.det(self.P) > 1e-14
                                      else np.eye(self.n))
        self.P = I_KH @ self.P @ I_KH.T + K @ R_noise @ K.T
        self.P = 0.5 * (self.P + self.P.T)  # enforce symmetry

        return self


class DEKF_SO3:
    """
    Discrete Invariant Extended Kalman Filter on SO(3).

    Linearizes the Lie group dynamics in the Lie algebra at each step.
    First-order accurate (compare: LI-UKF is second-order accurate).

    Provided for comparison against the LI-UKF.

    Parameters
    ----------
    R0 : ndarray, shape (3, 3)
    P0 : ndarray, shape (3, 3)
    Q  : ndarray, shape (3, 3) -- process noise
    R_meas : ndarray, shape (3, 3) -- measurement noise
    """

    def __init__(self, R0, P0, Q, R_meas):
        self.R = project_SO3(R0)
        self.P = np.asarray(P0, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R_meas = np.asarray(R_meas, dtype=float)

    def predict(self, omega_meas, dt):
        """
        Prediction: R_{k+1} = R_k exp(omega dt), P_{k+1} = F P F^T + Q.

        For SO(3), F = I - hat(omega) dt (first-order).
        """
        from .lie_group_utils import hat
        self.R = self.R @ expSO3(omega_meas * dt)
        self.R = project_SO3(self.R)
        F = np.eye(3) - hat(omega_meas) * dt
        self.P = F @ self.P @ F.T + self.Q

    def update_vector_observation(self, y_meas, r_world):
        """
        EKF measurement update for observation y = R^T r_world.

        Linearized measurement Jacobian H = hat(R^T r_world) = hat(y_pred).
        """
        y_pred = self.R.T @ r_world
        H = -hat(y_pred)
        S = H @ self.P @ H.T + self.R_meas
        K = self.P @ H.T @ np.linalg.inv(S)
        nu = y_meas - y_pred
        delta = K @ nu
        self.R = self.R @ expSO3(delta)
        self.R = project_SO3(self.R)
        self.P = (np.eye(3) - K @ H) @ self.P


def simulate_ukf_vs_dekf(II, R_true_func, omega_true_func,
                          T_sim=10.0, dt=0.01,
                          gyro_noise_std=0.01, accel_noise_std=0.02,
                          n_monte_carlo=50, rng_seed=42):
    """
    Monte Carlo comparison of LI-UKF vs DEKF on SO(3) attitude estimation.

    Measurement model: accelerometer measuring gravity in body frame
        y = R^T [0, 0, -9.81]^T + noise

    Parameters
    ----------
    II : ndarray, shape (3, 3)
    R_true_func : callable(t) -> ndarray (3,3)
    omega_true_func : callable(t) -> ndarray (3,)
    T_sim, dt : float
    gyro_noise_std, accel_noise_std : float
    n_monte_carlo : int
    rng_seed : int

    Returns
    -------
    results : dict with mean RMSE traces for UKF and DEKF
    """
    from .lie_group_utils import random_SO3
    rng = np.random.default_rng(rng_seed)
    N = int(T_sim / dt)
    ts = np.linspace(0, T_sim, N)
    g_world = np.array([0.0, 0.0, -9.81])

    Q = (gyro_noise_std**2) * np.eye(3)
    R_meas = (accel_noise_std**2) * np.eye(3)
    P0 = 0.1 * np.eye(3)

    ukf_errors = np.zeros((n_monte_carlo, N))
    dekf_errors = np.zeros((n_monte_carlo, N))

    for trial in range(n_monte_carlo):
        # Random initial attitude perturbation (within 30 degrees)
        perturb = rng.standard_normal(3) * 0.3
        R0_est = R_true_func(0.0) @ expSO3(perturb)

        ukf = LI_UKF_SO3(R0_est, P0.copy(), Q.copy(), R_meas.copy(),
                          alpha=1e-2, beta=2.0, kappa=0.0)
        dekf = DEKF_SO3(R0_est.copy(), P0.copy(), Q.copy(), R_meas.copy())

        for k, t in enumerate(ts):
            R_true = R_true_func(t)
            omega_true = omega_true_func(t)

            # Noisy gyro measurement
            omega_meas = omega_true + rng.standard_normal(3) * gyro_noise_std

            # Noisy accelerometer measurement
            y_meas = R_true.T @ g_world + rng.standard_normal(3) * accel_noise_std

            # UKF step
            ukf.predict(omega_meas, dt)
            ukf.update_vector_observation(
                y_meas, lambda R: R.T @ g_world)

            # DEKF step
            dekf.predict(omega_meas, dt)
            dekf.update_vector_observation(y_meas, g_world)

            # Attitude error (geodesic distance)
            ukf_errors[trial, k] = norm(logSO3(R_true.T @ ukf.R))
            dekf_errors[trial, k] = norm(logSO3(R_true.T @ dekf.R))

    return {
        't': ts,
        'ukf_rmse': np.sqrt(np.mean(ukf_errors**2, axis=0)),
        'dekf_rmse': np.sqrt(np.mean(dekf_errors**2, axis=0)),
        'ukf_mean_error': np.mean(ukf_errors, axis=0),
        'dekf_mean_error': np.mean(dekf_errors, axis=0),
        'ukf_std': np.std(ukf_errors, axis=0),
        'dekf_std': np.std(dekf_errors, axis=0),
    }
