"""
tests/test_lie_group_utils.py
=============================
Unit tests for core Lie group operations.

Tests verify:
- Group axioms (closure, identity, inverse, associativity)
- hat/vee isomorphism properties
- Exponential/logarithm inverse relationship
- Adjoint representation properties
- Numerical accuracy of integration schemes
"""

import numpy as np
import pytest
from numpy.linalg import norm
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.lie_group_utils import (
    hat, vee, expSO3, logSO3, expSE3, logSE3,
    adjSO3, adSO3, coadSO3, adjSE3, adSE3,
    project_SO3, geodesic_distance_SO3, morse_function_SO3,
    inertia_tensor_SO3, momentum_SO3, frechet_mean_SO3,
    random_SO3, random_SE3, rk4_SO3
)


class TestHatVee:
    """Tests for hat/vee isomorphism."""

    def test_hat_skew_symmetry(self):
        """hat(v) must be skew-symmetric."""
        v = np.array([1.0, 2.0, 3.0])
        H = hat(v)
        assert np.allclose(H + H.T, 0), "hat(v) is not skew-symmetric"

    def test_hat_cross_product(self):
        """hat(v) w == v cross w."""
        v = np.array([1.0, 2.0, 3.0])
        w = np.array([4.0, 5.0, 6.0])
        assert np.allclose(hat(v) @ w, np.cross(v, w))

    def test_vee_hat_inverse(self):
        """vee(hat(v)) == v."""
        v = np.random.randn(3)
        assert np.allclose(vee(hat(v)), v)

    def test_hat_vee_inverse(self):
        """hat(vee(A)) == A for skew-symmetric A."""
        v = np.random.randn(3)
        A = hat(v)
        assert np.allclose(hat(vee(A)), A)

    def test_lie_bracket_property(self):
        """[hat(v1), hat(v2)] == hat(v1 x v2)."""
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        bracket = hat(v1) @ hat(v2) - hat(v2) @ hat(v1)
        expected = hat(np.cross(v1, v2))
        assert np.allclose(bracket, expected)


class TestExpLogSO3:
    """Tests for exponential and logarithmic maps on SO(3)."""

    def test_exp_gives_rotation(self):
        """exp(hat(v)) must be in SO(3)."""
        for _ in range(10):
            v = np.random.randn(3)
            R = expSO3(v)
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
            assert abs(np.linalg.det(R) - 1.0) < 1e-10

    def test_exp_log_inverse_small_angle(self):
        """log(exp(v)) == v for small ||v||."""
        v = np.array([0.1, -0.2, 0.15])
        assert np.allclose(logSO3(expSO3(v)), v, atol=1e-10)

    def test_exp_log_inverse_large_angle(self):
        """log(exp(v)) == v for ||v|| < pi."""
        v = np.array([1.0, -0.8, 0.6])
        assert np.allclose(logSO3(expSO3(v)), v, atol=1e-10)

    def test_exp_identity(self):
        """exp(0) == I."""
        assert np.allclose(expSO3(np.zeros(3)), np.eye(3))

    def test_log_identity(self):
        """log(I) == 0."""
        assert np.allclose(logSO3(np.eye(3)), np.zeros(3))

    def test_group_homomorphism(self):
        """exp(v1 + v2) != exp(v1) exp(v2) in general, but R1 R2 in SO(3)."""
        R1 = expSO3(np.array([0.3, 0.1, -0.2]))
        R2 = expSO3(np.array([-0.1, 0.4, 0.2]))
        R12 = R1 @ R2
        # Check R12 is still in SO(3)
        assert np.allclose(R12 @ R12.T, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(R12) - 1.0) < 1e-10

    def test_adjoint_equivariance(self):
        """exp(Ad_R v) == R exp(v) R^T."""
        R = expSO3(np.array([0.5, -0.3, 0.2]))
        v = np.array([0.1, 0.2, -0.15])
        lhs = expSO3(R @ v)
        rhs = R @ expSO3(v) @ R.T
        assert np.allclose(lhs, rhs, atol=1e-10)


class TestExpLogSE3:
    """Tests for exponential and logarithmic maps on SE(3)."""

    def test_exp_gives_se3_element(self):
        """expSE3(xi) must be a valid SE(3) element."""
        xi = np.array([1.0, 0.5, -0.3, 0.2, -0.1, 0.4])
        T = expSE3(xi)
        assert T.shape == (4, 4)
        assert np.allclose(T[3, :], [0, 0, 0, 1])
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)

    def test_exp_log_inverse_se3(self):
        """logSE3(expSE3(xi)) == xi."""
        xi = np.array([1.0, 0.5, -0.3, 0.2, -0.1, 0.4])
        assert np.allclose(logSE3(expSE3(xi)), xi, atol=1e-9)

    def test_exp_identity_se3(self):
        """expSE3(0) == I_4."""
        assert np.allclose(expSE3(np.zeros(6)), np.eye(4))


class TestAdjointRepresentations:
    """Tests for adjoint and co-adjoint representations."""

    def test_adjoint_so3_is_rotation(self):
        """Ad_R on SO(3) is just multiplication by R."""
        R = expSO3(np.array([0.3, -0.2, 0.1]))
        omega = np.array([1.0, 2.0, 3.0])
        assert np.allclose(adjSO3(R) @ omega, R @ omega)

    def test_adjoint_composition(self):
        """Ad_{R1 R2} = Ad_{R1} Ad_{R2}."""
        R1 = expSO3(np.array([0.3, 0.1, -0.2]))
        R2 = expSO3(np.array([-0.1, 0.4, 0.2]))
        lhs = adjSO3(R1 @ R2)
        rhs = adjSO3(R1) @ adjSO3(R2)
        assert np.allclose(lhs, rhs)

    def test_ad_skew_symmetry(self):
        """ad_omega is skew-symmetric: hat(omega x v) = [hat(omega), hat(v)]."""
        omega = np.array([1.0, 2.0, 3.0])
        xi = np.array([0.5, -1.0, 0.3])
        result = adSO3(omega) @ xi
        expected = np.cross(omega, xi)
        assert np.allclose(result, expected)

    def test_adjoint_se3_shape(self):
        """adjSE3 returns a 6x6 matrix."""
        T = expSE3(np.array([1.0, 0.5, -0.3, 0.2, -0.1, 0.4]))
        Ad = adjSE3(T)
        assert Ad.shape == (6, 6)


class TestProjectSO3:
    """Tests for SO(3) projection."""

    def test_projection_gives_rotation(self):
        """project_SO3(M) must be in SO(3)."""
        M = np.random.randn(3, 3)
        R = project_SO3(M)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(R) - 1.0) < 1e-10

    def test_projection_is_idempotent(self):
        """project_SO3(R) == R for R in SO(3)."""
        R = expSO3(np.array([0.5, -0.3, 0.2]))
        assert np.allclose(project_SO3(R), R, atol=1e-10)


class TestMorseFunction:
    """Tests for Morse function on SO(3)."""

    def test_zero_at_identity(self):
        """Phi(I) == 0."""
        phi, _ = morse_function_SO3(np.eye(3))
        assert abs(phi) < 1e-12

    def test_nonnegative(self):
        """Phi(R) >= 0 for all R."""
        for _ in range(20):
            R = random_SO3()
            phi, _ = morse_function_SO3(R)
            assert phi >= -1e-12

    def test_gradient_at_identity(self):
        """grad Phi(I) == 0."""
        _, grad = morse_function_SO3(np.eye(3))
        assert np.allclose(grad, 0, atol=1e-12)

    def test_maximum_value(self):
        """Phi(R) <= 4 (since tr(I-R) <= 4 for R in SO(3))."""
        for _ in range(20):
            R = random_SO3()
            phi, _ = morse_function_SO3(R)
            assert phi <= 4.0 + 1e-10


class TestFrechetMean:
    """Tests for Frechet mean on SO(3)."""

    def test_mean_of_single(self):
        """Frechet mean of one rotation is itself."""
        R = random_SO3()
        mean = frechet_mean_SO3([R])
        assert np.allclose(mean, R, atol=1e-8)

    def test_mean_in_SO3(self):
        """Frechet mean must be in SO(3)."""
        Rs = [random_SO3() for _ in range(5)]
        mean = frechet_mean_SO3(Rs)
        assert np.allclose(mean.T @ mean, np.eye(3), atol=1e-8)
        assert abs(np.linalg.det(mean) - 1.0) < 1e-8

    def test_mean_near_cluster(self):
        """Mean of nearby rotations should be near each rotation."""
        R0 = random_SO3()
        Rs = [R0 @ expSO3(np.random.randn(3) * 0.05) for _ in range(10)]
        mean = frechet_mean_SO3(Rs)
        dist = geodesic_distance_SO3(mean, R0)
        assert dist < 0.2


class TestRK4SO3:
    """Tests for Lie group integrator."""

    def test_constant_omega_gives_rotation(self):
        """Constant angular velocity integrates to exp(omega * T)."""
        omega = np.array([0.0, 0.0, 1.0])  # rotation about z
        dt = 0.001
        N = 1000
        R = np.eye(3)
        for k in range(N):
            R = rk4_SO3(R, lambda t, R: omega, k * dt, dt)
        R_expected = expSO3(omega * N * dt)
        assert np.allclose(R, R_expected, atol=1e-4)

    def test_stays_in_SO3(self):
        """RK4 integration stays on SO(3)."""
        omega_func = lambda t, R: np.sin(t) * np.array([1.0, 0.5, -0.3])
        R = np.eye(3)
        for k in range(100):
            R = rk4_SO3(R, omega_func, k * 0.01, 0.01)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-8)
        assert abs(np.linalg.det(R) - 1.0) < 1e-8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
