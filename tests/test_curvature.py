"""Unit tests for src/curvature.py (Gaussian curvature of the diffusion
metric, exp_2)."""

import sympy as sp

from src.curvature import (
    gaussian_curvature_formula,
    gaussian_curvature_lambda_form,
    lambda_of_V,
    phi_curvature,
    verify_conformal_flatness,
)
from src.models import V, rho, zeta_constant, zeta_heston, zeta_lognormal

xi = sp.symbols("xi", positive=True)
y = sp.symbols("y", real=True)


def test_heston_curvature_is_negative_state_dependent():
    """zeta = xi*sqrt(V) => K(V) = zeta*zeta'/(2V) - 3 zeta^2/(4V^2)
    (Eq. A.12) reduces to K = -xi^2/(2V): negative and inversely
    proportional to V, since zeta*zeta' = xi^2/2 is constant while
    zeta^2 = xi^2 V scales with V."""
    zeta = zeta_heston(xi)
    K = gaussian_curvature_formula(zeta, V)
    assert sp.simplify(K - (-(xi**2) / (2 * V))) == 0
    assert sp.simplify(sp.diff(K, V)) != 0  # state-dependent, not constant


def test_lognormal_curvature_is_constant_negative():
    """zeta = xi*V => lambda(V) = xi is constant, so K = -1/4 lambda^2
    (Eq. A.17 with lambda' = 0) reduces to K = -xi^2/4: constant and
    negative."""
    zeta = zeta_lognormal(xi)
    K = gaussian_curvature_formula(zeta, V)
    assert sp.simplify(K - (-(xi**2) / 4)) == 0
    assert sp.simplify(sp.diff(K, V)) == 0  # constant in V


def test_constant_vol_of_var_curvature():
    """zeta = xi (constant) => K = -3 xi^2 / (4 V^2)."""
    zeta = zeta_constant(xi)
    K = gaussian_curvature_formula(zeta, V)
    assert sp.simplify(K - (-3 * xi**2 / (4 * V**2))) == 0


def test_two_curvature_formulas_agree():
    """K(V) from zeta zeta'/(2V) - 3 zeta^2/(4V^2) must equal the lambda-form
    K = -1/4 lambda^2 + 1/2 lambda V lambda' for every model (Eq. A.17)."""
    for zeta in (zeta_heston(xi), zeta_lognormal(xi), zeta_constant(xi)):
        K1 = gaussian_curvature_formula(zeta, V)
        K2 = gaussian_curvature_lambda_form(zeta, V)
        assert sp.simplify(K1 - K2) == 0


def test_conformal_flatness_heston():
    """For zeta = xi*sqrt(V), dV/dy = zeta/sqrt(V) = xi => V(y) = xi*y (up to
    a constant), and the transformed line element must equal (dX^2+dy^2)/V."""
    zeta_of_V = zeta_heston(xi)
    V_of_y = xi * y  # solves dV/dy = xi with V(0)=0 (shift irrelevant to metric)
    residual = verify_conformal_flatness(zeta_of_V, V_of_y, rho, V, y)
    assert sp.simplify(residual) == 0


def test_phi_curvature_matches_closed_form_for_heston():
    V_of_y = xi * y
    K_phi = phi_curvature(V_of_y, y)
    K_closed = sp.simplify(gaussian_curvature_formula(zeta_heston(xi), V).subs(V, V_of_y))
    assert sp.simplify(K_phi - K_closed) == 0


def test_lambda_of_V_heston():
    lam = lambda_of_V(zeta_heston(xi), V)
    assert sp.simplify(lam - xi / sp.sqrt(V)) == 0
