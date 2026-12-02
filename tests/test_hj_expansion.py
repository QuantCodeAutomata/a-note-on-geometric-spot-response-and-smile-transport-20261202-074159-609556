"""Unit tests for src/hj_expansion.py (least-action HJ expansion, exp_3)."""

import sympy as sp

from src.hj_expansion import (
    atm_smile_closed_form,
    atm_smile_coefficients,
    solve_least_action_coefficients,
)
from src.models import V, rho, zeta_heston

xi = sp.symbols("xi", positive=True)


def test_A2_universal():
    """A2 = 1/(2V) regardless of zeta (Eq. B.16/B.19)."""
    for zeta in (zeta_heston(xi), xi * V, xi + 0 * V):
        A2, _, _ = solve_least_action_coefficients(zeta, V, rho)
        assert sp.simplify(A2 - sp.Rational(1, 2) / V) == 0


def test_heston_least_action_coefficients():
    """For zeta = xi*sqrt(V): A2=1/(2V), A3=rho*xi/(4V^2),
    A4=(19 rho^2 - 4) xi^2 / (96 V^3), the Heston specialization of
    Appendix C's general A2/A3/A4 formulas."""
    zeta = zeta_heston(xi)
    A2, A3, A4 = solve_least_action_coefficients(zeta, V, rho)
    assert sp.simplify(A2 - sp.Rational(1, 2) / V) == 0
    assert sp.simplify(A3 - rho * xi / (4 * V**2)) == 0
    assert sp.simplify(A4 - (19 * rho**2 - 4) * xi**2 / (96 * V**3)) == 0


def test_atm_smile_coefficients_match_closed_form():
    """The coefficients extracted from the series must equal the paper's
    closed-form ATM level/skew/curvature (Eqs. B.29-B.31) for Heston and for
    a log-normal-variance zeta."""
    for zeta in (zeta_heston(xi), xi * V):
        I1, s1, c1, _, _, _ = atm_smile_coefficients(zeta, V, rho)
        I2, s2, c2 = atm_smile_closed_form(zeta, V, rho)
        assert sp.simplify(I1 - I2) == 0
        assert sp.simplify(s1 - s2) == 0
        assert sp.simplify(c1 - c2) == 0


def test_heston_atm_level_skew_curvature_explicit():
    """Explicit Heston ATM 2-jet from Eq. 3.15/4.1 with lambda=xi/sqrt(V)
    and K=-xi^2/(2V): I=sqrt(V), s=rho*xi/(4*sqrt(V)),
    c = [lambda^2(2-rho^2) + 8 rho^2 K] / (24 sqrt(V))
      = (2 - 5 rho^2) xi^2 / (24 V^{3/2})."""
    zeta = zeta_heston(xi)
    I, s, c, _, _, _ = atm_smile_coefficients(zeta, V, rho)
    assert sp.simplify(I - sp.sqrt(V)) == 0
    assert sp.simplify(s - rho * xi / (4 * sp.sqrt(V))) == 0
    assert sp.simplify(c - (2 - 5 * rho**2) * xi**2 / (24 * V ** sp.Rational(3, 2))) == 0


def test_atm_level_is_sqrt_V_numerically():
    zeta = zeta_heston(xi)
    I, _, _, _, _, _ = atm_smile_coefficients(zeta, V, rho)
    val = float(I.subs({V: 0.04}))
    assert abs(val - 0.2) < 1e-10
