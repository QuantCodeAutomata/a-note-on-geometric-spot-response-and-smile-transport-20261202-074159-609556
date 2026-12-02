"""Unit tests for src/models.py (zeta(V) model specifications)."""

import sympy as sp

from src.models import V, zeta_constant, zeta_heston, zeta_lognormal

xi = sp.symbols("xi", positive=True)


def test_zeta_heston_value():
    zeta = zeta_heston(xi)
    assert sp.simplify(zeta - xi * sp.sqrt(V)) == 0


def test_zeta_lognormal_value():
    zeta = zeta_lognormal(xi)
    assert sp.simplify(zeta - xi * V) == 0


def test_zeta_constant_value_and_V_independence():
    zeta = zeta_constant(xi)
    assert sp.simplify(zeta - xi) == 0
    assert sp.diff(zeta, V) == 0
