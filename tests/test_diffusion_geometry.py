"""Unit tests for src/diffusion_geometry.py (spot-response derivative and
metric-normal interpretation, exp_1)."""

import sympy as sp

from src.diffusion_geometry import (
    apply_explicit_Dx,
    apply_vector_field,
    covariance_tensor,
    derive_jet_matching_relations,
    explicit_Dx_1fsv,
    metric_normal_vector_field,
    spot_response_derivative,
)
from src.models import V, rho, zeta_heston

x = sp.symbols("x", real=True)


def test_covariance_tensor_entries_match_eq_3_5():
    zeta = zeta_heston(sp.symbols("xi", positive=True))
    a = covariance_tensor(zeta, rho, x, V)
    assert sp.simplify(a[0, 0] - V) == 0
    assert sp.simplify(a[1, 1] - zeta**2) == 0
    assert sp.simplify(a[0, 1] - rho * sp.sqrt(V) * zeta) == 0
    assert sp.simplify(a[0, 1] - a[1, 0]) == 0  # symmetric co-metric


def test_metric_normal_vector_field_reproduces_Dx():
    """X_spot[x] = 1 and X_spot[f] = D_x f for a test function f(x, V)."""
    xi = sp.symbols("xi", positive=True)
    zeta = zeta_heston(xi)
    a = covariance_tensor(zeta, rho, x, V)
    coords = [x, V]

    X_spot = metric_normal_vector_field(x, a, coords)
    assert sp.simplify(apply_vector_field(X_spot, x, coords) - 1) == 0

    f = x**2 + V**2  # arbitrary smooth test function
    lhs = apply_vector_field(X_spot, f, coords)
    rhs = spot_response_derivative(f, x, a, coords)
    assert sp.simplify(lhs - rhs) == 0


def test_explicit_Dx_matches_metric_normal_construction():
    """D_x = partial_x + (rho zeta/sqrt(V)) partial_V (Eq. 3.6) must equal
    the general metric-normal construction X_spot[f] for several test f."""
    xi = sp.symbols("xi", positive=True)
    zeta = zeta_heston(xi)
    a = covariance_tensor(zeta, rho, x, V)
    coords = [x, V]
    X_spot = metric_normal_vector_field(x, a, coords)

    for f in (x**2 + V**2, sp.sin(x) * V, x * sp.log(V)):
        lhs = apply_vector_field(X_spot, f, coords)
        rhs = apply_explicit_Dx(f, zeta, rho, x, V)
        assert sp.simplify(lhs - rhs) == 0


def test_explicit_Dx_reduces_to_partial_x_when_rho_zero():
    xi = sp.symbols("xi", positive=True)
    zeta = zeta_heston(xi)
    coeffs = explicit_Dx_1fsv(zeta, 0, x, V)
    assert coeffs[x] == 1
    assert sp.simplify(coeffs[V]) == 0


def test_jet_matching_relations_structure():
    eqs = derive_jet_matching_relations()
    assert len(eqs) == 3
    I, s, c, q = sp.symbols("I s c q")
    beta, eta, psi = sp.symbols("beta eta psi")
    DxI, Dxs, Dxc = sp.symbols("DxI Dxs Dxc")
    assert eqs[0] == sp.Eq(DxI, beta * s)
    assert sp.simplify(eqs[1].rhs - (beta * c + eta * s)) == 0
    assert sp.simplify(eqs[2].rhs - (beta * q + 2 * eta * c + psi * s)) == 0
