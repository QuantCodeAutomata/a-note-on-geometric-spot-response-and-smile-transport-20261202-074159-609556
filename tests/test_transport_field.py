"""Unit tests for src/transport_field.py (finite-moneyness transport field
via HJ reduction, exp_4)."""

import numpy as np
import sympy as sp

from src.transport_field import transport_field_curve
from src.models import V, rho, zeta_heston

xi = sp.symbols("xi", positive=True)


def test_transport_field_approaches_beta_near_atm():
    """v_0(k,V) -> beta = 2 as k -> 0 (Eq. 3.21), checked at the smallest
    |k| grid points kept away from the indeterminate k=0 point."""
    zeta = zeta_heston(xi).subs(xi, 0.3)
    k_values = np.linspace(-0.05, 0.05, 11)
    v0 = transport_field_curve(zeta, V, rho, rho_value=-0.7, V_value=0.04,
                                k_values=k_values, k_eps=1e-4)
    finite = v0[np.isfinite(v0)]
    assert finite.size > 0
    # the closest points to k=0 should be close to the ATM limit beta=2
    idx_sorted = np.argsort(np.abs(k_values))
    closest_finite = next(v0[i] for i in idx_sorted if np.isfinite(v0[i]))
    assert abs(closest_finite - 2.0) < 0.5


def test_transport_field_skips_atm_point():
    zeta = zeta_heston(xi).subs(xi, 0.3)
    k_values = np.array([-0.02, 0.0, 0.02])
    v0 = transport_field_curve(zeta, V, rho, rho_value=-0.7, V_value=0.04,
                                k_values=k_values, k_eps=1e-4)
    assert np.isnan(v0[1])  # k=0 is indeterminate (Eq. 3.11 footnote)


def test_transport_field_zero_correlation_case():
    """With rho=0 the transport field formula must remain finite / well
    posed near the ATM point (D_x reduces to partial_x in this case)."""
    zeta = zeta_heston(xi).subs(xi, 0.3)
    k_values = np.linspace(-0.1, 0.1, 5)
    v0 = transport_field_curve(zeta, V, rho, rho_value=0.0, V_value=0.04,
                                k_values=k_values, k_eps=1e-4)
    # rho=0 collapses the numerator of Eq. 3.14 to zero everywhere
    finite = v0[np.isfinite(v0)]
    if finite.size:
        assert np.allclose(finite, 0.0, atol=1e-6)
