"""Unit tests for src/atm_jets.py (transport jet coefficients and
static-dynamic consistency relation, exp_5)."""

import sympy as sp

from src.atm_jets import (
    beta_coefficient,
    eta_closed_form,
    eta_coefficient,
    static_dynamic_consistency_relation,
)
from src.hj_expansion import atm_smile_closed_form
from src.models import V, rho, zeta_heston, zeta_lognormal

xi = sp.symbols("xi", positive=True)


def test_beta_equals_two_universally():
    """beta = D_x I / s must equal 2 for every zeta(V) (Eq. 3.21): the
    universal short-maturity spot-response of the ATM level."""
    for zeta in (zeta_heston(xi), zeta_lognormal(xi), xi + 0 * V):
        beta, _, _ = beta_coefficient(zeta, rho, V)
        assert sp.simplify(beta - 2) == 0


def test_eta_matches_closed_form():
    for zeta in (zeta_heston(xi), zeta_lognormal(xi)):
        eta_direct, _, _ = eta_coefficient(zeta, rho, V)
        eta_closed = eta_closed_form(zeta, rho, V)
        assert sp.simplify(eta_direct - eta_closed) == 0


def test_eta_not_universal_across_models():
    """eta must differ between the Heston and log-normal-variance models at
    the same (V, rho), unlike beta (Sec. 4 discussion)."""
    subs = {V: 0.04, rho: -0.7, xi: 0.3}
    eta_heston = float(eta_closed_form(zeta_heston(xi), rho, V).subs(subs))
    eta_lognormal = float(eta_closed_form(zeta_lognormal(xi), rho, V).subs(subs))
    assert abs(eta_heston - eta_lognormal) > 1e-8


def test_static_dynamic_consistency_relation_holds_for_heston():
    """eta computed directly from D_x must equal the static-dynamic relation
    eta = -c/(2s) + 3s/I - 2s/(I rho^2) built purely from (I, s, c) (Eq. 4.2)."""
    zeta = zeta_heston(xi)
    eta_direct, _, _ = eta_coefficient(zeta, rho, V)
    I, s, c = atm_smile_closed_form(zeta, V, rho)
    eta_consistency = static_dynamic_consistency_relation(I, s, c, rho)
    assert sp.simplify(eta_direct - eta_consistency) == 0


def test_static_dynamic_consistency_relation_holds_for_lognormal():
    zeta = zeta_lognormal(xi)
    eta_direct, _, _ = eta_coefficient(zeta, rho, V)
    I, s, c = atm_smile_closed_form(zeta, V, rho)
    eta_consistency = static_dynamic_consistency_relation(I, s, c, rho)
    assert sp.simplify(eta_direct - eta_consistency) == 0
