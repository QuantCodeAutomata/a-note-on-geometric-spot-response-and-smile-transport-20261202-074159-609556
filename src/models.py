"""Symbolic specifications of zeta(V) for the translation-invariant 1F Markov
diffusion SV model dV_t = b(V_t) dt + zeta(V_t) dW^2_t (Sec. 3, Eq. 3.3).

The paper states that D_x, the Gaussian curvature K, the least-action
expansion, the transport field v_0, and the ATM jets (beta, eta) depend only
on zeta(V) and rho, never on the drift b(V) (Sec. 3, remark after Eq. 3.6;
Sec. 4, Discussion). Hence only zeta(V) is modeled symbolically here; b(V) is
kept only as a config-level annotation for completeness (e.g. Heston mean
reversion), never used in any computation.
"""

import sympy as sp

V = sp.symbols("V", positive=True)
rho = sp.symbols("rho", real=True)


def zeta_heston(xi: sp.Expr | float) -> sp.Expr:
    """zeta(V) = xi * sqrt(V): Heston and 3/2-type square-root vol-of-vol."""
    return xi * sp.sqrt(V)


def zeta_lognormal(xi: sp.Expr | float) -> sp.Expr:
    """zeta(V) = xi * V: log-normal variance (GARCH-diffusion-type) model."""
    return xi * V


def zeta_constant(xi: sp.Expr | float) -> sp.Expr:
    """zeta(V) = xi: constant volatility-of-variance."""
    return xi + 0 * V
