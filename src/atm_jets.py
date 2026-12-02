"""ATM transport jet coefficients and the static-dynamic consistency relation
(Sec. 3.2 and Sec. 4 of Nakajima 2026).

Custom implementation (paper Eqs. 3.18-3.23, 4.1-4.2): the ATM jet algebra
and the static-dynamic consistency relation are specific results of this
paper; they are derived directly with SymPy differentiation and algebraic
simplification, with no packaged equivalent (confirmed via Context7 for
SymPy, which provides only generic symbolic tools, not this derivation).
"""

from __future__ import annotations

import sympy as sp

from src.curvature import gaussian_curvature_formula, lambda_of_V


def apply_Dx_translation_invariant(f: sp.Expr, zeta: sp.Expr, rho: sp.Symbol, V: sp.Symbol) -> sp.Expr:
    """D_x f = rho * zeta(V) / sqrt(V) * partial_V f for any f = f(V) in the
    translation-invariant class (Eq. 3.7): the direct x-derivative vanishes
    because the ATM smile coefficients depend only on V, not on x."""
    return sp.simplify(rho * zeta / sp.sqrt(V) * sp.diff(f, V))


def beta_coefficient(zeta: sp.Expr, rho: sp.Symbol, V: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """beta = D_x I / s (Eq. 3.18), with I = sqrt(V), s = rho*lambda/4
    (Eqs. 3.15/B.29-B.30). Returns (beta, D_x I, s); beta should simplify to 2
    (Eq. 3.21) for every zeta(V)."""
    I = sp.sqrt(V)
    lam = lambda_of_V(zeta, V)
    s = rho * lam / 4
    Dx_I = apply_Dx_translation_invariant(I, zeta, rho, V)
    beta = sp.simplify(Dx_I / s)
    return beta, Dx_I, s


def eta_coefficient(zeta: sp.Expr, rho: sp.Symbol, V: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """eta = (D_x s - beta * c) / s (Eq. 3.19), using beta = 2 (Eq. 3.21) and
    c from the ATM curvature formula (Eq. 3.15/B.32). Returns
    (eta, D_x s, c)."""
    lam = lambda_of_V(zeta, V)
    s = rho * lam / 4
    K = gaussian_curvature_formula(zeta, V)
    c = (lam**2 * (2 - rho**2) + 8 * rho**2 * K) / (24 * sp.sqrt(V))

    Dx_s = apply_Dx_translation_invariant(s, zeta, rho, V)
    beta = sp.Integer(2)
    eta = sp.simplify((Dx_s - beta * c) / s)
    return eta, Dx_s, c


def eta_closed_form(zeta: sp.Expr, rho: sp.Symbol, V: sp.Symbol) -> sp.Expr:
    """Closed-form eta (Eq. 3.23):
        eta(V) = lambda/(3 rho sqrt(V)) * (5/2 rho^2 - 2)
                 - 2 rho / (3 lambda sqrt(V)) * K(V)
    Used only to cross-check `eta_coefficient`."""
    lam = lambda_of_V(zeta, V)
    K = gaussian_curvature_formula(zeta, V)
    eta = lam / (3 * rho * sp.sqrt(V)) * (sp.Rational(5, 2) * rho**2 - 2) - 2 * rho / (
        3 * lam * sp.sqrt(V)
    ) * K
    return sp.simplify(eta)


def static_dynamic_consistency_relation(
    I: sp.Expr, s: sp.Expr, c: sp.Expr, rho: sp.Symbol
) -> sp.Expr:
    """eta = -c/(2s) + 3s/I - 2s/(I*rho^2) (Eq. 4.2): the static-dynamic
    consistency relation expressed purely in terms of the static ATM 2-jet
    (I, s, c) and rho, eliminating lambda and K."""
    return sp.simplify(-c / (2 * s) + 3 * s / I - 2 * s / (I * rho**2))
