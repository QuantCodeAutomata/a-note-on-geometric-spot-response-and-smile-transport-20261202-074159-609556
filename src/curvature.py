"""Gaussian curvature of the diffusion metric for the translation-invariant
1F SV model (Appendix A of Nakajima 2026).

Custom implementation (paper Eqs. A.1-A.17): the conformal-coordinate
reduction and Gaussian-curvature formula for a 2D diffusion co-metric are
specific to this paper and have no packaged equivalent; Context7 confirms
SymPy's `diffgeom` submodule only provides generic coordinate/metric
scaffolding, not this model-specific reduction, so the reduction is coded
directly with SymPy differentiation and simplification.
"""

from __future__ import annotations

import sympy as sp

from src.diffusion_geometry import covariance_tensor, inverse_metric


def gaussian_curvature_formula(zeta: sp.Expr, V: sp.Symbol) -> sp.Expr:
    """K(V) = zeta(V) zeta'(V) / (2V) - 3 zeta(V)^2 / (4 V^2) (Eq. A.12),
    obtained from phi(y) = -1/2 log V(y) and K = -V phi''(y) (Eqs. A.8-A.11)."""
    zeta_prime = sp.diff(zeta, V)
    return sp.simplify(zeta * zeta_prime / (2 * V) - 3 * zeta**2 / (4 * V**2))


def lambda_of_V(zeta: sp.Expr, V: sp.Symbol) -> sp.Expr:
    """lambda(V) := zeta(V)/V (Eq. A.15), the diffusion coefficient of log V."""
    return sp.simplify(zeta / V)


def gaussian_curvature_lambda_form(zeta: sp.Expr, V: sp.Symbol) -> sp.Expr:
    """K = -1/4 lambda^2 + 1/2 lambda V lambda' (Eq. A.17), equivalent to
    gaussian_curvature_formula after substituting zeta = lambda * V."""
    lam = lambda_of_V(zeta, V)
    lam_prime = sp.diff(lam, V)
    return sp.simplify(-sp.Rational(1, 4) * lam**2 + sp.Rational(1, 2) * lam * V * lam_prime)


def phi_curvature(V_of_y: sp.Expr, y: sp.Symbol) -> sp.Expr:
    """K = -V(y) * phi''(y), with phi(y) = -1/2 log V(y) (Eqs. A.8-A.10),
    evaluated directly from an explicit V(y) map."""
    phi = -sp.Rational(1, 2) * sp.log(V_of_y)
    phi_yy = sp.diff(phi, y, 2)
    return sp.simplify(-V_of_y * phi_yy)


def verify_conformal_flatness(
    zeta_of_V: sp.Expr, V_of_y: sp.Expr, rho: sp.Symbol, V: sp.Symbol, y: sp.Symbol
) -> sp.Expr:
    """Verify ds^2 = (dX^2 + dy^2) / V(y) (Eq. A.7) by substituting the
    coordinate change dy = sqrt(V)/zeta(V) dV, X = (x - rho y)/sqrt(1-rho^2)
    (Eqs. A.5-A.6) into the original line element (Eq. A.4).

    ``V_of_y`` must satisfy dV/dy = zeta(V)/sqrt(V); this is asserted
    numerically by the caller / tests for the chosen explicit model.

    Returns the simplified difference between the transformed line element
    and the target conformal form; it must simplify to 0.
    """
    dx, dV, dX, dy = sp.symbols("dx dV dX dy", real=True)

    zeta_y = zeta_of_V.subs(V, V_of_y)
    dVdy = sp.diff(V_of_y, y)

    # Original line element (Eq. A.4), with zeta expressed as a function of V:
    ds2_xV = (1 / (1 - rho**2)) * (
        dx**2 / V - 2 * rho * dx * dV / (sp.sqrt(V) * zeta_of_V) + dV**2 / zeta_of_V**2
    )

    dx_sub = sp.sqrt(1 - rho**2) * dX + rho * dy
    dV_sub = dVdy * dy

    ds2_sub = ds2_xV.subs({dx: dx_sub, dV: dV_sub, V: V_of_y})
    target = (dX**2 + dy**2) / V_of_y

    return sp.simplify(sp.expand(ds2_sub) - sp.expand(target))


def diffusion_metric(zeta: sp.Expr, rho: sp.Symbol, x: sp.Symbol, V: sp.Symbol) -> sp.Matrix:
    """Convenience wrapper: g = a^{-1} for the 1F SV co-metric (Eq. A.3)."""
    a = covariance_tensor(zeta, rho, x, V)
    return inverse_metric(a)
