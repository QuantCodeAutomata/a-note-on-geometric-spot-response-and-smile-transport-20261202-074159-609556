"""Spot-response derivative and metric-normal interpretation (Sec. 2 and 3.1
of Nakajima 2026, "A Note on Geometric Spot Response and Smile Transport").

Custom implementation (paper Eqs. 2.13-2.19, 3.5-3.6): no library exposes the
carre-du-champ / spot-response-derivative construction for a diffusion
co-metric, so it is implemented directly with SymPy's symbolic linear algebra
and differentiation (Matrix.inv, diff), confirmed via Context7 to have no
dedicated higher-level equivalent in SymPy, skfolio, or arch.
"""

from __future__ import annotations

import sympy as sp


def covariance_tensor(zeta: sp.Expr, rho: sp.Symbol, x: sp.Symbol, V: sp.Symbol) -> sp.Matrix:
    """Diffusion co-metric a^{ij}(x, V) for the 1F SV model (Eq. 3.5):

        a = [[V, rho*sqrt(V)*zeta(V)], [rho*sqrt(V)*zeta(V), zeta(V)**2]]

    ``x`` is unused in the matrix entries (translation invariance) but kept
    as an explicit argument so the coordinate ordering (x, V) is unambiguous.
    """
    a_xx = V
    a_xV = rho * sp.sqrt(V) * zeta
    a_VV = zeta**2
    return sp.Matrix([[a_xx, a_xV], [a_xV, a_VV]])


def inverse_metric(a: sp.Matrix) -> sp.Matrix:
    """Riemannian metric g = a^{-1} (Eq. 2.17)."""
    return sp.simplify(a.inv())


def carre_du_champ(f: sp.Expr, h: sp.Expr, a: sp.Matrix, coords: list[sp.Symbol]) -> sp.Expr:
    """Gamma(f, h) = 1/2 * a^{ij} partial_i f partial_j h (Bakry-Emery carre
    du champ, footnote to Eq. 2.16)."""
    grad_f = sp.Matrix([sp.diff(f, c) for c in coords])
    grad_h = sp.Matrix([sp.diff(h, c) for c in coords])
    value = (grad_f.T * a * grad_h)[0, 0]
    return sp.simplify(sp.Rational(1, 2) * value)


def spot_response_derivative(
    f: sp.Expr, x: sp.Symbol, a: sp.Matrix, coords: list[sp.Symbol]
) -> sp.Expr:
    """D_x f = a(df, dx) / a(dx, dx) = Gamma(f, x) / Gamma(x, x) (Eq. 2.16).

    The factor 1/2 in the carre du champ cancels in the ratio, so this
    equals the raw bilinear-form ratio a(df,dx)/a(dx,dx) used in Eq. 2.16.
    """
    numerator = carre_du_champ(f, x, a, coords)
    denominator = carre_du_champ(x, x, a, coords)
    return sp.simplify(numerator / denominator)


def metric_normal_vector_field(
    x: sp.Symbol, a: sp.Matrix, coords: list[sp.Symbol]
) -> sp.Matrix:
    """X_spot = grad_g(x) / ||grad_g(x)||_g^2 (Eq. 2.19).

    The Riemannian metric tensor (lowered indices, used for the line element
    ds^2) is g_{ij} = (a^{-1})_{ij} (Eq. 2.17, see also Appendix A). The
    gradient-raising operator uses the *contravariant* components g^{ij},
    i.e. the inverse of g_{ij}, which is (a^{-1})^{-1} = a: hence
    grad_g(x)^i = a^{ij} partial_j x, using the co-metric ``a`` directly
    (not ``inverse_metric(a)``), consistently with `carre_du_champ`, which
    also contracts with ``a`` directly (Eq. 2.16).
    """
    grad_x = sp.Matrix([sp.diff(x, c) for c in coords])
    raw = a * grad_x
    norm_sq = (grad_x.T * a * grad_x)[0, 0]
    return sp.simplify(raw / norm_sq)


def apply_vector_field(vector_field: sp.Matrix, f: sp.Expr, coords: list[sp.Symbol]) -> sp.Expr:
    """Apply a vector field (as a column of components) to a scalar f:
    V[f] = sum_i V^i partial_i f."""
    return sp.simplify(sum(vector_field[i] * sp.diff(f, coords[i]) for i in range(len(coords))))


def explicit_Dx_1fsv(zeta: sp.Expr, rho: sp.Symbol, x: sp.Symbol, V: sp.Symbol) -> dict[sp.Symbol, sp.Expr]:
    """Explicit closed-form D_x for the translation-invariant 1F SV model
    (Eq. 3.6): D_x = partial_x + (rho*zeta(V)/sqrt(V)) partial_V.

    Returns the operator as a dict mapping each coordinate to its
    differential-operator coefficient, i.e. {x: 1, V: rho*zeta/sqrt(V)}.
    """
    return {x: sp.Integer(1), V: rho * zeta / sp.sqrt(V)}


def apply_explicit_Dx(f: sp.Expr, zeta: sp.Expr, rho: sp.Symbol, x: sp.Symbol, V: sp.Symbol) -> sp.Expr:
    """Apply the closed-form operator of Eq. 3.6 to a scalar f(x, V)."""
    coeffs = explicit_Dx_1fsv(zeta, rho, x, V)
    return sp.simplify(coeffs[x] * sp.diff(f, x) + coeffs[V] * sp.diff(f, V))


def derive_jet_matching_relations() -> list[sp.Eq]:
    """Re-derive the jet-matching relations (Eqs. 2.30-2.32) by substituting
    the ATM Taylor expansions of sigma(k) and v_g(k) (Eqs. 2.27-2.28) into
    D_x sigma = v_g * partial_k sigma (Eq. 2.24) and matching powers of k.

    Returns three sympy equalities:
        D_x I = beta * s
        D_x s = beta * c + eta * s
        D_x c = beta * q + 2 * eta * c + psi * s
    """
    k = sp.symbols("k")
    I, s, c, q = sp.symbols("I s c q")
    beta, eta, psi = sp.symbols("beta eta psi")
    DxI, Dxs, Dxc = sp.symbols("DxI Dxs Dxc")

    sigma = I + s * k + sp.Rational(1, 2) * c * k**2 + sp.Rational(1, 6) * q * k**3
    v_g = beta + eta * k + sp.Rational(1, 2) * psi * k**2
    rhs = sp.expand(v_g * sp.diff(sigma, k))

    eq0 = sp.Eq(DxI, rhs.coeff(k, 0))
    eq1 = sp.Eq(Dxs, rhs.coeff(k, 1))
    eq2 = sp.Eq(Dxc, 2 * rhs.coeff(k, 2))
    return [eq0, eq1, eq2]
