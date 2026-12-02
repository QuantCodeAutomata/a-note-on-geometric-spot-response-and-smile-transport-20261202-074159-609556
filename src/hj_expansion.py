"""Short-maturity implied-volatility expansion via the Hamilton-Jacobi least
action (Sec. 3.1-3.2 and Appendices B-C of Nakajima 2026).

Custom implementation (paper Eqs. B.11-B.32, Appendix C): the least-action
power-series recursion for a 2D eikonal/Hamilton-Jacobi equation with a
quadratic Hamiltonian is specific to this paper's model class; Context7
confirms SymPy has no dedicated Hamilton-Jacobi solver, so the recursion is
solved order-by-order directly with SymPy equation solving (`sp.solve`) on
the coefficients of the power series, exactly mirroring Appendix B/C.
"""

from __future__ import annotations

import sympy as sp


def solve_least_action_coefficients(
    zeta: sp.Expr, V: sp.Symbol, rho: sp.Symbol
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Solve the Hamilton-Jacobi recursion for A2(V), A3(V), A4(V) in the
    expansion Phi(r, V) = A2 r^2 + A3 r^3 + A4 r^4 + O(r^5) (Eq. B.14),
    obtained by substituting into
        Phi = 1/2 V Phi_r^2 + rho sqrt(V) zeta Phi_r Phi_V + 1/2 zeta^2 Phi_V^2  (Eq. B.15)
    and matching powers of r (Eqs. B.19-B.21, Appendix C).

    Returns (A2, A3, A4) as sympy expressions in V. For zeta(V) = xi*sqrt(V)
    (Heston-type) this reproduces Eqs. B.16-B.18 exactly.
    """
    # Order r^2: A2 = 2 V A2^2  =>  A2 = 1/(2V), the nonzero root (Eq. B.16, B.19).
    A2 = sp.Rational(1, 2) / V
    A2_prime = sp.diff(A2, V)

    # Order r^3: A3 = 6 V A2 A3 + 2 rho sqrt(V) zeta A2 A2'  (Eq. B.20).
    A3_sym = sp.symbols("A3_tmp")
    eq3 = sp.Eq(A3_sym, 6 * V * A2 * A3_sym + 2 * rho * sp.sqrt(V) * zeta * A2 * A2_prime)
    A3 = sp.simplify(sp.solve(eq3, A3_sym)[0])
    A3_prime = sp.diff(A3, V)

    # Order r^4 (Eq. B.21 / Appendix C, Eq. C.6):
    #   A4 = V/2 (9 A3^2 + 16 A2 A4) + rho sqrt(V) zeta (2 A2 A3' + 3 A3 A2') + zeta^2/2 (A2')^2
    A4_sym = sp.symbols("A4_tmp")
    eq4 = sp.Eq(
        A4_sym,
        V / 2 * (9 * A3**2 + 16 * A2 * A4_sym)
        + rho * sp.sqrt(V) * zeta * (2 * A2 * A3_prime + 3 * A3 * A2_prime)
        + zeta**2 / 2 * A2_prime**2,
    )
    A4 = sp.simplify(sp.solve(eq4, A4_sym)[0])

    return A2, A3, A4


def least_action_phi(
    zeta: sp.Expr, V: sp.Symbol, rho: sp.Symbol, k: sp.Symbol
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    """Phi(k, V) as a function of log-moneyness k, via r0 = x0 - x_K = -k
    (Eq. B.22-B.23): Phi(k,V) = A2 k^2 - A3 k^3 + A4 k^4 + O(k^5).

    Returns (Phi, A2, A3, A4).
    """
    A2, A3, A4 = solve_least_action_coefficients(zeta, V, rho)
    r = -k
    Phi = sp.expand(A2 * r**2 + A3 * r**3 + A4 * r**4)
    return Phi, A2, A3, A4


def atm_smile_coefficients(
    zeta: sp.Expr, V: sp.Symbol, rho: sp.Symbol
) -> tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr, sp.Expr, sp.Expr]:
    """Match Phi(k,V) = k^2 / (2 sigma_0(k,V)^2) (Eq. B.26) against the ATM
    expansion sigma_0 = I + s k + c k^2/2 + O(k^3) (Eq. B.27), whose square
    gives k^2/(2 sigma_0^2) = k^2/(2I^2) - (s/I^3) k^3
          + (3 s^2/(2 I^4) - c/(2 I^3)) k^4 + O(k^5)        (Eq. B.28).

    Matching coefficients of k^2, k^3, k^4 against Phi = A2 k^2 - A3 k^3
    + A4 k^4 (Eq. B.23) gives:
        I = sqrt(V)                       (from A2 = 1/(2 I^2))
        s = A3 * I^3                      (from -A3 = -s/I^3)
        c = 3 s^2 / I - 2 I^3 A4          (from A4 = 3 s^2/(2I^4) - c/(2I^3))

    Returns (I, s, c, A2, A3, A4).
    """
    k = sp.symbols("k")
    Phi, A2, A3, A4 = least_action_phi(zeta, V, rho, k)

    I = sp.sqrt(V)
    s = sp.simplify(A3 * I**3)
    c = sp.simplify(3 * s**2 / I - 2 * I**3 * A4)
    return I, s, c, A2, A3, A4


def atm_smile_closed_form(zeta: sp.Expr, V: sp.Symbol, rho: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    """Closed-form ATM level/skew/curvature exactly as stated in the paper
    (Eqs. B.29-B.31):
        I = sqrt(V)
        s = rho*zeta/(4V) = rho*lambda/4
        c = [4 rho^2 V zeta zeta' + (2 - 7 rho^2) zeta^2] / (24 V^{5/2})
    Used only to cross-check the independently re-derived coefficients from
    `atm_smile_coefficients`.
    """
    zeta_prime = sp.diff(zeta, V)
    I = sp.sqrt(V)
    s = rho * zeta / (4 * V)
    c = (4 * rho**2 * V * zeta * zeta_prime + (2 - 7 * rho**2) * zeta**2) / (24 * V ** sp.Rational(5, 2))
    return I, sp.simplify(s), sp.simplify(c)
