"""Finite-moneyness transport field via Hamilton-Jacobi reduction
(Sec. 3.1, Eqs. 3.7-3.14, of Nakajima 2026).

Custom implementation (paper Eqs. 3.9-3.14): the HJ-reduction of the
transport field and its branch selection are specific to this paper and have
no packaged equivalent; numerical evaluation uses SymPy for the differential
algebra and NumPy for the final numeric evaluation across a moneyness grid.
"""

from __future__ import annotations

import cmath

import numpy as np
import sympy as sp

from src.hj_expansion import least_action_phi


def least_action_and_k_derivative(
    zeta: sp.Expr, V: sp.Symbol, rho: sp.Symbol, k: sp.Symbol
) -> tuple[sp.Expr, sp.Expr]:
    """Phi(k, V) and Phi_k(k, V) = partial_k Phi, from the independently
    recomputed Hamilton-Jacobi series (Eq. B.23), used in the
    finite-moneyness transport formula (Eqs. 3.11, 3.14)."""
    Phi, _, _, _ = least_action_phi(zeta, V, rho, k)
    Phi_k = sp.diff(Phi, k)
    return Phi, Phi_k


def transport_field_v0_symbolic(
    zeta: sp.Expr, V: sp.Symbol, rho: sp.Symbol, k: sp.Symbol, sign: int
) -> sp.Expr:
    """Hamilton-Jacobi-reduced transport field (Eq. 3.14):

        v_0(k,V) = -k*rho*[rho*Phi_k + sign*sqrt(2*Phi/V - (1-rho^2)*Phi_k^2)]
                   / (2*Phi - k*Phi_k)

    ``sign`` is +1 or -1, selecting one of the two algebraic branches of the
    Hamilton-Jacobi equation (3.12) solved for Phi_V (Eq. 3.13).
    """
    if sign not in (1, -1):
        raise ValueError("sign must be +1 or -1")
    Phi, Phi_k = least_action_and_k_derivative(zeta, V, rho, k)
    discriminant = 2 * Phi / V - (1 - rho**2) * Phi_k**2
    sqrt_term = sp.sqrt(discriminant)
    numerator = -k * rho * (rho * Phi_k + sign * sqrt_term)
    denominator = 2 * Phi - k * Phi_k
    return numerator / denominator


def _v0_branches_numeric(
    zeta: sp.Expr, V: sp.Symbol, rho: sp.Symbol, k: sp.Symbol
) -> tuple:
    """Lambdify Phi, Phi_k and the discriminant of Eq. 3.14 separately so the
    square root can be evaluated with `cmath.sqrt`, which (unlike
    `numpy.sqrt`) analytically continues onto the complex plane for a
    negative argument instead of returning NaN; this is required to resolve
    the sign branch by continuity when the discriminant is momentarily
    negative on the grid."""
    Phi, Phi_k = least_action_and_k_derivative(zeta, V, rho, k)
    discriminant = 2 * Phi / V - (1 - rho**2) * Phi_k**2
    denominator = 2 * Phi - k * Phi_k
    Phi_f = sp.lambdify((k, V, rho), Phi, "numpy")
    Phi_k_f = sp.lambdify((k, V, rho), Phi_k, "numpy")
    disc_f = sp.lambdify((k, V, rho), discriminant, "numpy")
    den_f = sp.lambdify((k, V, rho), denominator, "numpy")
    return Phi_f, Phi_k_f, disc_f, den_f


def _v0_at_point(
    k_val: float, V_value: float, rho_value: float, Phi_k_f, disc_f, den_f, sign: int
) -> complex:
    """Evaluate one branch of Eq. 3.14 at a single grid point using
    `cmath.sqrt` for the discriminant, so a negative discriminant yields a
    well-defined complex number rather than NaN (see `_v0_branches_numeric`)."""
    phi_k = float(Phi_k_f(k_val, V_value, rho_value))
    disc = complex(disc_f(k_val, V_value, rho_value))
    den = float(den_f(k_val, V_value, rho_value))
    sqrt_term = cmath.sqrt(disc)
    numerator = -k_val * rho_value * (rho_value * phi_k + sign * sqrt_term)
    return numerator / den


def transport_field_curve(
    zeta: sp.Expr,
    V: sp.Symbol,
    rho: sp.Symbol,
    rho_value: float,
    V_value: float,
    k_values: np.ndarray,
    k_eps: float,
) -> np.ndarray:
    """Evaluate v_0(k, V) across ``k_values`` (Eq. 3.14), selecting at each
    point the algebraic branch (sign = +-1) continuous with the previous
    point, starting from the known ATM limit v_0(0, V) = beta = 2
    (Eq. 3.21, Sec. 3.2) at the smallest |k| grid point on each side of 0.

    Points with |k| < ``k_eps`` are skipped because the representation
    (Eq. 3.11) is indeterminate at k=0 (Sec. 3, footnote 4).
    """
    k = sp.symbols("k")
    _, Phi_k_f, disc_f, den_f = _v0_branches_numeric(zeta, V, rho, k)

    results = np.full_like(k_values, np.nan, dtype=float)
    beta_atm = 2.0  # Eq. 3.21: universal zeroth-order transport coefficient

    for branch_mask in (k_values > k_eps, k_values < -k_eps):
        branch_idx = np.where(branch_mask)[0]
        # Order by increasing |k| so each step starts from the point closest to ATM.
        branch_idx = branch_idx[np.argsort(np.abs(k_values[branch_idx]))]
        previous = beta_atm
        for idx in branch_idx:
            k_val = k_values[idx]
            candidates = {
                sign: _v0_at_point(k_val, V_value, rho_value, Phi_k_f, disc_f, den_f, sign)
                for sign in (1, -1)
            }
            # Keep only (numerically) real candidates; pick the branch closest
            # in value to the previous point to enforce continuity (Eq. 3.14,
            # Sec. 3 footnote 4).
            real_candidates = {
                key: val.real for key, val in candidates.items() if abs(val.imag) < 1e-6
            }
            if not real_candidates:
                continue
            chosen_key = min(real_candidates, key=lambda key: abs(real_candidates[key] - previous))
            results[idx] = real_candidates[chosen_key]
            previous = real_candidates[chosen_key]

    return results
