"""Experiment 2: Gaussian curvature of the diffusion metric for the
translation-invariant 1F SV model (Appendix A of Nakajima 2026).

Reproduces:
  - Conformal flatness of the diffusion metric in coordinates (X, y), with
    dy = sqrt(V)/zeta(V) dV and X = (x - rho y)/sqrt(1-rho^2) (Eqs. A.5-A.7).
  - The Gaussian curvature formula K(V) = zeta zeta'/(2V) - 3 zeta^2/(4V^2)
    (Eq. A.12) and its equivalent form K = -1/4 lambda^2 + 1/2 lambda V lambda'
    with lambda = zeta/V (Eq. A.17).
  - Numerical curvature values for three zeta(V) specifications:
    Heston/3-2-type (zeta = xi*sqrt(V)), log-normal variance (zeta = xi*V),
    and constant vol-of-variance (zeta = xi).

Run: python -m exp.exp_2_gaussian_curvature
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from src.config import (
    CONSTVOV_RHO,
    CONSTVOV_V0,
    CONSTVOV_XI,
    HESTON_RHO,
    HESTON_V0,
    HESTON_XI,
    LOGNORMAL_RHO,
    LOGNORMAL_V0,
    LOGNORMAL_XI,
)
from src.curvature import (
    gaussian_curvature_formula,
    gaussian_curvature_lambda_form,
    lambda_of_V,
    verify_conformal_flatness,
)
from src.models import V, zeta_constant, zeta_heston, zeta_lognormal

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run() -> dict:
    rho = sp.symbols("rho", real=True)
    xi = sp.symbols("xi", positive=True)
    y = sp.symbols("y", real=True)

    models = {
        "heston": {"zeta": zeta_heston(xi), "xi": HESTON_XI, "rho": HESTON_RHO, "V0": HESTON_V0},
        "lognormal": {
            "zeta": zeta_lognormal(xi),
            "xi": LOGNORMAL_XI,
            "rho": LOGNORMAL_RHO,
            "V0": LOGNORMAL_V0,
        },
        "const_vol_of_var": {
            "zeta": zeta_constant(xi),
            "xi": CONSTVOV_XI,
            "rho": CONSTVOV_RHO,
            "V0": CONSTVOV_V0,
        },
    }

    results: dict = {
        "paper": "Nakajima (2026), A Note on Geometric Spot Response and Smile Transport",
        "experiment": "exp_2_gaussian_curvature",
        "models": {},
    }

    for name, spec in models.items():
        zeta = spec["zeta"]
        K_direct = gaussian_curvature_formula(zeta, V)
        K_lambda = gaussian_curvature_lambda_form(zeta, V)
        forms_agree = sp.simplify(K_direct - K_lambda) == 0
        lam = lambda_of_V(zeta, V)

        K_numeric = float(K_direct.subs({xi: spec["xi"], V: spec["V0"]}))
        is_V_independent = sp.simplify(sp.diff(K_direct, V)) == 0

        results["models"][name] = {
            "zeta_V": str(zeta),
            "K_formula_direct": str(K_direct),
            "K_formula_lambda_form": str(K_lambda),
            "two_forms_agree": bool(forms_agree),
            "lambda_V": str(lam),
            "K_numeric_at_V0": K_numeric,
            "V0_used": spec["V0"],
            "xi_used": spec["xi"],
            "curvature_is_V_independent": bool(is_V_independent),
            "sign": "negative" if K_numeric < 0 else ("positive" if K_numeric > 0 else "zero"),
        }

    # Explicit Heston special case: K should equal -xi^2/(2V) (state-dependent).
    zeta_h = zeta_heston(xi)
    K_heston = gaussian_curvature_formula(zeta_h, V)
    heston_matches_minus_xi2_over_2V = sp.simplify(K_heston - (-(xi**2) / (2 * V))) == 0
    results["heston_closed_form_check"] = {
        "formula": "K = -xi^2 / (2V)",
        "matches": bool(heston_matches_minus_xi2_over_2V),
    }

    # Log-normal special case: K should equal -xi^2/4 (constant).
    zeta_l = zeta_lognormal(xi)
    K_lognormal = gaussian_curvature_formula(zeta_l, V)
    lognormal_matches_minus_xi2_over_4 = sp.simplify(K_lognormal - (-(xi**2) / 4)) == 0
    results["lognormal_closed_form_check"] = {
        "formula": "K = -xi^2 / 4",
        "matches": bool(lognormal_matches_minus_xi2_over_4),
    }

    # Conformal flatness check for an explicit, invertible V(y) map.
    # Choose zeta(V) = xi*sqrt(V) (Heston) => dV/dy = zeta/sqrt(V) = xi => V(y) = xi*y
    # (up to an additive constant, set to zero), satisfying the defining ODE exactly.
    V_of_y = xi * y
    conformal_residual = verify_conformal_flatness(zeta_h, V_of_y, rho, V, y)
    results["conformal_flatness_residual_heston"] = str(conformal_residual)
    results["conformal_flatness_verified"] = bool(conformal_residual == 0)

    # Static plot: K(V) for the three models over a representative V range.
    V_grid = np.linspace(0.01, 0.10, 200)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, spec in models.items():
        K_fn = sp.lambdify(V, models_K_expr(spec["zeta"], spec["xi"], xi), "numpy")
        K_values = np.broadcast_to(np.asarray(K_fn(V_grid), dtype=float), V_grid.shape)
        ax.plot(V_grid, K_values, label=f"{name} ($\\xi$={spec['xi']})")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("instantaneous variance $V$")
    ax.set_ylabel("Gaussian curvature $K(V)$")
    ax.set_title("Diffusion-metric Gaussian curvature (Appendix A, Eq. A.12)")
    ax.legend()
    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "exp2_gaussian_curvature.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "exp2_gaussian_curvature.json", "w") as fh:
        json.dump(results, fh, indent=2)

    return results


def models_K_expr(zeta: sp.Expr, xi_value: float, xi_symbol: sp.Symbol) -> sp.Expr:
    """Substitute the numeric xi into the symbolic curvature formula, keeping V free."""
    K = gaussian_curvature_formula(zeta, V)
    return K.subs(xi_symbol, xi_value)


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
