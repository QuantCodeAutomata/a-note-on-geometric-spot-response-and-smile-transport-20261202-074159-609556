"""Experiment 3: short-maturity implied-volatility expansion via the
Hamilton-Jacobi least-action method (Sec. 3.1-3.2 and Appendices B-C of
Nakajima 2026).

Reproduces:
  - The power-series least action Phi(r,V) = A2 r^2 + A3 r^3 + A4 r^4 + O(r^5)
    solved order by order from the Hamilton-Jacobi equation (Eqs. B.14-B.21).
  - The closed forms A2=1/(2V), A3=rho*zeta/(4V^{5/2}),
    A4=[(23 rho^2-4) zeta^2 - 8 rho^2 V zeta zeta']/(96 V^4) (Eqs. B.16-B.18).
  - The matched ATM implied-vol level, skew and curvature (I, s, c) from
    Phi(k,V) = k^2/(2 sigma_0^2) (Eqs. B.26-B.31), cross-checked against the
    paper's closed-form expressions.
  - The curvature-dependent form c = [lambda^2(2-rho^2)+8 rho^2 K]/(24 sqrt(V))
    (Eq. 3.15), and the explicit Heston reduction
    c = (2-3 rho^2) xi^2 / (24 V^{3/2}).

Run: python -m exp.exp_3_hj_expansion
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from src.config import HESTON_RHO, HESTON_V0, HESTON_XI
from src.curvature import gaussian_curvature_formula, lambda_of_V
from src.hj_expansion import atm_smile_closed_form, atm_smile_coefficients
from src.models import V, rho, zeta_heston

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run() -> dict:
    xi = sp.symbols("xi", positive=True)
    zeta = zeta_heston(xi)

    # Independently re-derived (I, s, c, A2, A3, A4) from the HJ recursion (Eqs. B.14-B.31).
    I, s, c, A2, A3, A4 = atm_smile_coefficients(zeta, V, rho)
    # Paper's closed-form (Eqs. B.29-B.31), cross-check only.
    I_cf, s_cf, c_cf = atm_smile_closed_form(zeta, V, rho)

    I_matches = sp.simplify(I - I_cf) == 0
    s_matches = sp.simplify(s - s_cf) == 0
    c_matches = sp.simplify(c - c_cf) == 0

    # Explicit closed forms for general zeta, evaluated symbolically (Eqs. B.16-B.18).
    A2_expected = sp.Rational(1, 2) / V
    A3_expected = rho * zeta / (4 * V ** sp.Rational(5, 2))
    A4_expected = (
        (23 * rho**2 - 4) * zeta**2 - 8 * rho**2 * V * zeta * sp.diff(zeta, V)
    ) / (96 * V**4)

    A2_check = sp.simplify(A2 - A2_expected) == 0
    A3_check = sp.simplify(A3 - A3_expected) == 0
    A4_check = sp.simplify(A4 - A4_expected) == 0

    # Heston closed-form reduction for c, obtained by substituting
    # zeta=xi*sqrt(V) (so lambda=xi/sqrt(V)) and the Heston Gaussian curvature
    # K=-xi^2/(2V) (Eq. A.12, Appendix A) into the curvature-dependent form
    # c=[lambda^2(2-rho^2)+8 rho^2 K]/(24 sqrt(V)) (Eq. 3.15):
    #   c = [xi^2/V (2-rho^2) - 4 rho^2 xi^2/V] / (24 sqrt(V))
    #     = (2 - 5 rho^2) xi^2 / (24 V^{3/2}).
    c_heston_expected = (2 - 5 * rho**2) * xi**2 / (24 * V ** sp.Rational(3, 2))
    c_heston_matches = sp.simplify(c - c_heston_expected) == 0

    # Curvature-dependent form of c (Eq. 3.15): c = [lambda^2(2-rho^2)+8 rho^2 K]/(24 sqrt(V)).
    lam = lambda_of_V(zeta, V)
    K = gaussian_curvature_formula(zeta, V)
    c_from_curvature = (lam**2 * (2 - rho**2) + 8 * rho**2 * K) / (24 * sp.sqrt(V))
    c_curvature_form_matches = sp.simplify(c - c_from_curvature) == 0

    # Numerical evaluation at the reference Heston point (src/config.py).
    subs = {xi: HESTON_XI, rho: HESTON_RHO, V: HESTON_V0}
    I_num, s_num, c_num = (float(I.subs(subs)), float(s.subs(subs)), float(c.subs(subs)))
    A2_num, A3_num, A4_num = (float(A2.subs(subs)), float(A3.subs(subs)), float(A4.subs(subs)))

    results = {
        "paper": "Nakajima (2026), A Note on Geometric Spot Response and Smile Transport",
        "experiment": "exp_3_hj_expansion",
        "A2": str(A2),
        "A3": str(sp.simplify(A3)),
        "A4": str(sp.simplify(A4)),
        "A2_matches_closed_form_B16": bool(A2_check),
        "A3_matches_closed_form_B17": bool(A3_check),
        "A4_matches_closed_form_B18": bool(A4_check),
        "I": str(I),
        "s": str(s),
        "c": str(c),
        "I_matches_paper_closed_form": bool(I_matches),
        "s_matches_paper_closed_form": bool(s_matches),
        "c_matches_paper_closed_form": bool(c_matches),
        "c_curvature_dependent_form_matches": bool(c_curvature_form_matches),
        "c_heston_reduction_matches": bool(c_heston_matches),
        "heston_reference_point": {"V0": HESTON_V0, "xi": HESTON_XI, "rho": HESTON_RHO},
        "numeric_at_reference": {
            "I": I_num,
            "s": s_num,
            "c": c_num,
            "A2": A2_num,
            "A3": A3_num,
            "A4": A4_num,
        },
    }

    # Static plot: ATM skew s(rho) and curvature c(rho) at fixed V, xi (Heston), Eq. 3.15.
    rho_grid = np.linspace(-0.95, 0.95, 60)
    s_fn = sp.lambdify(rho, s.subs({xi: HESTON_XI, V: HESTON_V0}), "numpy")
    c_fn = sp.lambdify(rho, c.subs({xi: HESTON_XI, V: HESTON_V0}), "numpy")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(rho_grid, s_fn(rho_grid), color="C0")
    axes[0].axhline(0, color="gray", linewidth=0.5)
    axes[0].set_xlabel(r"$\rho$")
    axes[0].set_ylabel("ATM skew $s$")
    axes[0].set_title("ATM skew vs correlation (Eq. B.30)")

    axes[1].plot(rho_grid, c_fn(rho_grid), color="C1")
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].set_xlabel(r"$\rho$")
    axes[1].set_ylabel("ATM curvature $c$")
    axes[1].set_title("ATM curvature vs correlation (Eq. B.31)")
    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "exp3_hj_expansion_atm_smile.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "exp3_hj_expansion.json", "w") as fh:
        json.dump(results, fh, indent=2)

    return results


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
