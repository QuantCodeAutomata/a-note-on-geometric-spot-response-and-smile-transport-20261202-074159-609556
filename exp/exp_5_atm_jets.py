"""Experiment 5: ATM transport jet coefficients and the static-dynamic
consistency relation (Sec. 3.2 and Sec. 4 of Nakajima 2026).

Reproduces:
  - beta = D_x I / s = 2, the universal zeroth-order short-maturity spot-vol
    ratio (SSR) for every zeta(V) and rho (Eq. 3.21).
  - The first transport jet eta = (D_x s - beta*c)/s (Eq. 3.19) and its
    closed form eta(V) = lambda/(3 rho sqrt(V)) (5/2 rho^2 - 2)
    - 2 rho/(3 lambda sqrt(V)) K(V) (Eq. 3.23), which contains an explicit
    Gaussian-curvature term, showing eta is not universal.
  - The static-dynamic consistency relation
    eta = -c/(2s) + 3s/I - 2s/(I rho^2) (Eq. 4.2), verified identically in
    terms of the static ATM 2-jet (I, s, c) for the Heston and log-normal
    variance models (Eq. 4.1).

Run: python -m exp.exp_5_atm_jets
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from src.atm_jets import (
    beta_coefficient,
    eta_closed_form,
    eta_coefficient,
    static_dynamic_consistency_relation,
)
from src.config import (
    ETA_ALT_RHO,
    ETA_ALT_V0,
    ETA_ALT_XI,
    HESTON_RHO,
    HESTON_V0,
    HESTON_XI,
)
from src.models import V, rho, zeta_heston, zeta_lognormal


def _evaluate_model(name: str, zeta_expr: sp.Expr, xi: sp.Symbol, xi_val: float, rho_val: float, V_val: float) -> dict:
    beta, Dx_I, s = beta_coefficient(zeta_expr, rho, V)
    eta_direct, Dx_s, c = eta_coefficient(zeta_expr, rho, V)
    eta_cf = eta_closed_form(zeta_expr, rho, V)

    eta_matches_closed_form = sp.simplify(eta_direct - eta_cf) == 0
    beta_is_universal_2 = sp.simplify(beta - 2) == 0

    consistency = static_dynamic_consistency_relation(sp.sqrt(V), s, c, rho)
    consistency_holds = sp.simplify(consistency - eta_direct) == 0

    subs = {xi: xi_val, rho: rho_val, V: V_val}
    return {
        "model": name,
        "zeta": str(zeta_expr),
        "beta": str(sp.simplify(beta)),
        "beta_is_universal_2": bool(beta_is_universal_2),
        "eta_direct": str(sp.simplify(eta_direct)),
        "eta_closed_form": str(sp.simplify(eta_cf)),
        "eta_matches_closed_form": bool(eta_matches_closed_form),
        "static_dynamic_consistency_holds_identically": bool(consistency_holds),
        "numeric": {
            "parameters": {"xi": xi_val, "rho": rho_val, "V0": V_val},
            "I": float(sp.sqrt(V).subs(subs)),
            "s": float(s.subs(subs)),
            "c": float(c.subs(subs)),
            "beta": float(sp.simplify(beta).subs(subs)) if beta.free_symbols else float(beta),
            "eta": float(eta_direct.subs(subs)),
            "eta_from_consistency_relation": float(consistency.subs(subs)),
        },
    }


def run() -> dict:
    xi = sp.symbols("xi", positive=True)

    heston = _evaluate_model(
        "heston", zeta_heston(xi), xi, HESTON_XI, HESTON_RHO, HESTON_V0
    )
    lognormal = _evaluate_model(
        "lognormal_variance", zeta_lognormal(xi), xi, ETA_ALT_XI, ETA_ALT_RHO, ETA_ALT_V0
    )

    # eta differs between the two models at matched parameter labels (xi, rho,
    # V), while beta=2 is identical: demonstrates non-universality of eta
    # (Sec. 4 discussion) versus universality of beta (Eq. 3.21).
    eta_non_universal = abs(heston["numeric"]["eta"] - lognormal["numeric"]["eta"]) > 1e-8
    beta_universal_numeric = (
        abs(heston["numeric"]["beta"] - 2.0) < 1e-10
        and abs(lognormal["numeric"]["beta"] - 2.0) < 1e-10
    )

    results = {
        "paper": "Nakajima (2026), A Note on Geometric Spot Response and Smile Transport",
        "experiment": "exp_5_atm_jets",
        "heston": heston,
        "lognormal_variance": lognormal,
        "beta_universal_across_models": bool(beta_universal_numeric),
        "eta_non_universal_across_models": bool(eta_non_universal),
    }

    RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Static plot: eta(rho) at fixed V, xi for both models, showing the
    # Gaussian-curvature-dependent departure from universality (Eq. 3.23).
    rho_grid = np.linspace(-0.95, -0.05, 40)
    zeta_h = zeta_heston(xi).subs(xi, HESTON_XI)
    zeta_l = zeta_lognormal(xi).subs(xi, ETA_ALT_XI)
    eta_h_expr = eta_closed_form(zeta_h, rho, V).subs(V, HESTON_V0)
    eta_l_expr = eta_closed_form(zeta_l, rho, V).subs(V, ETA_ALT_V0)
    eta_h_fn = sp.lambdify(rho, eta_h_expr, "numpy")
    eta_l_fn = sp.lambdify(rho, eta_l_expr, "numpy")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rho_grid, eta_h_fn(rho_grid), label="Heston ($\\zeta=\\xi\\sqrt{V}$)", color="C0")
    ax.plot(rho_grid, eta_l_fn(rho_grid), label="Log-normal variance ($\\zeta=\\xi V$)", color="C3")
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"first transport jet $\eta$")
    ax.set_title("Non-universal first transport jet (Eq. 3.23)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp5_atm_jets_eta.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "exp5_atm_jets.json", "w") as fh:
        json.dump(results, fh, indent=2)

    return results


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
