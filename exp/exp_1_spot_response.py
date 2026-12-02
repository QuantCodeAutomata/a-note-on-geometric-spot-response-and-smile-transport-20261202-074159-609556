"""Experiment 1: spot-response derivative and metric-normal interpretation
for the translation-invariant 1F Markov diffusion SV model (Secs. 2-3 of
Nakajima 2026, "A Note on Geometric Spot Response and Smile Transport").

Reproduces:
  - D_x f = a(df, dx) / a(dx, dx) via the carre-du-champ (Eq. 2.16).
  - The metric-normal vector field X_spot = grad_g(x) / ||grad_g(x)||_g^2
    (Eq. 2.19) and its equivalence to D_x on test functions.
  - The explicit reduction D_x = partial_x + (rho*zeta(V)/sqrt(V)) partial_V
    for the 1F SV model (Eq. 3.6), including the rho = 0 special case.
  - The jet-matching relations between (D_x I, D_x s, D_x c) and
    (beta, eta, psi, I, s, c, q) obtained from D_x sigma = v_g partial_k sigma
    (Eqs. 2.24, 2.27-2.28, 2.30-2.32).

Run: python -m exp.exp_1_spot_response
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from src.config import HESTON_RHO, HESTON_V0, HESTON_XI
from src.diffusion_geometry import (
    apply_explicit_Dx,
    apply_vector_field,
    covariance_tensor,
    derive_jet_matching_relations,
    explicit_Dx_1fsv,
    metric_normal_vector_field,
    spot_response_derivative,
)
from src.models import V, rho, zeta_heston

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run() -> dict:
    x = sp.symbols("x", real=True)
    coords = [x, V]
    xi = sp.symbols("xi", positive=True)
    zeta = zeta_heston(xi)
    a = covariance_tensor(zeta, rho, x, V)

    # --- D_x via the carre-du-champ ratio, for a generic test function f(x,V) ---
    f = sp.Function("f")(x, V)
    Dx_f_general = spot_response_derivative(f, x, a, coords)

    # --- Metric-normal vector field X_spot = grad_g(x)/||grad_g(x)||_g^2 (Eq. 2.19) ---
    X_spot = metric_normal_vector_field(x, a, coords)
    Dx_x_via_field = apply_vector_field(X_spot, x, coords)  # should be 1 (X_spot[x] = 1)

    # Check X_spot[f] matches spot_response_derivative(f) on a concrete test function.
    f_test = sp.sin(x) * V**2
    Dx_f_test_direct = spot_response_derivative(f_test, x, a, coords)
    Dx_f_test_field = apply_vector_field(X_spot, f_test, coords)
    metric_normal_matches = sp.simplify(Dx_f_test_direct - Dx_f_test_field) == 0

    # --- Explicit closed-form reduction D_x = partial_x + (rho*zeta/sqrt(V)) partial_V (Eq. 3.6) ---
    Dx_explicit_coeffs = explicit_Dx_1fsv(zeta, rho, x, V)
    Dx_explicit_matches_direct = (
        sp.simplify(apply_explicit_Dx(f_test, zeta, rho, x, V) - Dx_f_test_direct) == 0
    )

    # rho = 0 special case: D_x must reduce to partial_x (Sec. 3, remark after Eq. 3.6).
    Dx_rho0 = {k: v.subs(rho, 0) for k, v in Dx_explicit_coeffs.items()}
    rho0_reduces_to_partial_x = (Dx_rho0[x] == 1) and (sp.simplify(Dx_rho0[V]) == 0)

    # --- Jet-matching relations (Eqs. 2.30-2.32) ---
    jet_relations = derive_jet_matching_relations()

    # --- Numerical check at the Heston reference point (src/config.py) ---
    Dx_V_coeff_numeric = float(
        Dx_explicit_coeffs[V].subs({xi: HESTON_XI, rho: HESTON_RHO, V: HESTON_V0})
    )
    expected_numeric = HESTON_RHO * HESTON_XI * np.sqrt(HESTON_V0) / np.sqrt(HESTON_V0)
    # zeta_heston(xi) = xi*sqrt(V) => rho*zeta/sqrt(V) = rho*xi, independent of V.
    expected_numeric = HESTON_RHO * HESTON_XI

    results = {
        "paper": "Nakajima (2026), A Note on Geometric Spot Response and Smile Transport",
        "experiment": "exp_1_spot_response",
        "Dx_f_general_carre_du_champ": str(Dx_f_general),
        "X_spot_component_x": str(sp.simplify(X_spot[0])),
        "X_spot_component_V": str(sp.simplify(X_spot[1])),
        "Dx_x_via_metric_normal_field": str(Dx_x_via_field),
        "Dx_x_equals_one": bool(sp.simplify(Dx_x_via_field - 1) == 0),
        "metric_normal_matches_carre_du_champ": bool(metric_normal_matches),
        "Dx_explicit_x_coefficient": str(Dx_explicit_coeffs[x]),
        "Dx_explicit_V_coefficient": str(sp.simplify(Dx_explicit_coeffs[V])),
        "Dx_explicit_matches_carre_du_champ_direct": bool(Dx_explicit_matches_direct),
        "rho_zero_reduces_to_partial_x": bool(rho0_reduces_to_partial_x),
        "jet_matching_relations": [str(eq) for eq in jet_relations],
        "heston_reference_point": {"V0": HESTON_V0, "xi": HESTON_XI, "rho": HESTON_RHO},
        "Dx_V_coefficient_numeric_at_reference": Dx_V_coeff_numeric,
        "Dx_V_coefficient_expected_numeric": expected_numeric,
        "numeric_matches_within_tolerance": bool(
            abs(Dx_V_coeff_numeric - expected_numeric) < 1e-10
        ),
    }

    # Static plot: D_x's partial_V coefficient rho*zeta(V)/sqrt(V) = rho*xi (constant
    # in V for Heston) versus correlation rho, illustrating Eq. 3.6's rho-dependence.
    rho_grid = np.linspace(-0.95, 0.95, 50)
    Dx_V_coeff_fn = sp.lambdify((rho, xi), Dx_explicit_coeffs[V], "numpy")
    coeff_values = Dx_V_coeff_fn(rho_grid, HESTON_XI)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rho_grid, coeff_values, color="C0", label=r"$\rho\,\zeta(V)/\sqrt{V}$ (Heston)")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlabel(r"spot-vol correlation $\rho$")
    ax.set_ylabel(r"$\partial_V$ coefficient of $D_x$")
    ax.set_title(r"Spot-response operator $D_x=\partial_x+\rho\zeta(V)/\sqrt{V}\,\partial_V$ (Eq. 3.6)")
    ax.legend()
    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "exp1_spot_response_Dx_coefficient.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "exp1_spot_response.json", "w") as fh:
        json.dump(results, fh, indent=2)

    return results


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
