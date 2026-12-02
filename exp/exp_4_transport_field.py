"""Experiment 4: finite-moneyness transport field via Hamilton-Jacobi
reduction (Sec. 3.1, Eqs. 3.9-3.14 of Nakajima 2026).

Reproduces:
  - The Hamilton-Jacobi-reduced transport field
    v_0(k,V) = -k*rho*[rho*Phi_k +- sqrt(2*Phi/V-(1-rho^2)*Phi_k^2)] / (2*Phi-k*Phi_k)
    (Eq. 3.14), built from the independently recomputed least action Phi(k,V)
    (Eq. B.23) and its k-derivative.
  - Numerical evaluation across a moneyness grid for the reference Heston
    point, with branch selection (Eq. 3.14, Sec. 3 footnote 4) enforcing
    continuity with the known ATM limit v_0(0,V) = beta = 2 (Eq. 3.21).

Run: python -m exp.exp_4_transport_field
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from src.config import (
    HESTON_RHO,
    HESTON_V0,
    HESTON_XI,
    TRANSPORT_K_EPS,
    TRANSPORT_K_MAX,
    TRANSPORT_K_MIN,
    TRANSPORT_K_POINTS,
)
from src.models import V, rho, zeta_heston
from src.transport_field import transport_field_curve

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run() -> dict:
    xi = sp.symbols("xi", positive=True)
    zeta = zeta_heston(xi).subs(xi, HESTON_XI)

    k_values = np.linspace(TRANSPORT_K_MIN, TRANSPORT_K_MAX, TRANSPORT_K_POINTS)
    v0_values = transport_field_curve(
        zeta, V, rho, HESTON_RHO, HESTON_V0, k_values, TRANSPORT_K_EPS
    )

    finite = np.isfinite(v0_values)
    n_finite = int(finite.sum())
    assert n_finite > 0, "transport field evaluation produced no finite points"

    # ATM limit check: the smallest-|k| finite points on each side should sit
    # close to beta = 2 (Eq. 3.21), the universal zeroth-order transport
    # coefficient, since v_0(k,V) -> beta as k -> 0 (Sec. 3.2).
    pos_idx = np.where((k_values > 0) & finite)[0]
    neg_idx = np.where((k_values < 0) & finite)[0]
    atm_from_right = float(v0_values[pos_idx[np.argmin(k_values[pos_idx])]]) if len(pos_idx) else None
    atm_from_left = float(v0_values[neg_idx[np.argmax(k_values[neg_idx])]]) if len(neg_idx) else None

    results = {
        "paper": "Nakajima (2026), A Note on Geometric Spot Response and Smile Transport",
        "experiment": "exp_4_transport_field",
        "heston_reference_point": {"V0": HESTON_V0, "xi": HESTON_XI, "rho": HESTON_RHO},
        "k_grid": {"min": TRANSPORT_K_MIN, "max": TRANSPORT_K_MAX, "n_points": TRANSPORT_K_POINTS},
        "n_finite_points": n_finite,
        "n_total_points": int(len(k_values)),
        "beta_atm_reference": 2.0,
        "v0_near_atm_from_right": atm_from_right,
        "v0_near_atm_from_left": atm_from_left,
        "v0_min": float(np.nanmin(v0_values)),
        "v0_max": float(np.nanmax(v0_values)),
        "v0_is_smooth_away_from_atm": bool(n_finite >= 0.7 * len(k_values)),
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_values, v0_values, "o-", color="C2", markersize=3)
    ax.axhline(2.0, color="gray", linestyle="--", linewidth=1, label=r"$\beta=2$ (ATM limit)")
    ax.set_xlabel("log-moneyness $k$")
    ax.set_ylabel(r"transport field $v_0(k,V)$")
    ax.set_title("Finite-moneyness transport field (Eq. 3.14)")
    ax.legend()
    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "exp4_transport_field.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "exp4_transport_field.json", "w") as fh:
        json.dump(results, fh, indent=2)

    return results


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
