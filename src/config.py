"""Model parameters used across the experiments.

All experiments reproduce analytical results from "A Note on Geometric Spot
Response and Smile Transport" (Nakajima, 2026) for the translation-invariant
one-factor Markov diffusion stochastic-volatility (1F SV) model

    dx_t = -1/2 V_t dt + sqrt(V_t) dW^1_t,
    dV_t = b(V_t) dt + zeta(V_t) dW^2_t,
    d<W^1, W^2>_t = rho dt                                        (Sec. 3, Eqs. 3.2-3.4)

The paper states that D_x, the Gaussian curvature K, the least-action
expansion, the transport field, and the ATM jets depend only on zeta(V) and
rho, never on the drift b(V) (Sec. 3, Remark after Eq. 3.6; Sec. 4). No
market data enters any computation: every quantity below is evaluated purely
analytically/symbolically and then checked numerically at these parameter
points.
"""

# --- Heston model parameters (zeta(V) = xi * sqrt(V), b(V) = kappa*(theta-V)) ---
# Used as the primary numerical example in exp_1 .. exp_5. Values are a
# standard-order-of-magnitude equity index Heston calibration; the paper does
# not provide specific numerical examples (uncertainty noted in exp_1..exp_5
# task descriptions), so these are representative values chosen for
# verification, not values reported in the paper.
HESTON_V0 = 0.04          # current instantaneous variance V, unit: variance (vol^2)
HESTON_KAPPA = 2.0        # mean-reversion speed of V, unit: 1/year (drift only, does not affect D_x/K/transport)
HESTON_THETA = 0.04       # long-run variance level, unit: variance (drift only)
HESTON_XI = 0.3           # vol-of-vol parameter xi in zeta(V) = xi*sqrt(V), unit: vol^2 per sqrt(time) scale
HESTON_RHO = -0.7         # spot-vol correlation rho, dimensionless, |rho| < 1 (Sec. 3 model constraint)

# --- Alternative zeta(V) specifications used for curvature/robustness checks (Sec. 4, Eq. 4.1; Appendix A) ---
# Log-normal variance model: zeta(V) = xi * V (paper's exp_2 "log-normal variance" example)
LOGNORMAL_XI = 0.5
LOGNORMAL_V0 = 0.04
LOGNORMAL_RHO = -0.5

# Constant vol-of-variance model: zeta(V) = xi (constant), used in exp_2 robustness checks
CONSTVOV_XI = 0.1
CONSTVOV_V0 = 0.04
CONSTVOV_RHO = -0.3

# --- exp_4: finite-moneyness transport field grid ---
# Moneyness grid over which v_0(k, V) is evaluated (paper's exp_4 data_requirements
# specifies k in [-0.5, 0.5]).
TRANSPORT_K_MIN = -0.5     # minimum log-moneyness k, dimensionless, source: exp_4 data_requirements
TRANSPORT_K_MAX = 0.5      # maximum log-moneyness k, dimensionless, source: exp_4 data_requirements
TRANSPORT_K_POINTS = 41    # number of grid points, not specified in the paper (implementer's choice)
TRANSPORT_K_EPS = 1e-4     # minimum |k| kept away from the indeterminate ATM point k=0 (Sec. 3, footnote 4)

# --- exp_5: alternative model for demonstrating non-universality of eta ---
# zeta(V) = xi * V (log-normal variance), used to show eta is not universal
# while beta = 2 remains universal (Sec. 3, Eq. 3.21 and 3.23; Discussion Sec. 4).
ETA_ALT_XI = 0.5
ETA_ALT_V0 = 0.04
ETA_ALT_RHO = -0.5

# --- Numerical tolerances for symbolic/numeric cross-checks ---
SYMBOLIC_SIMPLIFY_TOL = 1e-10   # absolute tolerance for numeric verification of symbolic identities, not specified in the paper
FINITE_DIFF_STEP = 1e-6         # step size for finite-difference checks of analytic derivatives, not specified in the paper
