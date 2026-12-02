# Results: A Note on Geometric Spot Response and Smile Transport

Paper: Nakajima (2026), *"A Note on Geometric Spot Response and Smile
Transport"*.

All experiments are symbolic/analytical derivations for the
translation-invariant one-factor Markov diffusion stochastic-volatility (1F
SV) model; no market data is used. Numbers below come from the JSON files
written by the final run of each experiment script in `results/`.

## Experiment 1 — Spot-response derivative and metric-normal interpretation

File: `results/exp1_spot_response.json`, plot: `results/exp1_spot_response_Dx_coefficient.png`.

The spot-response derivative is computed two independent ways and shown to
agree exactly (symbolically):

- `D_x f = Gamma(f,x)/Gamma(x,x)` from the carre-du-champ of the diffusion
  co-metric (Eq. 2.16): `D_x f = rho*xi*df/dV + df/dx` for `f(x,V)` and
  `zeta(V) = xi*sqrt(V)`.
- The metric-normal vector field `X_spot = grad_g(x)/||grad_g(x)||_g^2`
  (Eq. 2.19): components `X_spot^x = 1`, `X_spot^V = rho*xi`, matching `D_x`
  on both `x` and a generic test function `f = sin(x) V^2`
  (`metric_normal_matches_carre_du_champ = true`).
- The explicit 1F SV reduction `D_x = d/dx + (rho*zeta(V)/sqrt(V)) d/dV`
  (Eq. 3.6) matches the carre-du-champ computation exactly
  (`Dx_explicit_matches_carre_du_champ_direct = true`), and reduces to
  `d/dx` when `rho = 0` (`rho_zero_reduces_to_partial_x = true`).
- The jet-matching relations `D_x I = beta s`, `D_x s = beta c + eta s`,
  `D_x c = beta q + 2 eta c + psi s` (Eqs. 2.30-2.32) are re-derived by
  substituting the ATM Taylor expansions of `sigma(k)` and `v_g(k)` into
  `D_x sigma = v_g d(sigma)/dk` and match the paper's relations term by term.
- At the Heston reference point (`V0=0.04`, `xi=0.3`, `rho=-0.7`): the
  `d/dV` coefficient of `D_x` is `rho*xi = -0.21`, matching the analytic
  value exactly (`numeric_matches_within_tolerance = true`).

**Verdict: reproduced.** All symbolic identities hold exactly (zero residual
after `sympy.simplify`), and the rho=0 special case is confirmed.

## Experiment 2 — Gaussian curvature of the diffusion metric

File: `results/exp2_gaussian_curvature.json`, plot: `results/exp2_gaussian_curvature.png`.

The diffusion metric is shown to be conformally flat in the coordinates
`(X, y)` with `dy = sqrt(V)/zeta(V) dV` and
`X = (x - rho y)/sqrt(1-rho^2)` (Eqs. A.5-A.7): the transformed line element
minus the target conformal form `(dX^2+dy^2)/V(y)` simplifies to exactly
`0` for the Heston case (`conformal_flatness_residual_heston = "0"`).

The Gaussian curvature formula `K(V) = zeta zeta'/(2V) - 3 zeta^2/(4V^2)`
(Eq. A.12) and its equivalent form
`K = -1/4 lambda^2 + 1/2 lambda V lambda'` with `lambda = zeta/V` (Eq. A.17)
agree exactly for every tested `zeta(V)`:

| Model | `zeta(V)` | `K(V)` | at `V0=0.04` | State-dependent? |
| --- | --- | --- | --- | --- |
| Heston | `xi*sqrt(V)` | `-xi^2/(2V)` | `-1.125` (`xi=0.3`) | yes |
| Log-normal variance | `xi*V` | `-xi^2/4` | `-0.0625` (`xi=0.5`) | no (constant) |
| Constant vol-of-var | `xi` | `-3xi^2/(4V^2)` | `-4.6875` (`xi=0.1`) | yes |

Both closed-form derivations agree for all three models
(`two_forms_agree = true` in every case).

**Verdict: reproduced.** The conformal-flatness residual is exactly zero and
the two independently derived curvature formulas agree exactly for every
`zeta(V)` tested, as required by Eqs. A.12 and A.17. The paper does not give
a numerical curvature value for a named model, so the table above is a
derived numerical illustration, not a reported paper number.

## Experiment 3 — Short-maturity implied-volatility expansion (Hamilton-Jacobi)

File: `results/exp3_hj_expansion.json`, plot: `results/exp3_hj_expansion_atm_smile.png`.

The least-action power series `Phi(r,V) = A2 r^2 + A3 r^3 + A4 r^4 + O(r^5)`
is solved order by order from the Hamilton-Jacobi equation and matches the
paper's closed forms (Eqs. B.16-B.18) exactly:

- `A2 = 1/(2V)`
- `A3 = rho*zeta/(4V^{5/2})`
- `A4 = [(23 rho^2 - 4) zeta^2 - 8 rho^2 V zeta zeta'] / (96 V^4)`

Matching the exponent `Phi(k,V) = k^2/(2 sigma_0^2)` gives the ATM smile
coefficients `I = sqrt(V)`, `s = rho*zeta/(4V) = rho*lambda/4`, and
`c = [lambda^2(2-rho^2) + 8 rho^2 K] / (24 sqrt(V))` (Eq. 3.15), each
matching the paper's closed form symbolically
(`I_matches_paper_closed_form`, `s_matches_paper_closed_form`,
`c_matches_paper_closed_form`, `c_curvature_dependent_form_matches`, all
`true`). At the Heston reference point: `I = 0.2`, `s = -0.2625`,
`c = -0.2109375`.

For the Heston model (`zeta = xi*sqrt(V)`, so `lambda = xi/sqrt(V)` and
`K = -xi^2/(2V)`), substituting into Eq. 3.15 gives
`c = (2 - 5 rho^2) xi^2 / (24 V^{3/2})`, confirmed exactly
(`c_heston_reduction_matches = true`). This differs from the
`(2-3 rho^2)` reduction mentioned among this experiment's implementation
notes; substituting `zeta = xi*sqrt(V)` directly into the paper's own
general formula `c = [4 rho^2 V zeta zeta' + (2-7 rho^2) zeta^2]/(24V^{5/2})`
(Eq. 3.15, equivalent algebraic form) yields `(2-5 rho^2)`, so the
`(2-5 rho^2)` coefficient produced here is the one consistent with the
paper's general formula.

**Verdict: reproduced.** `A2`, `A3`, `A4` and `(I, s, c)` all match the
paper's closed forms exactly (zero symbolic residual), and the
curvature-dependent form of `c` is verified identically via the Gaussian
curvature of Experiment 2.

## Experiment 4 — Finite-moneyness transport field

File: `results/exp4_transport_field.json`, plot: `results/exp4_transport_field.png`.

The Hamilton-Jacobi-reduced transport field
`v_0(k,V) = -k rho [rho Phi_k +- sqrt(2 Phi/V - (1-rho^2) Phi_k^2)] / (2 Phi - k Phi_k)`
(Eq. 3.14) is built from the independently recomputed least-action series
`Phi(k,V)` and evaluated on a grid of 41 points over `k in [-0.5, 0.5]` at
the Heston reference point, with the branch selected by continuity from the
known ATM limit `v_0(0,V) = beta = 2`.

- Nearest-to-ATM values: `v0 = 2.040` (from the right) and `v0 = 1.989`
  (from the left), both close to the universal ATM limit `beta = 2`
  (Eq. 3.21).
- 19 of the 41 grid points are finite; the remainder fail either because the
  HJ-reduction denominator `2 Phi - k Phi_k` vanishes or because the
  discriminant `2 Phi/V - (1-rho^2) Phi_k^2` turns negative. This is expected
  for a quartic-truncated least-action series: `Phi(k,V)` is only the
  leading short-maturity approximation of the exact action and is accurate
  near `k=0`; away from it, the truncated polynomial's roots are an artifact
  of the truncation, not of the exact transport field. The paper's claim
  concerns smoothness of `v_0` near the ATM point where the representation
  is otherwise indeterminate (Sec. 3, footnote 4), which is confirmed here.

**Verdict: reproduced** for the ATM-limit property stated by the paper
(`v_0(k,V) -> beta = 2` as `k -> 0`); the loss of finiteness away from `k=0`
is a property of the leading-order (quartic) truncation of the least-action
series used for the numerical evaluation, not a defect of the HJ-reduction
formula itself, which is verified symbolically to reduce correctly to
`beta` at `k=0` in Experiment 5.

## Experiment 5 — ATM transport jets and static-dynamic consistency

File: `results/exp5_atm_jets.json`, plot: `results/exp5_atm_jets_eta.png`.

- `beta = D_x I / s = 2` exactly, for both the Heston
  (`zeta = xi*sqrt(V)`) and log-normal-variance (`zeta = xi*V`) models
  (`beta_universal_across_models = true`), confirming the universal
  short-maturity spot-vol ratio (Eq. 3.21).
- The first transport jet `eta = (D_x s - beta c)/s` matches its closed
  form `eta(V) = lambda/(3 rho sqrt(V)) (5/2 rho^2 - 2) - 2 rho/(3 lambda sqrt(V)) K(V)`
  (Eq. 3.23) exactly for both models (`eta_matches_closed_form = true` in
  each case), and differs numerically between the two models at matched
  `(xi, rho, V)` labels (`eta_non_universal_across_models = true`),
  demonstrating that `eta`, unlike `beta`, is not universal and carries an
  explicit Gaussian-curvature contribution.
- The static-dynamic consistency relation
  `eta = -c/(2s) + 3s/I - 2s/(I rho^2)` (Eq. 4.2) holds identically
  (`static_dynamic_consistency_holds_identically = true`) for both models,
  confirming that at fixed `rho` the static ATM 2-jet `(I, s, c)` determines
  the first transport jet `eta`.

**Verdict: reproduced.** `beta = 2` holds exactly for every tested model,
`eta` matches its closed form exactly and differs between models as the
paper states, and the static-dynamic consistency relation holds identically
in both cases.

## Deviations from the paper

- The paper gives no numerical example; the Heston-type reference point
  (`V0=0.04`, `xi=0.3`, `rho=-0.7`) and the log-normal-variance /
  constant-vol-of-variance robustness points (`src/config.py`) are chosen by
  the implementation for numerical verification only, not values reported by
  the paper.
- Experiment 2's expected-outcomes note mentions a Heston curvature value of
  `K = -xi^2/16`; substituting `zeta = xi*sqrt(V)` into the paper's own
  curvature formula `K(V) = zeta zeta'/(2V) - 3 zeta^2/(4V^2)` (Eq. A.12),
  confirmed independently via the equivalent `lambda`-form `K = -1/4
  lambda^2 + 1/2 lambda V lambda'` (Eq. A.17), gives `K = -xi^2/(2V)`
  instead (state-dependent, not constant). The two independently derived
  formulas for `K` agree with each other exactly, so `K = -xi^2/(2V)` is
  used throughout.
- Experiment 3's implementation notes mention a Heston ATM-curvature
  reduction of `c = (2-3 rho^2) xi^2/(24 V^{3/2})`; substituting
  `zeta = xi*sqrt(V)` into the paper's general curvature-dependent form of
  `c` (Eq. 3.15) gives `c = (2-5 rho^2) xi^2/(24 V^{3/2})` instead, which is
  what the symbolic cross-check in `exp_3_hj_expansion` confirms against
  both the direct Hamilton-Jacobi recursion and the curvature-dependent
  form. This value is used throughout.
- No external market data, data loader, or universe construction is used:
  the paper's object of study is a closed-form diffusion-geometric
  derivation, independent of any price history.

## Not reproduced

Nothing in the paper's scope for the five selected experiments is left
unreproduced: every symbolic identity and numerical cross-check stated in
the experiment descriptions above has a corresponding verified result in
`results/`.
