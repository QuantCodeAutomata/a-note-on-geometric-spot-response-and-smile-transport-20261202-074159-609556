# A Note on Geometric Spot Response and Smile Transport

Replication of Nakajima (2026), *"A Note on Geometric Spot Response and Smile
Transport"*, for the translation-invariant one-factor Markov diffusion
stochastic-volatility (1F SV) model

```
dx_t = -1/2 V_t dt + sqrt(V_t) dW^1_t,
dV_t = b(V_t) dt + zeta(V_t) dW^2_t,
d<W^1, W^2>_t = rho dt.
```

The paper is purely analytical: every quantity it studies (the spot-response
derivative, the Gaussian curvature of the diffusion metric, the short-maturity
implied-volatility expansion, the finite-moneyness transport field, and the
ATM transport jets) is derived symbolically from the model's diffusion
co-metric and does not depend on market data. This repository reproduces the
paper's derivations with SymPy and verifies them numerically at concrete
parameter points (a Heston-type model `zeta(V) = xi*sqrt(V)`, and additional
`zeta(V)` specifications used as robustness checks).

## Experiments

| Experiment | Paper sections | What it reproduces |
| --- | --- | --- |
| `exp_1_spot_response` | Secs. 2-3 | Spot-response derivative `D_x`, its metric-normal interpretation `X_spot`, the explicit 1F SV reduction, and the ATM jet-matching relations. |
| `exp_2_gaussian_curvature` | Appendix A | Conformal flatness of the diffusion metric and the Gaussian curvature `K(V)` for several `zeta(V)` choices. |
| `exp_3_hj_expansion` | Secs. 3.1-3.2, Appendices B-C | Short-maturity least-action power series `Phi(r,V)` and the ATM smile coefficients `(I, s, c)`. |
| `exp_4_transport_field` | Sec. 3.1 | Finite-moneyness transport field `v_0(k,V)` via Hamilton-Jacobi reduction. |
| `exp_5_atm_jets` | Secs. 3.2, 4 | ATM transport jets `beta`, `eta`, and the static-dynamic consistency relation. |

No external market data is used anywhere in this repository.

## Repository layout

```
src/    diffusion geometry, curvature, HJ expansion, transport field, ATM jets, config
exp/    one script per experiment, run as `python -m exp.<name>`
tests/  pytest unit tests of every src/ component
results/  generated metrics (JSON) and static plots (PNG)
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Running

```bash
python -m pytest
python -m exp.exp_1_spot_response
python -m exp.exp_2_gaussian_curvature
python -m exp.exp_3_hj_expansion
python -m exp.exp_4_transport_field
python -m exp.exp_5_atm_jets
```

or simply:

```bash
./reproduce.sh
```

Every experiment script overwrites its output files in `results/` on each
run. `results/RESULTS.md` summarizes the findings; see that file for the
comparison against the paper's stated results and for the deviations and
unreproduced items.

## Reference numerical example

All experiments evaluate the symbolic results at a Heston-type reference
point `zeta(V) = xi*sqrt(V)` with `V0 = 0.04`, `xi = 0.3`, `rho = -0.7`
(`src/config.py`); the paper itself gives no numerical example, so this point
is used only to verify the derived formulas, not to reproduce a reported
number.
