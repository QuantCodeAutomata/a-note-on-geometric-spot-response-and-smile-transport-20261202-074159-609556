# AGENTS.md

Guide for coding agents and contributors working on this repository.

## What this repository implements

A reproduction of Nakajima (2026), *"A Note on Geometric Spot Response and
Smile Transport"*, for the translation-invariant one-factor Markov diffusion
stochastic-volatility model. All five experiments are symbolic/analytical
derivations built with SymPy and verified numerically at fixed parameter
points; none of them uses market data.

- `exp_1_spot_response` — spot-response derivative `D_x` and its
  metric-normal interpretation (Secs. 2-3).
- `exp_2_gaussian_curvature` — conformal flatness and Gaussian curvature
  `K(V)` of the diffusion metric (Appendix A).
- `exp_3_hj_expansion` — short-maturity least-action expansion and ATM smile
  coefficients `(I, s, c)` via the Hamilton-Jacobi equation (Secs. 3.1-3.2,
  Appendices B-C).
- `exp_4_transport_field` — finite-moneyness transport field `v_0(k,V)`
  (Sec. 3.1).
- `exp_5_atm_jets` — ATM transport jets `beta`, `eta`, and the static-dynamic
  consistency relation (Secs. 3.2, 4).

## Layout

```
src/    flat modules: models.py, diffusion_geometry.py, curvature.py,
        hj_expansion.py, transport_field.py, atm_jets.py, config.py
exp/    one script per experiment (python -m exp.<name>)
tests/  pytest unit tests of every src/ module
results/  generated JSON metrics and PNG plots (overwritten on each run)
data/   empty package; no market data is used by this replication
```

## Commands

Setup:

```bash
python -m pip install -r requirements.txt
```

Tests:

```bash
python -m pytest
```

(there is no `market_data` marker in this repository: every test runs on
symbolic/synthetic input, so there is nothing to skip with
`-m "not market_data"`.)

Experiments:

```bash
python -m exp.exp_1_spot_response
python -m exp.exp_2_gaussian_curvature
python -m exp.exp_3_hj_expansion
python -m exp.exp_4_transport_field
python -m exp.exp_5_atm_jets
```

or `./reproduce.sh` to run the tests and every experiment in sequence.

## Conventions

- All experiment parameters (the reference Heston-type point and the
  robustness-check points) live in `src/config.py` as module-level
  `UPPER_CASE` variables with a source comment; do not hardcode numbers in
  `src/` or `exp/`.
- `src/` holds flat modules only (no subdirectories); `exp/` calls their
  public functions by the signatures defined there and does not invent extra
  keyword arguments.
- No API keys are needed: this replication is purely symbolic/analytical and
  performs no network calls.
- Every experiment script writes its JSON metrics and PNG plots directly to
  `results/`, overwriting the previous run; `results/RESULTS.md` is not
  regenerated automatically; after a rerun, recheck its numbers against the
  freshly written files and update it by hand if they changed.
