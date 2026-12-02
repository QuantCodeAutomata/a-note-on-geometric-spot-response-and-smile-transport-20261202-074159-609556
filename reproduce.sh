#!/usr/bin/env bash
# Reproduce all tests and experiments for
# Nakajima (2026), "A Note on Geometric Spot Response and Smile Transport".
set -e

python -m pytest

python -m exp.exp_1_spot_response
python -m exp.exp_2_gaussian_curvature
python -m exp.exp_3_hj_expansion
python -m exp.exp_4_transport_field
python -m exp.exp_5_atm_jets

echo "Done. See results/RESULTS.md and the files under results/."
