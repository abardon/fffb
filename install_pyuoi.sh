#!/bin/bash
# Install PyUoI for the UoI VAR fits (run_var.py, run_uoi.py), inside the activated environment:
#   conda activate fffb && bash install_pyuoi.sh
# = the uoi-var branch of BouchardLab/pyuoi at a fixed commit, plus pyuoi.patch:
#   - valid_idx: bootstrap / lag samples restricted to windows inside one trial (needed by utils_uoi.fit_uoi_var)
#   - the ADMM dual variable u is capped at norm 1e8 (keeps near-silent units from overflowing)
#   - intersection_FDR for lag > 1
set -e
COMMIT=e260dc5
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
git clone -q -b uoi-var https://github.com/BouchardLab/pyuoi "$TMP/pyuoi"
cd "$TMP/pyuoi"
git checkout -q "$COMMIT"
git apply "$HERE/pyuoi.patch"
pip install --no-deps .
cd "$HERE" && rm -rf "$TMP"
python -c "import inspect, pyuoi.linear_model.base as b; assert 'valid_idx' in inspect.signature(b.AbstractUoILinearModel.fit).parameters; print('pyuoi installed with valid_idx')"
