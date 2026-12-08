# Figure data

Each figure in `results.ipynb` is plotted only from the table(s) here, so the notebook runs in seconds without
the raw data. Each table is made from the raw data by the code listed next to it.

| Figure | Data file | Made by | Rows / columns |
|---|---|---|---|
| 2 | `f2_ffc_fbc.csv` | `sbatch run_ffc_fbc.sh` (`run_ffc_fbc.py <session>`: raw spikes → held-out FFC/FBC per fold, using `utils.ffc_fbc_cv`), then `python run_ffc_fbc.py collect` | one row per session × area × period × d (1–5); `ffc`, `fbc`, `fbc_rand`, `fbc_gain`, `angle` = median over 5 CV folds; `n_units`, `n_folds` |
| 3 | `f3_var_units.csv`, `f3_residual_quantiles.csv`, `f3_residual_stats.csv`, `f3_var_vs_data.csv` | `sbatch run_var.sh` (`run_var.py`: UoI VAR fits per session × period × area, MPI, pyuoi), then `sbatch run_var_metrics.sh` (`run_var_metrics.py`: held-out performance, residuals, VAR vs data FFC/FBC), then `python run_var_metrics.py collect` | units: MASE, R² per session × area × period × unit; residual quantiles at 199 levels per session × area × period × kind (pc1 / raw) + skew, kurtosis, normality p; var_vs_data: ffc/fbc/angle `_var` and `_data` per session × area × period × d (1–5) |
| 4 | `f4_aq_swaps.csv`, `f4_aq_controls.csv` | after Figure 3's `run_var.sh` and `run_var_metrics.sh`: `sbatch run_aq.sh` (`run_aq.py`: exact FFC/FBC/angle of each fitted (A, Q), with A and Q swapped between Pre and During or with a control applied, using `utils.ffc_fbc_model`), then `python run_aq.py collect` | swaps: one row per session × area × combo (`pre` = (A_pre, Q_pre), `A only` = (A_dur, Q_pre), `Q only` = (A_pre, Q_dur), `dur` = (A_dur, Q_dur), `data pre` / `data dur` = held-out data values from Figure 3) with `ffc`, `fbc`, `angle` at d = 1; controls: one row per session × area × period × control (`Q rotated` ×8 draws, `Q diagonal`, `A diagonal`) × draw |

Raw data paths and sessions are set in `config.py`.
