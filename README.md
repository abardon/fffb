# Feedforward / feedback controllability of cortical activity under ketamine

Code for the figures: held-out feedforward (FFC) and feedback (FBC) controllable subspaces of spiking activity, and
per-area UoI VAR models that explain them, before, during and after ketamine anesthesia (14 sessions, 4 areas).

## Quick start (figures only)

The raw recordings are not included. Every figure is plotted from small tables in `data/`, so the figures can be
remade without the raw data:

```bash
conda env create -f environment.yml
conda activate fffb
jupyter lab results.ipynb        # run all cells; figures are written to figures/ (SVG + PNG)
```

## Layout

| File | Contents |
|---|---|
| `results.ipynb` | All figures, plotted from `data/*.csv` |
| `data/` | One or more tables per figure; `data/README.md` lists each table, its columns and the command that makes it |
| `figures/` | Figure output (SVG + PNG) |
| `f1.png` | Figure 1 (schematic) |
| `utils.py` | Analysis functions: FFC (PCA), FBC (FCCA), held-out cross-validation, exact VAR metrics, model controls, statistics |
| `utils_data.py` | Raw-data loading: Kilosort units → binned, Box-Cox counts per area; trial windows; task periods |
| `utils_uoi.py` | UoI VAR fitting (pyuoi, ADMM over MPI), MASE / R², residuals |
| `utils_glmhmm.py` | Poisson GLM-HMM model code (used by the `glmhmm_*` functions in `utils.py`) |
| `plot_utils.py` | Shared figure style and plot helpers |
| `config.py` | Raw-data / results paths and the session list |
| `run_*.py`, `run_*.sh` | The pipeline that makes `data/` from the raw data (SLURM array jobs) |

## Pipeline (needs the raw data)

Set the paths in `config.py`, or in a git-ignored `config_local.py` that redefines them. Then, from this folder:

| Figure | Steps |
|---|---|
| 2 | `sbatch run_ffc_fbc.sh` → `python run_ffc_fbc.py collect` |
| 3 | `sbatch run_var.sh` (UoI VAR fits, MPI) → `sbatch run_var_metrics.sh` → `python run_var_metrics.py collect` |
| 4 | after Figure 3: `sbatch run_aq.sh` → `python run_aq.py collect` |

`collect` writes the figure's tables to `data/`. The `.sh` files set SLURM partitions, MPI modules and Open MPI
settings for our cluster; adapt them to yours. Set `CONDA_ENV` to use an environment other than `fffb`.
`run_uoi.py` is a minimal, self-contained example of a UoI VAR fit on random data.

## Dependencies

See `environment.yml`: numpy, scipy, pandas, scikit-learn, statsmodels, PyTorch, h5py, matplotlib, plus
[FCCA](https://github.com/BouchardLab/FCCA) and the `uoi-var` branch of
[PyUoI](https://github.com/BouchardLab/pyuoi) (installed by pip from GitHub). PyUoI's VAR needs MPI (mpi4py).
