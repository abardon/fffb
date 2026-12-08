'''
Figure 3 metrics from the UoI VAR fits of run_var.py. Run with: sbatch run_var_metrics.sh (one task per session),
or python run_var_metrics.py <session index> [--force]; then  python run_var_metrics.py collect  writes the figure data.

Per session x period x area fit (A = coefs, b = bias; train = first 90% of trials, test = last 10%):
  performance  held-out one-step MASE (vs predicting the previous bin) and R^2 (vs the training mean), per unit
  residuals    Q = covariance of the training residuals. Held-out residuals e_t = x_t - A x_{t-1} - b:
               'pc1': projected on Q's top eigenvector, z-scored; 'raw': each unit z-scored, all units pooled.
               Saved as quantiles at Q_PROBS (for Q-Q plots) + n, skew, excess kurtosis, D'Agostino-Pearson p.
  VAR vs data  for d = 1..5 (T = 4): FFC score, FBC score and FFC-FBC angle of the fitted model (A, Q), exactly from
               its covariances (utils *_model), and the held-out data values on the SAME units and trials
               (utils.ffc_fbc_cv, 5-fold CV as Figure 2, median over folds).

Output: OUT_DIR/<session>.pkl (dict of DataFrames). collect -> data/f3_var_units.csv, data/f3_residual_quantiles.csv,
data/f3_residual_stats.csv, data/f3_var_vs_data.csv.
'''
import os
import sys
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.stats

from utils import (AREA_NAMES, PERIODS, ffc_fbc_cv, top_eigvecs, _model_ccms, _fit_fcca, _fb_score, _mean_angle,
                   _top_var_fraction)
from utils_uoi import calc_mase, calc_r2, var_residuals, residual_cov
from config import RESULTS_DIR, SESSIONS
from run_var import out_path as fit_path

OUT_DIR = RESULTS_DIR + '/var_metrics'
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
DIMS, T, N_FOLDS, N_INIT, SEED = (1, 2, 3, 4, 5), 4, 5, 10, 0
Q_PROBS = np.linspace(0.005, 0.995, 199)        # quantile levels saved for the Q-Q plots


def _resid_summary(z):
    '''Quantiles at Q_PROBS and moments of a z-scored sample z (n,).'''
    return dict(n=len(z), skew=scipy.stats.skew(z), kurtosis=scipy.stats.kurtosis(z),
                p_normal=scipy.stats.normaltest(z).pvalue), np.quantile(z, Q_PROBS)


def fit_metrics(key):
    session, period, area = key
    r = pickle.load(open(fit_path(session, period, area), 'rb'))
    A, b, X, ntr = np.asarray(r['coefs'], float), np.asarray(r['bias'], float), r['X'], r['n_train_trials']
    tr, te = X[:ntr], X[ntr:]
    N = X.shape[-1]
    ids = dict(session=session, area=area, period=period)

    # ---- performance, per unit ----
    units = pd.DataFrame(dict(**ids, unit_id=r['unit_ids'], mase=calc_mase(te, A, b),
                              r2=calc_r2(te, A, b, train_mean=tr.reshape(-1, N).mean(0))))

    # ---- residuals ----
    Q = residual_cov(tr, A, b)
    E = var_residuals(te, A, b).reshape(-1, N)                  # held-out, (n_test_trials * 19, N)
    z_pc1 = E @ top_eigvecs(Q, 1)[:, 0]
    z_pc1 = (z_pc1 - z_pc1.mean()) / z_pc1.std()
    sd = E.std(0)
    ok = sd > 0                                                 # units silent in the test trials have no residual
    z_raw = ((E[:, ok] - E[:, ok].mean(0)) / sd[ok]).ravel()
    stats, quants = [], []
    for kind, z in [('pc1', z_pc1), ('raw', z_raw)]:
        s, q = _resid_summary(z)
        stats.append(dict(**ids, kind=kind, n_units=int(ok.sum()) if kind == 'raw' else N, **s))
        quants.append(pd.DataFrame(dict(**ids, kind=kind, prob=Q_PROBS, quantile=q)))

    # ---- VAR (exact) vs data (held-out, same units and trials) FFC / FBC / angle ----
    rows = []
    try:
        c, c_rev = _model_ccms(A, Q, T)
    except ValueError:                                          # unstable VAR: no stationary distribution
        c = None
    data = pd.DataFrame(ffc_fbc_cv(X, DIMS, T, N_FOLDS, N_INIT, 0, SEED,
                                   [SEED + 100 * AREA_NAMES.index(area) + 10 * PERIODS.index(period) + i
                                    for i in range(N_FOLDS)])[0])
    data = data.groupby('d')[['ffc', 'fbc', 'angle']].median()
    for d in DIMS:
        if d >= N:
            continue
        row = dict(**ids, d=d, n_units=N, rho=np.abs(np.linalg.eigvals(A[0] if A.ndim == 3 and len(A) == 1 else A)).max(),
                   ffc_data=data.loc[d, 'ffc'], fbc_data=data.loc[d, 'fbc'], angle_data=data.loc[d, 'angle'],
                   ffc_var=np.nan, fbc_var=np.nan, angle_var=np.nan)
        if c is not None:
            V = _fit_fcca(c, c_rev, d, N_INIT, np.random.default_rng([SEED, d]))
            row.update(ffc_var=_top_var_fraction(c[0], d), fbc_var=_fb_score(c, c_rev, V),
                       angle_var=_mean_angle(top_eigvecs(c[0], d), V))
        rows.append(row)
    return units, pd.DataFrame(stats), pd.concat(quants), pd.DataFrame(rows)


def run_session(session, n_workers=1):
    keys = [(session, p, a) for p in PERIODS for a in AREA_NAMES if os.path.exists(fit_path(session, p, a))]
    t0 = time.time()
    with Pool(n_workers) as pool:
        out = pool.map(fit_metrics, keys, chunksize=1)
    names = ['units', 'residual_stats', 'residual_quantiles', 'var_vs_data']
    res = {nm: pd.concat([o[k] for o in out], ignore_index=True) for k, nm in enumerate(names)}
    print(f'{session}: {len(keys)} fits in {time.time() - t0:.0f} s', flush=True)
    return res


def collect():
    '''Concatenate the per-session outputs into the Figure 3 data tables (data/f3_*.csv).'''
    missing = [s for s in SESSIONS if not os.path.exists(f'{OUT_DIR}/{s}.pkl')]
    if missing:
        print('WARNING, missing sessions (run run_var_metrics.sh):', missing)
    res = [pickle.load(open(f'{OUT_DIR}/{s}.pkl', 'rb')) for s in SESSIONS if s not in missing]
    os.makedirs(DATA_DIR, exist_ok=True)
    for nm, f in [('units', 'f3_var_units'), ('residual_quantiles', 'f3_residual_quantiles'),
                  ('residual_stats', 'f3_residual_stats'), ('var_vs_data', 'f3_var_vs_data')]:
        df = pd.concat([r[nm] for r in res], ignore_index=True)
        bad = df.filter(like='fbc_').abs() > 1e3 if nm == 'var_vs_data' else None
        if bad is not None:                                      # degenerate FBC fits, as in Figure 2
            for src in ['data', 'var']:
                df.loc[bad[f'fbc_{src}'], [f'fbc_{src}', f'angle_{src}']] = np.nan
        df.to_csv(f'{DATA_DIR}/{f}.csv', index=False)
        print(f'wrote data/{f}.csv: {len(df)} rows')


if __name__ == '__main__':
    if sys.argv[1] == 'collect':             # python run_var_metrics.py collect  -> data/f3_*.csv
        collect()
        sys.exit()
    session = SESSIONS[int(sys.argv[1])]
    out = f'{OUT_DIR}/{session}.pkl'
    if os.path.exists(out) and '--force' not in sys.argv:
        sys.exit(f'exists: {out} (use --force to recompute)')
    os.makedirs(OUT_DIR, exist_ok=True)
    res = run_session(session, n_workers=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count())))
    pickle.dump(res, open(out, 'wb'))
    print('wrote', out)
