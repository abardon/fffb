'''
Figure 4: which of A and Q carries the Pre -> During change in FFC, FBC and angle. Uses the UoI VAR fits of
run_var.py (and, for the data values, run_var_metrics.py's output). Run with: sbatch run_aq.sh (one task per
session), or python run_aq.py <session index> [--force]; then  python run_aq.py collect  writes the figure data.

For each session x area, with (A, Q) fit per period (Q = covariance of the training residuals, utils_uoi.residual_cov),
FFC score, FBC score and FFC-FBC angle at d = D (T = 4) are computed exactly from each model's covariances
(utils.ffc_fbc_model; same FCCA restarts and seed as Figure 3, so 'pre' / 'dur' equal f3_var_vs_data's _var values):
  swaps     'pre' = (A_pre, Q_pre), 'A only' = (A_dur, Q_pre), 'Q only' = (A_pre, Q_dur), 'dur' = (A_dur, Q_dur)
  controls  applied to BOTH periods' models (each control has its own matched Pre baseline):
            'Q rotated'  Q's eigenvalues kept, eigenvectors random (utils.rotate_q), N_ROT draws
            'Q diagonal' no shared noise (utils.diagonal_q);  'A diagonal' no coupling between units (utils.diagonal_a)
            (rotating A instead, R A R^T, is the same control: the metrics are invariant to rotating A and Q together)

Output: OUT_DIR/<session>.pkl = dict(swaps, controls) DataFrames. collect -> data/f4_aq_swaps.csv (with the held-out
data values, combo 'data pre' / 'data dur', from run_var_metrics.py) and data/f4_aq_controls.csv.
'''
import os
import sys
import pickle
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

from utils import AREA_NAMES, ffc_fbc_model, rotate_q, diagonal_q, diagonal_a
from utils_uoi import residual_cov
from config import RESULTS_DIR, SESSIONS
from run_var import out_path as fit_path
from run_var_metrics import OUT_DIR as METRICS_DIR, N_INIT, SEED

OUT_DIR = RESULTS_DIR + '/aq'
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
D, T = 1, 4
N_ROT = 8                                                   # random rotations of Q per model
PRE, DUR = 'pre_oddball', 'dur_oddball'
COMBOS = {'pre': (PRE, PRE), 'A only': (DUR, PRE), 'Q only': (PRE, DUR), 'dur': (DUR, DUR)}   # (A from, Q from)
CONTROLS = ['Q rotated', 'Q diagonal', 'A diagonal']


def load_model(session, period, area):
    '''(A (N, N), Q (N, N), unit_ids) of one fit.'''
    r = pickle.load(open(fit_path(session, period, area), 'rb'))
    A, b = np.asarray(r['coefs'], float), np.asarray(r['bias'], float)
    A = A[0] if A.ndim == 3 and len(A) == 1 else A
    return A, residual_cov(r['X'][:r['n_train_trials']], A, b), list(r['unit_ids'])


def metrics(A, Q):
    '''Exact FFC / FBC / angle at d = D, or NaNs if the model is unstable.'''
    try:
        return ffc_fbc_model(A, Q, D, T, N_INIT, np.random.default_rng([SEED, D]))     # seed as Figure 3
    except (ValueError, np.linalg.LinAlgError):
        return dict(ffc=np.nan, fbc=np.nan, angle=np.nan)


def task(job):
    '''One model: job = (kind, session, area, name, period_or_None, draw).'''
    kind, session, area, name, period, draw = job
    if kind == 'swap':
        pA, pQ = COMBOS[name]
        A, Q = load_model(session, pA, area)[0], load_model(session, pQ, area)[1]
    else:
        A, Q, _ = load_model(session, period, area)
        if name == 'Q rotated':
            Q = rotate_q(Q, seed=[zlib.crc32(f'{session}{area}{period}'.encode()), draw])
        elif name == 'Q diagonal':
            Q = diagonal_q(Q)
        else:
            A = diagonal_a(A)
    return job, metrics(A, Q)


def run_session(session, n_workers=1):
    areas = []
    for a in AREA_NAMES:
        if not all(os.path.exists(fit_path(session, p, a)) for p in (PRE, DUR)):
            continue
        if load_model(session, PRE, a)[2] != load_model(session, DUR, a)[2] or len(load_model(session, PRE, a)[2]) <= D:
            print(f'{session} {a}: unit sets differ between periods or too few units, skipped')
            continue
        areas.append(a)
    jobs = [('swap', session, a, c, None, 0) for a in areas for c in COMBOS]
    jobs += [('control', session, a, c, p, k) for a in areas for p in (PRE, DUR) for c in CONTROLS
             for k in range(N_ROT if c == 'Q rotated' else 1)]
    t0 = time.time()
    with Pool(n_workers) as pool:
        out = pool.map(task, jobs, chunksize=1)
    swaps = pd.DataFrame([dict(session=s, area=a, combo=c, A_from=COMBOS[c][0], Q_from=COMBOS[c][1], d=D, **m)
                          for (k, s, a, c, p, _), m in out if k == 'swap'])
    controls = pd.DataFrame([dict(session=s, area=a, period=p, control=c, draw=dr, d=D, **m)
                             for (k, s, a, c, p, dr), m in out if k == 'control'])
    print(f'{session}: {len(areas)} areas, {len(jobs)} models in {time.time() - t0:.0f} s', flush=True)
    return dict(swaps=swaps, controls=controls)


def collect():
    '''Concatenate the per-session outputs into the Figure 4 data tables (data/f4_*.csv).'''
    missing = [s for s in SESSIONS if not os.path.exists(f'{OUT_DIR}/{s}.pkl')]
    if missing:
        print('WARNING, missing sessions (run run_aq.sh):', missing)
    res = [pickle.load(open(f'{OUT_DIR}/{s}.pkl', 'rb')) for s in SESSIONS if s not in missing]
    swaps = pd.concat([r['swaps'] for r in res], ignore_index=True)
    controls = pd.concat([r['controls'] for r in res], ignore_index=True)

    # held-out data values on the same units (run_var_metrics.py), d = D
    vd = pd.concat([pickle.load(open(f'{METRICS_DIR}/{s}.pkl', 'rb'))['var_vs_data'] for s in SESSIONS
                    if s not in missing], ignore_index=True)
    vd = vd[(vd.d == D) & vd.period.isin([PRE, DUR])]
    data = pd.DataFrame(dict(session=vd.session, area=vd.area, combo=vd.period.map({PRE: 'data pre', DUR: 'data dur'}),
                             A_from=np.nan, Q_from=np.nan, d=D, ffc=vd.ffc_data, fbc=vd.fbc_data, angle=vd.angle_data))
    data = data.merge(swaps[['session', 'area']].drop_duplicates())          # same session x areas as the models
    swaps = pd.concat([data, swaps], ignore_index=True).sort_values(['session', 'area'], kind='stable')

    os.makedirs(DATA_DIR, exist_ok=True)
    for df, f in [(swaps, 'f4_aq_swaps'), (controls, 'f4_aq_controls')]:
        bad = df.fbc.abs() > 1e3                                 # degenerate FBC fits, as in Figures 2-3
        df.loc[bad, ['fbc', 'angle']] = np.nan
        df.to_csv(f'{DATA_DIR}/{f}.csv', index=False)
        print(f'wrote data/{f}.csv: {len(df)} rows ({bad.sum()} degenerate FBC set to NaN, '
              f'{df.ffc.isna().sum()} unstable models)')


if __name__ == '__main__':
    if sys.argv[1] == 'collect':             # python run_aq.py collect  -> data/f4_*.csv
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
