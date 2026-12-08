'''
Held-out FFC / FBC of every session x period x area (Figure 2). Run with: sbatch run_ffc_fbc.sh (one task per session)
or directly: python run_ffc_fbc.py <session index> [--force].

Data: 2 s windows from each oddball trial's trialStart, 100 ms spike counts, Box-Cox (lambda = 0.5), per area
(utils.load_binned_units / trial_windows). FFC/FBC: utils.ffc_fbc_cv, 5-fold CV over trials, FCCA lag window T = 4,
subspace dimensions d = 1..5. Folds and FCCA seeds are those of the original analysis (seed + 100 area + 10 period + fold).

Output: OUT_DIR/<session>.pkl = dict(rows = DataFrame, one row per period x area x fold x d with ffc, fbc, fbc_rand,
fbc_gain, angle, ...; coefs[(period, area, fold, d)] = (FFC V, FBC V); unit_ids; params).

Then  python run_ffc_fbc.py collect  writes Figure 2's plotted data, data/f2_ffc_fbc.csv (see collect).
'''
import os
import sys
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from utils import (AREA_NAMES, PERIODS, ffc_fbc_cv, load_binned_units, load_trial_info, oddball_periods,
                   trial_windows, valid_trials)

from config import KS_DIR, MAT_PATH, RESULTS_DIR, SESSIONS     # raw data paths and sessions

OUT_DIR = RESULTS_DIR + '/ffc_fbc'
PARAMS = dict(bin_size=100, trial_length=2000, dims=(1, 2, 3, 4, 5), T=4, n_folds=5, n_init=10, n_rand=20, seed=0)

_DATA = {}      # (period, area) -> trials; filled before the pool forks, so workers share it


def _job(key):
    p, a = key
    P = PARAMS
    t, k = PERIODS.index(p), AREA_NAMES.index(a)
    seeds = [P['seed'] + 100 * k + 10 * t + i for i in range(P['n_folds'])]
    rows, coefs = ffc_fbc_cv(_DATA[key], P['dims'], P['T'], P['n_folds'], P['n_init'], P['n_rand'], P['seed'], seeds)
    for r in rows:
        r.update(period=p, area=a, n_units=_DATA[key].shape[-1])
    return rows, {(p, a, f, d): v for (f, d), v in coefs.items()}


def run_session(session, n_workers=1):
    P = PARAMS
    date = session.split('_')[-1]
    t0 = time.time()
    binned, unit_ids = load_binned_units(KS_DIR.format(date=date), P['bin_size'])
    info = load_trial_info(MAT_PATH.format(session=session))
    n_bins = binned[0].shape[0]
    print(f'{session}: loaded in {time.time() - t0:.0f} s; units per area', [b.shape[1] for b in binned], flush=True)
    for p, idxs in oddball_periods(info['task']).items():
        ok = valid_trials(info['trialStart'], idxs, n_bins, P['bin_size'], P['trial_length'])
        if len(ok) < len(idxs):
            print(f'  {p}: {len(idxs) - len(ok)} of {len(idxs)} trials outside the recording, skipped')
        for k, a in enumerate(AREA_NAMES):
            if binned[k].shape[1] > min(P['dims']):
                _DATA[(p, a)] = trial_windows(binned[k], info['trialStart'], ok, P['bin_size'], P['trial_length'])
    with Pool(n_workers) as pool:
        out = pool.map(_job, list(_DATA), chunksize=1)
    rows = pd.DataFrame([r for o in out for r in o[0]])
    rows.insert(0, 'session', session)
    coefs = {k: v for o in out for k, v in o[1].items()}
    print(f'{session}: done in {time.time() - t0:.0f} s', flush=True)
    return dict(rows=rows, coefs=coefs, unit_ids=dict(zip(AREA_NAMES, unit_ids)), params=P)


FIG_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'f2_ffc_fbc.csv')


def collect(out_csv=FIG_DATA):
    '''
    Figure 2's data table from the per-session outputs: one row per session x area x period x d, each metric the
    median over CV folds. Degenerate FBC fits (|median FBC| > 1e3) get NaN fbc, fbc_rand, fbc_gain and angle.
    '''
    missing = [s for s in SESSIONS if not os.path.exists(f'{OUT_DIR}/{s}.pkl')]
    if missing:
        print('WARNING, missing sessions (run run_ffc_fbc.sh):', missing)
    rows = pd.concat([pickle.load(open(f'{OUT_DIR}/{s}.pkl', 'rb'))['rows'] for s in SESSIONS if s not in missing])
    keys = ['session', 'area', 'period', 'd']
    df = rows.groupby(keys)[['ffc', 'fbc', 'fbc_rand', 'fbc_gain', 'angle']].median()
    df = df.join(rows.groupby(keys).agg(n_units=('n_units', 'first'), n_folds=('fold', 'size'))).reset_index()
    bad = df.fbc.abs() > 1e3
    df.loc[bad, ['fbc', 'fbc_rand', 'fbc_gain', 'angle']] = np.nan
    df.insert(1, 'drug', df.session.str.split('_').str[1])
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f'wrote {out_csv}: {df.session.nunique()} sessions, {len(df)} rows, {bad.sum()} degenerate FBC set to NaN')
    return df


if __name__ == '__main__':
    if sys.argv[1] == 'collect':          # python run_ffc_fbc.py collect  -> data/f2_ffc_fbc.csv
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
