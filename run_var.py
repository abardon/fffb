'''
Per-area lag-1 UoI VAR fits for Figure 3. Run with: sbatch run_var.sh (one array task per session x period, under
MPI). Needs pyuoi and mpi4py, not FCCA/torch (imports utils_data and utils_uoi only).

Data: as Figure 2 (run_ffc_fbc.py): 2 s windows from each oddball trial's trialStart, 100 ms spike counts,
Box-Cox (lambda = 0.5), per area. Units active in < MIN_ACTIVE of the training bins of ANY period are dropped from
every period (near-silent units make the ADMM solver diverge; the same units in every period keep the models
comparable). Train = first 90% of the period's trials (trial order), test = last 10%.

Output: VAR_DIR/<session>_<period>_<area>.pkl = dict(coefs (lag, N, N), bias (N,), X (n_trials, 20, N),
n_train_trials, trial_idxs, unit_ids, dropped_unit_ids, params). Existing files are skipped, so resubmitting is safe.
'''
import os
import sys
import pickle
from time import time

import numpy as np
from mpi4py import MPI

from utils_data import (AREA_NAMES, PERIODS, load_binned_units, load_trial_info, oddball_periods, valid_trials,
                        trial_windows, active_units)
from utils_uoi import DEFAULTS, compute_valid_idx, fit_uoi_var
from config import KS_DIR, MAT_PATH, RESULTS_DIR, SESSIONS     # raw data paths and sessions

VAR_DIR = RESULTS_DIR + '/var_fits'
BIN_SIZE, TRIAL_LENGTH = 100, 2000
TRAIN_FRAC = 0.9
MIN_ACTIVE = 0.01
PARAMS = {**DEFAULTS, 'lag': 1}
TASKS = [(s, p) for s in SESSIONS for p in PERIODS]          # array task id -> (session, period)


def out_path(session, period, area):
    return f'{VAR_DIR}/{session}_{period}_{area}.pkl'


def prepare(session, period):
    '''Each area's trials of `period` (units filtered over all periods). Returns {area: dict(X, trial_idxs, ...)}.'''
    date = session.split('_')[-1]
    binned, unit_ids = load_binned_units(KS_DIR.format(date=date), BIN_SIZE)
    info = load_trial_info(MAT_PATH.format(session=session))
    n_bins = binned[0].shape[0]
    trials = {p: valid_trials(info['trialStart'], idx, n_bins, BIN_SIZE, TRIAL_LENGTH)
              for p, idx in oddball_periods(info['task']).items()}
    data = {}
    for k, area in enumerate(AREA_NAMES):
        win = {p: trial_windows(binned[k], info['trialStart'], trials[p], BIN_SIZE, TRIAL_LENGTH) for p in PERIODS}
        keep = active_units([w[:int(TRAIN_FRAC * len(w))] for w in win.values()], binned[k].min(0), MIN_ACTIVE)
        data[area] = dict(X=win[period][..., keep], trial_idxs=trials[period], unit_ids=unit_ids[k][keep],
                          dropped_unit_ids=unit_ids[k][~keep])
    return data


if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    session, period = TASKS[int(sys.argv[1])]
    todo = [a for a in AREA_NAMES if not os.path.exists(out_path(session, period, a))]
    if rank == 0:
        print(f'{session} {period}: areas to fit {todo}', flush=True)
    if not todo:
        sys.exit(0)
    t0 = time()
    data = prepare(session, period) if rank == 0 else None
    if rank == 0:
        os.makedirs(VAR_DIR, exist_ok=True)
        print(f'data ready in {time() - t0:.0f} s:', {a: data[a]['X'].shape for a in todo}, flush=True)

    for area in todo:
        skip = None
        if rank == 0:
            X = data[area]['X']
            n_train = int(TRAIN_FRAC * len(X))
            if X.shape[-1] < 2 or n_train < 2 or len(X) == n_train:
                skip = f'{X.shape[-1]} units, {len(X)} trials'
        if comm.bcast(skip, root=0):
            if rank == 0:
                print(f'  {area}: skipped ({skip})', flush=True)
            continue
        t1 = time()
        train = valid = None
        if rank == 0:
            train = X[:n_train].reshape(-1, X.shape[-1])
            valid = compute_valid_idx(n_train, X.shape[1], PARAMS['lag'])
        coefs, bias = fit_uoi_var(train, valid, PARAMS, comm)
        if rank == 0:
            res = dict(coefs=coefs, bias=bias, X=X, n_train_trials=n_train, **{k: data[area][k] for k in
                       ['trial_idxs', 'unit_ids', 'dropped_unit_ids']},
                       params=dict(PARAMS, session=session, period=period, area=area, bin_size=BIN_SIZE,
                                   trial_length=TRIAL_LENGTH, train_frac=TRAIN_FRAC, min_active=MIN_ACTIVE))
            pickle.dump(res, open(out_path(session, period, area), 'wb'))
            print(f'  {area}: {X.shape[-1]} units, fit in {time() - t1:.0f} s', flush=True)
    if rank == 0:
        print(f'done in {time() - t0:.0f} s', flush=True)
