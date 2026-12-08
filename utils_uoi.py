'''
UoI VAR helpers (used by run_var.py and run_uoi.py). No data loading or saving.
Fitting must run under MPI (e.g. mpirun -n 32 python ...), with OMP_NUM_THREADS=2.

Functions
---------
compute_valid_idx(n_trials, n_bins_per_trial, lag)  sample indices whose lag window stays within one trial
fit_uoi_var(train_data, valid_idx, params, comm)    fit the UoI VAR; (coefs, bias) on rank 0, (None, None) elsewhere
calc_mase(test_data, coefs, bias)                   one-step MASE per unit vs. predicting the previous bin (any lag)
calc_r2(test_data, coefs, bias, train_mean=None)    one-step R^2 per unit vs. predicting the mean (any lag)
var_residuals(X, coefs, bias)                       within-trial one-step residuals x_t - prediction (any lag)
residual_cov(X, coefs, bias)                        Q = covariance of the one-step residuals (any lag)

DEFAULTS are the settings used for the Figure 3 fits (run_var.py).
'''
import numpy as np

DEFAULTS = {
    'lag':                 1,
    'num_admm':            8,     # MPI ranks per ADMM solve
    'n_boots_sel':         12,
    'n_boots_est':         12,
    'rho_scaler':          1.2,   # ADMM penalty update factor (pyuoi's default is 2.0)
    'imbalance_tolerance': 100,   # ADMM primal/dual residual ratio that triggers a rho update (pyuoi's default 10)
    'tol':                 1e-3,  # ADMM convergence tolerance
}


def compute_valid_idx(n_train_trials, n_bins_per_trial, lag):
    '''
    Sample indices, in trials stacked end to end, whose lag window stays within one trial (each trial's last
    `lag` bins are excluded), for pyuoi's valid_idx.

    Parameters
    ----------
    n_train_trials : int
        Number of stacked trials.
    n_bins_per_trial : int
        Bins per trial.
    lag : int
        VAR lag.

    Returns
    -------
    valid_idx : array of int (n_train_trials * (n_bins_per_trial - lag),)
        Row indices into the (n_train_trials * n_bins_per_trial, N) stacked data.
    '''
    return np.concatenate([
        np.arange(j * n_bins_per_trial, j * n_bins_per_trial + n_bins_per_trial - lag)
        for j in range(n_train_trials)
    ])


def fit_uoi_var(train_data, valid_idx, params, comm):
    '''
    Fit a UoI VAR (pyuoi UoI_Lasso, ADMM over MPI). Call on every MPI rank; only rank 0 needs the data.

    Parameters
    ----------
    train_data : array (n_samples, N) or None
        Trials stacked end to end along axis 0; axis 1 = units. None on ranks other than 0.
    valid_idx : array of int or None
        From compute_valid_idx (None on other ranks).
    params : dict
        DEFAULTS with overrides: lag, num_admm (ranks per ADMM solve), n_boots_sel, n_boots_est, rho_scaler,
        imbalance_tolerance, tol.
    comm : mpi4py communicator
        E.g. MPI.COMM_WORLD; its size must be a multiple of params['num_admm'].

    Returns
    -------
    coefs : array (lag, N, N) or None
        VAR_coef_; coefs[k][i, j] = effect of unit j at t-k-1 on unit i at t. None on ranks other than 0.
    bias : array (N,) or None
        VAR_bias_ (intercept, in the data's units). None on ranks other than 0.
    '''
    from pyuoi.linear_model import UoI_Lasso          # imported here so the other helpers work without pyuoi
    from pyuoi.linear_model.sparse_comm_util import build_bootstrap_comm
    boot_comm = build_bootstrap_comm(comm, params['num_admm'])

    uoi_lasso = UoI_Lasso(fit_VAR=True, fit_intercept=True, random_state=None,
                          n_boots_sel=params['n_boots_sel'], n_boots_est=params['n_boots_est'],
                          selection_frac=0.9, estimation_frac=0.9, n_lambdas=8,
                          stability_selection=0.75, estimation_score='r2',
                          estimation_target=None, eps=1e-3,
                          warm_start=True, copy_X=True, standardize=True, max_iter=1000, tol=params['tol'],
                          comm=boot_comm, global_comm=comm, n_admm=params['num_admm'],
                          rho_scaler=params['rho_scaler'], imbalance_tolerance=params['imbalance_tolerance'],
                          logger=None, solver='admm', estimation_solver="ls")
    # Deadlock fix: every rank of an ADMM group must start from the same z, or their adaptive-rho updates (and so
    # their convergence checks) drift apart and the group deadlocks. pyuoi draws z from an unseeded RNG per rank and
    # warm-starts only the workers, so: no warm start, and a fixed seed for the solver's z only. The global RNG state
    # is restored around each solve, so the bootstrap resamples stay random. (Also run with a deterministic
    # allreduce: see run_var.sh.)
    lm = uoi_lasso._selection_lm
    lm.warm_start, lm.random_state = False, 0
    if not getattr(type(lm), '_rng_restoring', False):
        _fit = type(lm).fit

        def fit_keep_rng(self, *args, **kwargs):
            state = np.random.get_state()
            try:
                return _fit(self, *args, **kwargs)
            finally:
                np.random.set_state(state)
        type(lm).fit, type(lm)._rng_restoring = fit_keep_rng, True

    if boot_comm is not None:
        if boot_comm.rank == 0:
            uoi_lasso.fit(lag=params['lag'], data=train_data, valid_idx=valid_idx)
        else:
            uoi_lasso.fit(lag=params['lag'], valid_idx=None)
    else:
        if uoi_lasso.solver == "admm":
            uoi_lasso.admm_queue()
    comm.barrier()

    if comm.Get_rank() != 0:
        return None, None
    return np.asarray(uoi_lasso.VAR_coef_), np.asarray(uoi_lasso.VAR_bias_)


def _one_step(X, coefs, bias):
    '''
    Within-trial one-step targets, VAR predictions and previous bins.

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
    coefs : array (N, N) or (lag, N, N)
        coefs[k] multiplies x_{t-k-1}.
    bias : array (N,)

    Returns
    -------
    target, pred, prev : arrays (n_pairs, N)
        n_pairs = n_trials * (n_samples - lag): x_t, the VAR's prediction of x_t, and x_{t-1}.
    '''
    X = np.asarray(X, dtype=float)
    X = X[None] if X.ndim == 2 else X
    A = np.asarray(coefs, dtype=float)
    A = A[None] if A.ndim == 2 else A
    p, L, N = len(A), X.shape[1], X.shape[-1]
    pred = bias + sum(X[:, p - k - 1:L - k - 1] @ A[k].T for k in range(p))   # targets need p predecessors in the trial
    return X[:, p:].reshape(-1, N), pred.reshape(-1, N), X[:, p - 1:L - 1].reshape(-1, N)


def calc_mase(test_data, coefs, bias):
    '''
    One-step mean absolute scaled error per unit: mean |error| of the VAR / mean |error| of predicting the
    previous bin (persistence). < 1 = beats persistence. Any number of lags.

    Parameters
    ----------
    test_data : array (n_samples, N) or (n_trials, n_samples, N)
    coefs : array (N, N) or (lag, N, N)
    bias : array (N,)

    Returns
    -------
    mase : array (N,)
        NaN for units that never change in test_data.
    '''
    tgt, pred, prev = _one_step(test_data, coefs, bias)
    persist = np.abs(tgt - prev).mean(0)
    return np.abs(tgt - pred).mean(0) / np.where(persist > 0, persist, np.nan)


def calc_r2(test_data, coefs, bias, train_mean=None):
    '''
    One-step R^2 per unit: 1 - SSE(VAR) / SSE(predicting the mean). Any number of lags.

    Parameters
    ----------
    test_data : array (n_samples, N) or (n_trials, n_samples, N)
    coefs : array (N, N) or (lag, N, N)
    bias : array (N,)
    train_mean : array (N,) or None
        Training data's per-unit mean, for an out-of-sample R^2; None = test_data's own mean.

    Returns
    -------
    r2 : array (N,)
        NaN for units that are constant in test_data.
    '''
    tgt, pred, _ = _one_step(test_data, coefs, bias)
    mu = tgt.mean(0) if train_mean is None else np.asarray(train_mean, dtype=float)
    sst = ((tgt - mu) ** 2).sum(0)
    return 1 - ((tgt - pred) ** 2).sum(0) / np.where(tgt.var(0) > 0, sst, np.nan)


def var_residuals(X, coefs, bias):
    '''
    Within-trial one-step residuals of a VAR, e_t = x_t - (bias + sum_k coefs[k] x_{t-k-1}).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
    coefs : array (N, N) or (lag, N, N)
        coefs[k] multiplies x_{t-k-1}.
    bias : array (N,)

    Returns
    -------
    E : array (n_trials, n_samples - lag, N)
        Axis 0 = trials (1 for 2-D X), axis 1 = time bins lag..n_samples-1 of the trial, axis 2 = units.
    '''
    X = np.asarray(X, dtype=float)
    X = X[None] if X.ndim == 2 else X
    A = np.asarray(coefs, dtype=float)
    A = A[None] if A.ndim == 2 else A
    p, L = len(A), X.shape[1]
    return X[:, p:] - (bias + sum(X[:, p - k - 1:L - k - 1] @ A[k].T for k in range(p)))


def residual_cov(X, coefs, bias):
    '''
    Q = covariance of a VAR's within-trial one-step residuals (e.g. on the training trials).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
    coefs : array (N, N) or (lag, N, N)
    bias : array (N,)

    Returns
    -------
    Q : array (N, N)
    '''
    E = var_residuals(X, coefs, bias)
    return np.cov(E.reshape(-1, E.shape[-1]), rowvar=False)
