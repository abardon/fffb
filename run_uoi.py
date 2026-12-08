'''Minimal example: UoI VAR connectivity on random data. Run with: sbatch run_uoi.sh'''
import numpy as np
from mpi4py import MPI
from utils_uoi import DEFAULTS, compute_valid_idx, fit_uoi_var, residual_cov


def uoi_connectivity(X, lag=1, comm=None, **params):
    '''
    Fit a UoI VAR to X and return its coefficient matrix A, with A[i, j] = effect of unit j on unit i,
    and Q, the covariance of its one-step residuals (see residual_cov).
    X is (n_samples, n_features) or (n_trials, n_samples, n_features); lag windows stay within trials.
    params override utils_uoi.DEFAULTS, e.g. n_boots_sel, n_boots_est, num_admm, rho_scaler, tol.
    Must run under MPI (mpirun -n <multiple of num_admm>); call on every rank, only rank 0 needs X.
    Returns (A, Q): A is (n_features, n_features) for lag=1, else (lag, n_features, n_features);
    Q is (n_features, n_features). (None, None) on other ranks.
    '''
    comm = MPI.COMM_WORLD if comm is None else comm
    params = {**DEFAULTS, **params, 'lag': lag}
    params['num_admm'] = min(params['num_admm'], comm.Get_size())   # e.g. 1 when run without mpirun
    data = valid_idx = None
    if comm.Get_rank() == 0:
        X = np.asarray(X, dtype=float)
        X = X[None] if X.ndim == 2 else X                            # (trials, samples, features)
        data = X.reshape(-1, X.shape[-1])
        valid_idx = compute_valid_idx(X.shape[0], X.shape[1], lag)
    coefs, bias = fit_uoi_var(data, valid_idx, params, comm)
    if coefs is None:
        return None, None
    Q = residual_cov(X, np.asarray(coefs), np.asarray(bias))
    return (coefs[0] if lag == 1 else coefs), Q


#####################################
########### Run Main Code ###########
#####################################

if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # load data on rank 0 only: (n_trials, n_samples, n_units) or (n_samples, n_units)
    if rank == 0:
        X = np.random.default_rng(0).standard_normal((100, 20, 10))
    else:
        X = None

    A, Q = uoi_connectivity(X, comm=comm)            # call on every rank; returns (None, None) except on rank 0

    if rank == 0:
        print('A shape:', A.shape, '| nonzero entries:', (A != 0).sum(), 'of', A.size)
        print(np.round(A, 2))
        print('Q shape:', Q.shape)
        print(np.round(Q, 2))
