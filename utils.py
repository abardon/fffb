'''
Functions
---------
fb_subspace(X, T, d, n_init=10, seed=None)  feedback-controllable subspace via FCCA; returns (n_features, d)
ff_subspace(X, n_components=2)              feedforward-controllable subspace via PCA; returns (n_components, n_features)
stationary_distribution(A, Q)               stationary covariance of a VAR with one or more lags; returns (n, n)
fb_controllability_data(X, V, T)            FBC score -tr(P_f P_b) of subspace V on data X
fb_controllability_model(A, Q, V, T)        FBC score of subspace V for the VAR (A, Q), from its exact covariances
ff_controllability_data(X, d)               FFC score: fraction of variance in the top d PCs of data X
ff_controllability_model(A, Q, d)           FFC score of the VAR (A, Q), from its stationary covariance
ff_fb_angle_data(X, d, T)                   mean angle (deg) between the d-dim FFC and FBC subspaces of data X
ff_fb_angle_model(A, Q, d, T)               mean angle (deg) between the d-dim FFC and FBC subspaces of the VAR (A, Q)
spectral_radius(A)                          largest |eigenvalue| of A (slowest decay per step; < 1 = stable)
slowest_timescale(A, bin_size=1.)           time constant of A's slowest mode, in units of bin_size
top_eigvecs(S, d)                           top d eigenvectors of a symmetric matrix (e.g. Q's main directions)
slow_subspace(A, d)                         orthonormal basis for A's d slowest modes; returns (n, d)
q_a_alignment(A, Q, d=1)                    mean angle (deg) between Q's top d directions and A's d slowest modes
henrici(A)                                  non-normality of a lag-1 A (0 = normal, toward 1 = strongly non-normal)
rotate_q(Q, seed=None)                      Q with the same eigenvalues but random eigenvectors
normalize_a(A, s=0.)                        lag-1 A with its non-normal part scaled by s (0 = normal), same eigenvalues
symmetrize_a(A)                             (A A^T)^(1/2): symmetric lag-1 A with A's singular values as eigenvalues
diagonal_q(Q), diagonal_a(A)                Q without shared noise / A without coupling between units
ffc_fbc_model(A, Q, d=1, T=4, n_init=10)    FFC score, FBC score and FFC-FBC angle of the VAR (A, Q), exact
chance_angle(N, d, n_draw=500, seed=0)      mean angle (deg) between two random d-dim subspaces of R^N
holm(p)                                     Holm-adjusted p-values
sem(x)                                      standard error of the mean, ignoring NaNs
paired_tests(df, metrics, pairs)            paired Wilcoxon between periods on per-session means (areas averaged)

Data (in utils_data.py, re-exported here; Kilosort output + the session's v7.3 .mat with trialInfo)
load_binned_units(ks_dir, bin_size=100)     per-area Box-Cox(0.5) spike counts (n_bins, n_units) + unit ids
load_trial_info(mat_path)                   trialInfo task labels and trialStart times (s)
oddball_periods(task)                       trial indices of the pre / dur / recovery oddball blocks
trial_windows(binned, starts, idxs, ...)    (n_trials, n_bins_per_trial, n_units) windows from each trialStart
valid_trials(starts, idxs, ...)             the trials whose window lies inside the recording
active_units(Xs, floor, min_active=0.01)    units active in >= min_active of the bins of every period

Cross-validated FFC / FBC (held-out scores, folds over trials)
ffc_fbc_cv(X, dims, T=4, n_folds=5, ...)    per fold and d: held-out FFC, FBC, FBC gain over random subspaces, angle

GLM-HMM (Poisson, shared coupling A, K switching baselines; model code in utils_glmhmm.py; X = spike counts per bin)
glmhmm_fit(X, K=2, lam=None, couple=True)   fit; lam picked on held-out bins if None; returns a utils_glmhmm.GLMHMM
glmhmm_cv(X, Ks=(1, 2), n_folds=5)          held-out bits/spike of each K vs a constant-rate Poisson, per fold
glmhmm_states(X, model)                     posterior state probabilities p(z_t = k | X)
glmhmm_summary(model, bin_size=1.)          occupancy, mean dwell time and baseline-rate ratio of each state
glmhmm_remove_states(X, model)              counts minus the posterior-weighted state means (switching removed)
glmhmm_linear(X, model)                     linearised (A, Q): A = diag(mean rate) A_glm, Q = residual covariance
glmhmm_state_input(X, model)                (A, Q, inp): K=2 state as a persistent AR(1) input inp = (C, lam, q);
                                            pass inp= to stationary_distribution / *_model functions

The *_model functions take an optional inp = (C, lam, q): a shared latent input u_t = lam u_{t-1} + eta_t,
var(eta) = q, added as x_t = sum_k A_k x_{t-k} + C u_t + e_t, cov(e) = Q. Metrics are on x only.
'''

import numpy as np
import scipy.linalg
import torch
from scipy.optimize import minimize
from FCCA.cov_util import calc_cross_cov_mats_from_data
from FCCA.fcca import build_loss
from FCCA.base import ObjectiveWrapper, init_coef
from sklearn.decomposition import PCA
from utils_glmhmm import GLMHMM, lag_pairs, pick_lam, homogeneous_ll

##### Feedback - FCCA #####
def fb_subspace(X, T, d, n_init=10, seed=None):
    '''
    Feedback-controllable (FBC) subspace of the data, by FCCA (https://github.com/BouchardLab/FCCA).
    Same as FCCA's LQGComponentsAnalysis, except time is reversed within each trial
    (the package's X[::-1, :] reverses the trial order for 3-D X).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Activity; axis -1 = units (features), axis -2 = time bins, axis 0 of 3-D X = trials.
        Lagged statistics never cross a trial boundary.
    T : int
        Lag window (in bins) of FCCA's forward / backward predictions.
    d : int
        Subspace dimension (d < N).
    n_init : int
        Random orthonormal starts; the best (lowest loss) is kept.
    seed : int, None or np.random.Generator
        Seed of the random starts.

    Returns
    -------
    V : array (N, d)
        Orthonormal columns spanning the FBC subspace (project with X @ V).
    '''
    return _fit_fcca(*_data_ccms(X, T), d, n_init, seed)


def _fit_fcca(c, c_rev, d, n_init=10, seed=None):
    '''
    FCCA's optimization (L-BFGS-B, n_init random orthonormal starts) on given cross-covariances.

    Parameters
    ----------
    c : array (T + 1, N, N)
        Forward cross-covariances, c[k] = E[x_{t+k} x_t^T] (axis 0 = lag k = 0..T).
    c_rev : array (T + 1, N, N)
        Same for the whitened, time-reversed process.
    d : int
        Subspace dimension.
    n_init : int
        Number of random starts.
    seed : int, None or np.random.Generator
        int / None -> np.random.RandomState(seed); a Generator is used as is (ffc_fbc_cv passes one).

    Returns
    -------
    V : array (N, d)
        Orthonormal basis of the best start's subspace (lowest -FBC loss, no orthogonality penalty).
    '''
    c, c_rev = torch.tensor(c), torch.tensor(c_rev)
    loss = lambda v, lam: build_loss(c, c_rev, d, ortho_lambda=lam)(v.reshape(-1, d))
    def f_params(v_flat, requires_grad=True):
        v = torch.tensor(v_flat, requires_grad=requires_grad, dtype=torch.float64)
        return loss(v, 10.), v

    # seed: int / None -> RandomState; or a np.random.Generator (ffc_fbc_cv passes one, as the original pipeline did)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.RandomState(seed)
    fits = []
    for _ in range(n_init):
        obj = ObjectiveWrapper(f_params)
        v0 = init_coef(c.shape[-1], d, rng, 'random_ortho').ravel()
        V = scipy.linalg.orth(minimize(obj.func, v0, method='L-BFGS-B', jac=obj.grad, options={'ftol': 1e-6}).x.reshape(-1, d))
        fits.append((loss(torch.tensor(V), 0.).item(), V))
    return min(fits, key=lambda f: f[0])[1]  # projection matrix of the best start (lowest loss)


def _data_ccms(X, T):
    '''
    Cross-covariances of data for FCCA: forward, and those of the whitened, time-reversed data.

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Activity (centered here with its own mean over all trials and bins).
    T : int
        Largest lag.

    Returns
    -------
    c : array (T + 1, N, N)
        c[k] = E[x_{t+k} x_t^T], k = 0..T, from lag windows within trials. Note c[0] uses only the bins that have
        T successors in their trial (each trial's last T bins are left out).
    c_rev : array (T + 1, N, N)
        Same for X @ inv(c[0]) with time reversed within each trial.
    '''
    X = np.asarray(X, dtype=float)
    X = X[None] if X.ndim == 2 else X                          # (trials, samples, features)
    X = X - X.reshape(-1, X.shape[-1]).mean(0)
    zero = np.zeros((1, X.shape[-1]))
    c = calc_cross_cov_mats_from_data(X, T + 1, mean=zero)    # lagged windows stay within trials
    X_rev = (X @ np.linalg.inv(c[0]))[:, ::-1]                # whiten, reverse time in each trial
    return c, calc_cross_cov_mats_from_data(X_rev, T + 1, mean=zero)


##### Feedforward - PCA #####
def ff_subspace(X, n_components=2):
    '''
    Feedforward-controllable (FFC) subspace: the top principal components (PCA, trials pooled).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Activity; axis -1 = units. All bins of all trials are pooled.
    n_components : int
        Number of components d.

    Returns
    -------
    components : array (n_components, N)
        Rows = orthonormal principal directions, largest variance first (note: rows, so use .T for an (N, d) basis).
    '''
    X = np.asarray(X, dtype=float)
    model = PCA(n_components=n_components).fit(X.reshape(-1, X.shape[-1]))
    return model.components_ # Projection matrix corresponding to the optimized projection


##### UoI VAR #####
# see utils_uoi.py, run_uoi.py, and run_uoi.sh

##### Stationary distribution #####
def stationary_distribution(A, Q, inp=None):
    '''
    Stationary covariance Pi of the VAR x_t = sum_k A_k x_{t-k} + b + e_t, cov(e_t) = Q.
    (The stationary mean is (I - sum_k A_k)^-1 b and doesn't affect Pi.)

    Parameters
    ----------
    A : array (n, n) or (lag, n, n)
        VAR coefficients; A[k] multiplies x_{t-k-1} (pyuoi's VAR_coef_ order); A[k][i, j] = effect of unit j on unit i.
    Q : array (n, n)
        Covariance of the one-step residuals e_t.
    inp : tuple (C, lam, q) or None
        Optional persistent shared input C u_t, u_t = lam u_{t-1} + eta_t, var(eta) = q:
        C array (n,) or (n, 1) loading per unit, lam float in (-1, 1) persistence, q float > 0 (e.g. from
        glmhmm_state_input). None = no input.

    Returns
    -------
    Pi : array (n, n)
        Stationary covariance of x (raises ValueError if the VAR is unstable).
    '''
    return _var_ccms(A, Q, 0, inp)[0]


def _var_ccms(A, Q, T, inp=None):
    '''
    Exact cross-covariances of the VAR (A, Q). Lags are stacked into one state (companion form F), whose covariance
    solves Pi_s = F Pi_s F^T + Q_s; E[s_{t+k} s_t^T] = F^k Pi_s, and x's part is the top-left (n, n) block.
    With inp, u_{t-1} is appended to the state: x_t gets lam C u_{t-1} + C eta_t, u_t = lam u_{t-1} + eta_t.

    Parameters
    ----------
    A, Q, inp : as in stationary_distribution
    T : int
        Largest lag.

    Returns
    -------
    c : array (T + 1, n, n)
        c[k] = E[x_{t+k} x_t^T], k = 0..T (axis 0 = lag).
    '''
    F, n = _companion(A)
    Q_s = np.zeros_like(F)
    Q_s[:n, :n] = Q                                           # noise only enters the newest lag
    if inp is not None:
        C, lam, q = np.ravel(inp[0]).astype(float), float(inp[1]), float(inp[2])
        m = len(F)
        F, Q_s = np.pad(F, ((0, 1), (0, 1))), np.pad(Q_s, ((0, 1), (0, 1)))
        F[:n, m], F[m, m] = lam * C, lam
        Q_s[:n, :n] += q * np.outer(C, C)                     # C eta_t enters x_t ...
        Q_s[:n, m] = Q_s[m, :n] = q * C                       # ... and u_t, with the same eta_t
        Q_s[m, m] = q
    if np.abs(np.linalg.eigvals(F)).max() >= 1:
        raise ValueError('VAR is unstable (spectral radius >= 1): no stationary distribution')
    M = scipy.linalg.solve_discrete_lyapunov(F, Q_s)
    M, out = (M + M.T) / 2, []
    for _ in range(T + 1):
        out.append(M[:n, :n])
        M = F @ M
    return np.stack(out)


def _companion(A):
    '''
    Companion matrix of a VAR: the lag-1 VAR on the stacked state (x_t, ..., x_{t-lag+1}).

    Parameters
    ----------
    A : array (n, n) or (lag, n, n)
        VAR coefficients, A[k] multiplying x_{t-k-1}.

    Returns
    -------
    F : array (n * lag, n * lag)
        Top block row = A[0] ... A[lag-1]; identities below shift the lags.
    n : int
        Number of units.
    '''
    A = np.asarray(A, dtype=float)
    A = A[None] if A.ndim == 2 else A
    p, n = A.shape[:2]
    F = np.eye(n * p, k=-n)
    F[:n] = np.hstack(A)
    return F, n


def _fb_score(c, c_rev, V):
    '''
    FBC score -tr(P_f P_b) of a subspace, from given cross-covariances (FCCA's loss, no orthogonality penalty).

    Parameters
    ----------
    c, c_rev : arrays (T + 1, N, N)
        Forward and reverse-time cross-covariances (as from _data_ccms, _model_ccms or _heldout_ccms).
    V : array (N, d)
        Subspace basis (orthonormal columns).

    Returns
    -------
    score : float
        -tr(P_f P_b); higher (closer to 0) = more feedback controllable.
    '''
    V = np.asarray(V, dtype=float).reshape(c.shape[-1], -1)
    return -build_loss(torch.tensor(c), torch.tensor(c_rev), V.shape[1], ortho_lambda=0.)(torch.tensor(V)).item()


##### Feedback controllability - data #####
def fb_controllability_data(X, V, T):
    '''
    FBC score -tr(P_f P_b) of a subspace on data (in-sample: statistics from the same X).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Activity; axis -1 = units.
    V : array (N, d)
        Subspace basis, e.g. from fb_subspace.
    T : int
        Lag window, as used to fit V.

    Returns
    -------
    score : float
        Higher (closer to 0) = more feedback controllable.
    '''
    return _fb_score(*_data_ccms(X, T), V)


##### Feedback controllability - model #####
def fb_controllability_model(A, Q, V, T, inp=None):
    '''
    FBC score of a subspace for the VAR (A, Q) itself, from its exact cross-covariances (no sampling noise);
    the same score as fb_controllability_data on infinitely long data from the model.

    Parameters
    ----------
    A, Q, inp : as in stationary_distribution
    V : array (n, d)
        Subspace basis.
    T : int
        Lag window.

    Returns
    -------
    score : float
    '''
    return _fb_score(*_model_ccms(A, Q, T, inp), V)


def _model_ccms(A, Q, T, inp=None):
    '''
    Exact forward cross-covariances of the VAR (A, Q), and those of its whitened, time-reversed process.

    Parameters
    ----------
    A, Q, inp : as in stationary_distribution
    T : int
        Largest lag.

    Returns
    -------
    c, c_rev : arrays (T + 1, n, n)
        c[k] = E[x_{t+k} x_t^T]; c_rev[k] = W c[k]^T W with W = inv(c[0]).
    '''
    c = _var_ccms(A, Q, T, inp)
    W = np.linalg.inv(c[0])
    return c, np.stack([W @ ck.T @ W for ck in c])


def _mean_angle(U, V):
    '''
    Mean principal angle between two subspaces.

    Parameters
    ----------
    U : array (N, d1)
    V : array (N, d2)
        Bases (columns) of the two subspaces; need not be orthonormal.

    Returns
    -------
    angle : float
        Mean of the min(d1, d2) principal angles, in degrees (0 = same subspace, 90 = orthogonal).
    '''
    return np.degrees(scipy.linalg.subspace_angles(U, V)).mean()


def _top_var_fraction(C, d):
    '''
    Fraction of the total variance of a covariance matrix in its top d eigenvalues.

    Parameters
    ----------
    C : array (N, N)
        Covariance.
    d : int

    Returns
    -------
    fraction : float in [0, 1]
    '''
    ev = np.linalg.eigvalsh(C)[::-1]
    return ev[:d].sum() / ev.sum()


##### Feedforward controllability - data #####
def ff_controllability_data(X, d):
    '''
    FFC score: fraction of the data's variance in its top d principal components (in-sample, trials pooled).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Activity; axis -1 = units.
    d : int

    Returns
    -------
    fraction : float in [0, 1]
        Multiply by 100 for %.
    '''
    X = np.asarray(X, dtype=float)
    return _top_var_fraction(np.cov(X.reshape(-1, X.shape[-1]), rowvar=False), d)


##### Feedforward controllability - model #####
def ff_controllability_model(A, Q, d, inp=None):
    '''
    FFC score of the VAR (A, Q): fraction of its stationary variance in the top d eigenvectors.

    Parameters
    ----------
    A, Q, inp : as in stationary_distribution
    d : int

    Returns
    -------
    fraction : float in [0, 1]
    '''
    return _top_var_fraction(stationary_distribution(A, Q, inp), d)


##### Feedforward / feedback angle - data #####
def ff_fb_angle_data(X, d, T, n_init=10, seed=None):
    '''
    Mean principal angle between the d-dim FFC (PCA) and FBC (FCCA) subspaces fit to the same data.

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Activity; axis -1 = units.
    d : int
        Subspace dimension.
    T : int
        FCCA lag window.
    n_init, seed : as in fb_subspace

    Returns
    -------
    angle : float
        Degrees (0 = same subspace, 90 = orthogonal).
    '''
    return _mean_angle(ff_subspace(X, d).T, fb_subspace(X, T, d, n_init, seed))


##### Feedforward / feedback angle - model #####
def ff_fb_angle_model(A, Q, d, T, n_init=10, seed=None, inp=None):
    '''
    Mean principal angle between the FFC and FBC subspaces of the VAR (A, Q) itself, from its exact covariances:
    FFC = top d eigenvectors of the stationary covariance, FBC = FCCA on the model's cross-covariances.

    Parameters
    ----------
    A, Q, inp : as in stationary_distribution
    d : int
    T : int
        FCCA lag window.
    n_init, seed : as in fb_subspace

    Returns
    -------
    angle : float
        Degrees.
    '''
    c, c_rev = _model_ccms(A, Q, T, inp)
    return _mean_angle(top_eigvecs(c[0], d), _fit_fcca(c, c_rev, d, n_init, seed))


##### Model properties #####
def spectral_radius(A):
    '''
    Largest |eigenvalue| of A (of its companion matrix for multi-lag A): the factor by which the slowest mode
    decays per time step. < 1 = stable; closer to 1 = slower, more persistent dynamics.

    Parameters
    ----------
    A : array (n, n) or (lag, n, n)

    Returns
    -------
    rho : float
    '''
    return np.abs(np.linalg.eigvals(_companion(A)[0])).max()


def slowest_timescale(A, bin_size=1.):
    '''
    Time constant of A's slowest mode, tau = -bin_size / ln(spectral radius).

    Parameters
    ----------
    A : array (n, n) or (lag, n, n)
    bin_size : float
        Duration of one time step (e.g. 100 for ms).

    Returns
    -------
    tau : float
        In the units of bin_size.
    '''
    return -bin_size / np.log(spectral_radius(A))


def top_eigvecs(S, d):
    '''
    Top eigenvectors of a symmetric matrix (e.g. a covariance, or Q for its main shared-noise directions).

    Parameters
    ----------
    S : array (n, n)
        Symmetric.
    d : int

    Returns
    -------
    U : array (n, d)
        Orthonormal eigenvectors (columns), largest eigenvalue first.
    '''
    return np.linalg.eigh(S)[1][:, ::-1][:, :d]


def slow_subspace(A, d, tol=1e-8):
    '''
    Orthonormal basis for A's d slowest modes (largest |eigenvalue|; a complex pair contributes its real and
    imaginary parts). For multi-lag A: the x_t part of the companion matrix's slowest eigenvectors.

    Parameters
    ----------
    A : array (n, n) or (lag, n, n)
    d : int
    tol : float
        |imaginary part| above which an eigenvalue counts as complex.

    Returns
    -------
    U : array (n, d)
        Orthonormal columns (fewer than d if the modes span less).
    '''
    F, n = _companion(A)
    lam, V = np.linalg.eig(F)
    basis = []
    for i in np.argsort(-np.abs(lam)):
        for v in ([V[:n, i].real, V[:n, i].imag] if abs(lam[i].imag) > tol else [V[:n, i].real]):
            for u in basis:                                   # Gram-Schmidt against the modes already kept
                v = v - (u @ v) * u
            if np.linalg.norm(v) > 1e-6:
                basis.append(v / np.linalg.norm(v))
            if len(basis) == d:
                return np.column_stack(basis)
    return np.column_stack(basis)


def q_a_alignment(A, Q, d=1):
    '''
    Mean angle between Q's top d directions (main shared noise) and A's d slowest modes.

    Parameters
    ----------
    A : array (n, n) or (lag, n, n)
    Q : array (n, n)
    d : int

    Returns
    -------
    angle : float
        Degrees; 0 = aligned.
    '''
    return _mean_angle(top_eigvecs(Q, d), slow_subspace(A, d))


def henrici(A):
    '''
    Henrici departure from normality, sqrt(||A||_F^2 - sum |lambda_i|^2) / ||A||_F.
    Lag-1 only: a companion matrix is non-normal by construction.

    Parameters
    ----------
    A : array (n, n) or (1, n, n)

    Returns
    -------
    h : float in [0, 1]
        0 = normal (orthogonal eigenvectors); toward 1 = strongly non-normal (transient amplification). NaN if A = 0.
    '''
    A = _lag1(A)
    fro = np.linalg.norm(A)
    lam = np.linalg.eigvals(A)
    return np.sqrt(max(fro ** 2 - (np.abs(lam) ** 2).sum(), 0)) / fro if fro > 0 else np.nan


def _lag1(A):
    '''
    A lag-1 VAR matrix as a 2-D array.

    Parameters
    ----------
    A : array (n, n) or (1, n, n)

    Returns
    -------
    A : array (n, n)
        Raises ValueError for multi-lag A.
    '''
    A = np.asarray(A, dtype=float)
    A = A[0] if A.ndim == 3 and len(A) == 1 else A
    if A.ndim != 2:
        raise ValueError('only defined for a lag-1 A (n, n)')
    return A


##### Model manipulations #####
def rotate_q(Q, seed=None):
    '''
    Q with the same eigenvalues (how concentrated the shared noise is) but uniformly random eigenvectors
    (where it points).

    Parameters
    ----------
    Q : array (n, n)
        Symmetric positive (semi-)definite.
    seed : int or None

    Returns
    -------
    Q_rot : array (n, n)
    '''
    Z, R = np.linalg.qr(np.random.default_rng(seed).standard_normal(np.shape(Q)))
    Z = Z * np.sign(np.diag(R))                               # uniformly random (Haar) orthogonal matrix
    return (Z * np.linalg.eigvalsh(Q)) @ Z.T


def normalize_a(A, s=0.):
    '''
    Scale A's non-normal part by s, keeping its eigenvalues: A_s = Z (D + s N) Z^T from the real Schur form
    A = Z T Z^T, with D = T's (block-)diagonal made normal and N = T - D. Lag-1 only.

    Parameters
    ----------
    A : array (n, n) or (1, n, n)
    s : float
        0 = normal A with A's eigenvalues; 1 = A itself.

    Returns
    -------
    A_s : array (n, n)
    '''
    A = _lag1(A)
    top = np.abs(np.linalg.eigvals(A)).max()
    T, Z, _ = scipy.linalg.schur(A, output='real', sort=lambda re, im: np.hypot(re, im) >= top - 1e-9)
    D = np.zeros_like(T)
    i, n = 0, len(T)
    while i < n:
        if i + 1 < n and abs(T[i + 1, i]) > 1e-12:            # 2x2 block = complex pair: normal block, same eigenvalues
            a = (T[i, i] + T[i + 1, i + 1]) / 2
            disc = ((T[i, i] - T[i + 1, i + 1]) / 2) ** 2 + T[i, i + 1] * T[i + 1, i]
            w = np.sqrt(max(-disc, 0))
            D[i:i + 2, i:i + 2] = [[a, w], [-w, a]]
            i += 2
        else:
            D[i, i] = T[i, i]
            i += 1
    return Z @ (D + s * (T - D)) @ Z.T


def symmetrize_a(A):
    '''
    (A A^T)^(1/2) = U S U^T from A = U S V^T: a symmetric (normal) matrix whose eigenvalues are A's singular values
    and whose eigenvectors are A's left singular vectors. Lag-1 only.

    Parameters
    ----------
    A : array (n, n) or (1, n, n)

    Returns
    -------
    A_sym : array (n, n)
        Unstable as a VAR if A's largest singular value >= 1.
    '''
    U, sv, _ = np.linalg.svd(_lag1(A))
    return (U * sv) @ U.T


def diagonal_q(Q):
    '''
    Q without shared noise: each unit keeps its own noise variance, all covariances set to 0.

    Parameters
    ----------
    Q : array (n, n)

    Returns
    -------
    Q_diag : array (n, n)
    '''
    return np.diag(np.diag(Q))


def diagonal_a(A):
    '''
    A without coupling between units: each unit keeps its own persistence A_ii (every lag for multi-lag A).

    Parameters
    ----------
    A : array (n, n) or (lag, n, n)

    Returns
    -------
    A_diag : array, same shape as A
    '''
    A = np.asarray(A, dtype=float)
    return np.diag(np.diag(A)) if A.ndim == 2 else np.stack([np.diag(np.diag(Ak)) for Ak in A])


def ffc_fbc_model(A, Q, d=1, T=4, n_init=10, seed=None, inp=None):
    '''
    FFC score, FBC score and FFC-FBC angle of the VAR (A, Q), exactly from its covariances (no sampling noise):
    FFC = top d eigenvectors of the stationary covariance, FBC = FCCA optimized on the exact cross-covariances.

    Parameters
    ----------
    A, Q, inp : as in stationary_distribution
    d : int
        Subspace dimension.
    T : int
        FCCA lag window.
    n_init : int
        FCCA random restarts (best kept).
    seed : int, sequence of ints, np.random.Generator or None
        FCCA initialization seed (an int or sequence is passed to np.random.default_rng).

    Returns
    -------
    dict(ffc, fbc, angle) : floats
        Fraction of variance in the top d PCs; -tr(P_f P_b) of the FCCA subspace; mean principal angle (deg).
        Raises ValueError if the VAR is unstable (no stationary distribution).
    '''
    c, c_rev = _model_ccms(A, Q, T, inp)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    V = _fit_fcca(c, c_rev, d, n_init, rng)
    return dict(ffc=_top_var_fraction(c[0], d), fbc=_fb_score(c, c_rev, V), angle=_mean_angle(top_eigvecs(c[0], d), V))


##### Statistics #####
def chance_angle(N, d, n_draw=500, seed=0):
    '''
    Mean principal angle between two random d-dim subspaces of R^N: the angle expected by chance.

    Parameters
    ----------
    N : int
        Ambient dimension (e.g. number of units).
    d : int
        Subspace dimension.
    n_draw : int
        Number of random pairs averaged.
    seed : int

    Returns
    -------
    angle : float
        Degrees.
    '''
    rng = np.random.default_rng(seed)
    rand = lambda: np.linalg.qr(rng.standard_normal((N, d)))[0]
    return np.mean([_mean_angle(rand(), rand()) for _ in range(n_draw)])


def holm(p):
    '''
    Holm-adjusted p-values (family = the values passed in).

    Parameters
    ----------
    p : array-like (n_tests,)
        Raw p-values (no NaNs).

    Returns
    -------
    p_adj : array (n_tests,)
        Adjusted p-values, same order as p.
    '''
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def sem(x):
    '''
    Standard error of the mean, ignoring NaNs.

    Parameters
    ----------
    x : array-like (n,)

    Returns
    -------
    sem : float
        std(ddof=1) / sqrt(number of non-NaN values).
    '''
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return x.std(ddof=1) / np.sqrt(len(x))


def paired_tests(df, metrics, pairs, unit='session'):
    '''
    Paired Wilcoxon signed-rank tests between periods, on per-`unit` means (areas averaged within a session,
    since areas of one session aren't independent). Holm adjustment is left to the caller (the family is a choice).

    Parameters
    ----------
    df : DataFrame
        Long table, one row per observation, with columns `unit` (e.g. 'session'), 'period' and each metric.
    metrics : list of str
        Metric columns to test.
    pairs : list of (period_a, period_b)
        The tested difference is b - a.
    unit : str
        Column whose levels are the paired observations (rows with the same unit and period are averaged).

    Returns
    -------
    tests : DataFrame
        One row per (pair, metric): metric, a, b, mean_diff (mean of b - a over units), n (units with both),
        n_up (units with b > a), p (two-sided Wilcoxon; NaN if n <= 5).
    '''
    import pandas as pd
    from scipy.stats import wilcoxon
    m = df.groupby([unit, 'period'])[list(metrics)].mean().unstack('period')
    rows = []
    for a, b in pairs:
        for k in metrics:
            dd = (m[(k, b)] - m[(k, a)]).dropna()
            rows.append(dict(metric=k, a=a, b=b, mean_diff=dd.mean(), n=len(dd), n_up=int((dd > 0).sum()),
                             p=wilcoxon(dd).pvalue if len(dd) > 5 else np.nan))
    return pd.DataFrame(rows)


##### Data loading #####
# in utils_data.py (no FCCA / torch needed); re-exported here
from utils_data import (AREA_NAMES, PERIODS, FS_KILOSORT, MIN_RATE_HZ, MAX_RATE_MADS, load_binned_units,
                        load_trial_info, oddball_periods, valid_trials, trial_windows, active_units)


##### Cross-validated FFC / FBC #####
def kfold_trials(idxs, n_folds=5, seed=0):
    '''
    Shuffle trial indices and split them into folds for cross-validation.

    Parameters
    ----------
    idxs : array (n_trials,)
        Trial indices (or positions 0..n_trials-1).
    n_folds : int
    seed : int
        np.random.RandomState(seed) permutation (the original analysis's folds).

    Returns
    -------
    folds : list of n_folds arrays
        Near-equal, disjoint subsets of idxs; together they cover idxs.
    '''
    return np.array_split(np.random.RandomState(seed).permutation(np.asarray(idxs)), n_folds)


def _heldout_ccms(X_test, mean, W, T):
    '''
    Cross-covariances of held-out trials for scoring a trained FBC subspace. The test data are centered with the
    TRAINING mean and the reverse-time process is whitened with the TRAINING inverse covariance, so no test
    statistic enters the transform (only the cross-covariances come from the test data).

    Parameters
    ----------
    X_test : array (n_trials, n_samples, N)
        Held-out trials.
    mean : array (N,)
        Training mean of each unit.
    W : array (N, N)
        Inverse of the training lag-0 covariance (inv(c[0]) from _data_ccms on the training trials).
    T : int
        Largest lag.

    Returns
    -------
    c, c_rev : arrays (T + 1, N, N)
        Forward and whitened reverse-time cross-covariances, for _fb_score.
    '''
    zero = np.zeros((1, X_test.shape[-1]))
    Xc = X_test - mean
    c = calc_cross_cov_mats_from_data(Xc, T + 1, mean=zero)
    return c, calc_cross_cov_mats_from_data((Xc @ W)[:, ::-1], T + 1, mean=zero)


def ffc_fbc_cv(X, dims=(1, 2, 3, 4, 5), T=4, n_folds=5, n_init=10, n_rand=20, seed=0, fcca_seeds=None):
    '''
    Held-out FFC and FBC with n_folds-fold cross-validation over trials. In each fold, on the training trials:
    FFC subspace = top d PCs (all training bins), FBC subspace = FCCA (lag window T). Scored on the held-out trials:
      ffc       fraction of held-out variance in the d training PCs
      fbc       -tr(P_f P_b) of the FBC subspace (training mean and whitening, see _heldout_ccms)
      fbc_rand  mean fbc of n_rand random orthonormal d-dim subspaces, scored the same way
      fbc_gain  fbc - fbc_rand. A test fold whose covariance differs from training can push raw fbc below the
                no-information level; random subspaces share that mismatch, so the gain is what the FBC subspace adds.
      angle     mean principal angle (deg) between the training FFC and FBC subspaces

    Parameters
    ----------
    X : array (n_trials, n_samples, N)
        One period x area: axis 0 = trials, axis 1 = time bins within a trial, axis 2 = units.
    dims : iterable of int
        Subspace dimensions d; d >= N is skipped.
    T : int
        FCCA lag window (bins).
    n_folds : int
        Folds over trials (kfold_trials(seed)).
    n_init : int
        FCCA random starts per fit.
    n_rand : int
        Random subspaces per fold and d for fbc_rand (0 = skip; fbc_rand and fbc_gain are then NaN).
    seed : int
        Fold shuffling, and the random subspaces (np.random.default_rng([seed, fold, d])).
    fcca_seeds : list of int (n_folds,) or None
        Seed of FCCA's starts in each fold (np.random.default_rng, fresh for each d); default seed + fold.

    Returns
    -------
    rows : list of dict
        One per fold x d: fold, d, ffc, fbc, fbc_rand, fbc_gain, angle, n_train, n_test (trials).
    coefs : dict {(fold, d): (V_ffc, V_fbc)}
        Each V is (N, d) with orthonormal columns, fit on that fold's training trials.
    '''
    X = np.asarray(X, dtype=float)
    N = X.shape[-1]
    folds = kfold_trials(np.arange(len(X)), n_folds, seed)
    fcca_seeds = [seed + i for i in range(n_folds)] if fcca_seeds is None else fcca_seeds
    rows, coefs = [], {}
    for i in range(n_folds):
        te = folds[i]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != i])
        if len(tr) == 0 or len(te) == 0:
            continue
        c, c_rev = _data_ccms(X[tr], T)                     # training: centered, whitened, reversed in time
        mean = X[tr].reshape(-1, N).mean(0)
        hc, hc_rev = _heldout_ccms(X[te], mean, np.linalg.inv(c[0]), T)
        Xte = (X[te] - mean).reshape(-1, N)
        total_var = Xte.var(0, ddof=1).sum()
        # training PCs, from all training bins (c[0] leaves out each trial's last T bins, so isn't used here)
        U = top_eigvecs(np.cov(X[tr].reshape(-1, N), rowvar=False), N)
        for d in dims:
            if d >= N:
                continue
            V_ff = U[:, :d]
            V_fb = _fit_fcca(c, c_rev, d, n_init, np.random.default_rng(fcca_seeds[i]))
            rng = np.random.default_rng([seed, i, d])
            rand = [_fb_score(hc, hc_rev, np.linalg.qr(rng.standard_normal((N, d)))[0]) for _ in range(n_rand)]
            fbc = _fb_score(hc, hc_rev, V_fb)
            rows.append(dict(fold=i, d=d, ffc=(Xte @ V_ff).var(0, ddof=1).sum() / total_var, fbc=fbc,
                             fbc_rand=np.mean(rand) if n_rand else np.nan,
                             fbc_gain=fbc - np.mean(rand) if n_rand else np.nan,
                             angle=_mean_angle(V_ff, V_fb), n_train=len(tr), n_test=len(te)))
            coefs[(i, d)] = (V_ff, V_fb)
    return rows, coefs


##### GLM-HMM #####
# Model code in utils_glmhmm.py. X = spike counts per bin, (n_samples, n_units) or (n_trials, n_samples, n_units);
# each bin is predicted from the previous bin of the same trial, so outputs start at a trial's second bin.
def glmhmm_fit(X, K=2, lam=None, couple=True, n_restarts=3, seed=0):
    '''
    Fit the Poisson GLM-HMM y_t | z_t = k ~ Poisson(exp(A y_{t-1} + B_k)): coupling A shared by all states,
    K states with their own baselines B_k, Markov transitions P. K > 1 coupled fits start from the K = 1 fit.

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Spike counts per bin; each bin is predicted from the previous bin of the same trial.
    K : int
        Number of states (1 = stationary Poisson GLM).
    lam : float or None
        Ridge on A; None = picked from utils_glmhmm.LAMS with the K = 1 GLM on the last 20% of bins.
    couple : bool
        False fixes A = 0 (switching baselines only).
    n_restarts : int
        EM restarts for K > 1.
    seed : int

    Returns
    -------
    model : utils_glmhmm.GLMHMM
        .A (N, N), A[i, j] = effect of unit j's last count on unit i's log rate; .B (K, N) log baseline (counts/bin);
        .P (K, K), P[j, k] = p(z_{t+1} = k | z_t = j); .lam. State 0 = lowest mean baseline.
    '''
    Y, Xp, s = lag_pairs(X)
    lam = pick_lam(Y, Xp, s) if lam is None else lam
    kw = {}
    if K > 1 and couple:
        g1 = GLMHMM(K=1, lam=lam).fit(Y, Xp, s)
        kw = dict(A0=g1.A, b0=g1.B[0])
    return GLMHMM(K=K, lam=lam, couple=couple).fit(Y, Xp, s, n_restarts=n_restarts, seed=seed, **kw)


def _segment_starts(rows, trial_starts):
    '''
    Where contiguous runs start in a subset of rows, splitting also at trial starts.

    Parameters
    ----------
    rows : array of int (n,)
        Sorted row indices (into the stacked lag pairs) of a train or test split.
    trial_starts : array of int
        Rows where trials start (seg_starts of lag_pairs).

    Returns
    -------
    starts : array of int
        Positions within rows where a new segment (independent chain) begins.
    '''
    new = np.ones(len(rows), bool)
    new[1:] = (np.diff(rows) != 1) | np.isin(rows[1:], trial_starts)
    return np.flatnonzero(new)


def glmhmm_cv(X, Ks=(1, 2), lam=None, couple=True, n_folds=5, n_restarts=3, seed=0):
    '''
    Held-out comparison of GLM-HMMs with different numbers of states (e.g. K = 2 vs the stationary GLM K = 1).
    Folds = contiguous blocks of whole trials if there are >= n_folds trials, else contiguous blocks of time.
    In each fold lam is picked on the training data (if None) and shared by all K; each model is scored by its
    marginal log-lik of the test block (state never given: forward algorithm), relative to a constant-rate Poisson.

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Spike counts per bin.
    Ks : tuple of int
        Numbers of states to compare.
    lam : float or None
        Ridge on A (None = picked per fold).
    couple : bool
        False fixes A = 0.
    n_folds, n_restarts, seed : int

    Returns
    -------
    out : dict
        bits : {K: array (n_folds,)} held-out bits/spike gain over a constant-rate Poisson;
        ll : {K: array (n_folds,)} held-out log-lik (nats); ll_hom : array (n_folds,) constant-rate log-lik;
        n_spikes : array (n_folds,) test spikes; lam : array (n_folds,) ridge used.
        Pooled gain of K = 2 over K = 1: (ll[2] - ll[1]).sum() / n_spikes.sum() / ln 2.
    '''
    Y, Xp, s = lag_pairs(X)
    n = len(Y)
    cuts = s[np.linspace(0, len(s), n_folds + 1).astype(int)[:-1]] if len(s) >= n_folds \
        else np.linspace(0, n, n_folds + 1).astype(int)[:-1]
    cuts = np.append(cuts, n)
    out = dict(ll={K: [] for K in Ks}, ll_hom=[], n_spikes=[], lam=[])
    for f in range(n_folds):
        te = np.arange(cuts[f], cuts[f + 1])
        tr = np.setdiff1d(np.arange(n), te)
        s_tr, s_te = _segment_starts(tr, s), _segment_starts(te, s)
        Ytr, Xtr, Yte, Xte = Y[tr], Xp[tr], Y[te], Xp[te]
        lam_f = pick_lam(Ytr, Xtr, s_tr) if lam is None else lam
        g1 = GLMHMM(K=1, lam=lam_f, couple=couple).fit(Ytr, Xtr, s_tr)
        for K in Ks:
            kw = dict(A0=g1.A, b0=g1.B[0]) if (K > 1 and couple) else {}
            m = g1 if K == 1 else GLMHMM(K=K, lam=lam_f, couple=couple).fit(Ytr, Xtr, s_tr, n_restarts, seed, **kw)
            out['ll'][K].append(m.loglik(Yte, Xte, s_te))
        out['ll_hom'].append(homogeneous_ll(Yte, Ytr.mean(0)))
        out['n_spikes'].append(Yte.sum())
        out['lam'].append(lam_f)
    out = {k: ({K: np.array(v) for K, v in val.items()} if isinstance(val, dict) else np.array(val))
           for k, val in out.items()}
    out['bits'] = {K: (out['ll'][K] - out['ll_hom']) / out['n_spikes'] / np.log(2) for K in Ks}
    return out


def _by_trial(Z, X):
    '''
    Rows of lag_pairs(X) reshaped back to trials.

    Parameters
    ----------
    Z : array (n_pairs, ...)
        One row per lag pair (n_pairs = n_trials * (n_samples - 1)).
    X : array (n_samples, N) or (n_trials, n_samples, N)
        The data Z came from (only its shape is used).

    Returns
    -------
    Z : array (n_samples - 1, ...) for 2-D X, (n_trials, n_samples - 1, ...) for 3-D X
    '''
    return Z if np.ndim(X) == 2 else Z.reshape(np.shape(X)[0], np.shape(X)[1] - 1, *Z.shape[1:])


def glmhmm_states(X, model):
    '''
    Smoothed posterior state probabilities p(z_t = k | X).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Spike counts per bin.
    model : utils_glmhmm.GLMHMM
        Fitted (glmhmm_fit).

    Returns
    -------
    G : array (n_samples - 1, K) or (n_trials, n_samples - 1, K)
        Entry t is the state of bin t + 1 of the trial (bin 0 has no previous bin); rows sum to 1.
        State 0 = lowest baseline.
    '''
    Y, Xp, s = lag_pairs(X)
    return _by_trial(model.posterior(Y, Xp, s), X)


def glmhmm_summary(model, bin_size=1.):
    '''
    Per-state summary of a fitted GLM-HMM.

    Parameters
    ----------
    model : utils_glmhmm.GLMHMM
    bin_size : float
        Duration of one bin (sets the unit of dwell).

    Returns
    -------
    summary : dict of arrays (K,)
        occupancy : stationary distribution of P;
        dwell : mean dwell time bin_size / (1 - P_kk);
        rate_ratio : summed baseline rate of the state / that of state 0 (ignoring coupling).
    '''
    return dict(occupancy=model.stationary(),
                dwell=bin_size / np.maximum(1 - np.diag(model.P), 1e-12),
                rate_ratio=np.exp(model.B).sum(1) / np.exp(model.B[0]).sum())


def glmhmm_remove_states(X, model):
    '''
    Data with the state switching removed: counts minus the posterior-weighted state means,
    y_t - sum_k p(z_t = k | X) m_k (m_k = mean counts in state k), e.g. for the *_data functions.

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Spike counts per bin.
    model : utils_glmhmm.GLMHMM

    Returns
    -------
    Y_res : array (n_samples - 1, N) or (n_trials, n_samples - 1, N)
        Starts at each trial's second bin.
    '''
    Y, Xp, s = lag_pairs(X)
    G = model.posterior(Y, Xp, s)
    m = (G.T @ Y) / G.sum(0)[:, None]
    return _by_trial(Y - G @ m, X)


def glmhmm_linear(X, model):
    '''
    Linearised GLM-HMM coupling as a VAR(1) for the *_model functions: y_t - ybar = A (y_{t-1} - ybar) + e_t,
    A = diag(ybar) A_glm (d rate_i / d y_j at the mean rate). The state switching ends up in Q (as white noise).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Spike counts per bin.
    model : utils_glmhmm.GLMHMM

    Returns
    -------
    A : array (N, N)
        A[i, j] = effect of unit j on unit i (counts per count).
    Q : array (N, N)
        Covariance of the residuals e (within trials).
    '''
    Y, Xp, _ = lag_pairs(X)
    ybar = Y.mean(0)
    A = ybar[:, None] * model.A
    E = (Y - ybar) - (Xp - ybar) @ A.T
    return A, np.cov(E, rowvar=False)


def glmhmm_state_input(X, model):
    '''
    K = 2 GLM-HMM with the state as a persistent shared input (exact second-order statistics of a 2-state chain):
        y_t - ybar = A (y_{t-1} - ybar) + C u_t + e_t,   u_t = lam u_{t-1} + eta_t,   var(eta) = q
    A = diag(ybar) A_glm; C = mean_t exp(A_glm y_{t-1}) * (exp(B_1) - exp(B_0)) (rate jump of the switch, counts/bin);
    lam = P_00 + P_11 - 1; q = p (1 - p)(1 - lam^2), p = stationary P(state 1); Q = covariance of e, the residual
    after A and C (p(z_t = 1 | X) - p).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Spike counts per bin.
    model : utils_glmhmm.GLMHMM
        K = 2 (raises ValueError otherwise).

    Returns
    -------
    A : array (N, N)
    Q : array (N, N)
    inp : tuple (C, lam, q)
        C array (N,), lam float, q float; pass as inp= to stationary_distribution / ff_controllability_model /
        fb_controllability_model / ff_fb_angle_model.
    '''
    if model.K != 2:
        raise ValueError('glmhmm_state_input needs a K=2 model')
    Y, Xp, s = lag_pairs(X)
    ybar = Y.mean(0)
    A = ybar[:, None] * model.A
    C = np.exp(Xp @ model.A.T).mean(0) * (np.exp(model.B[1]) - np.exp(model.B[0]))
    p = model.stationary()[1]
    lam = model.P[0, 0] + model.P[1, 1] - 1
    u = model.posterior(Y, Xp, s)[:, 1] - p
    E = (Y - ybar) - (Xp - ybar) @ A.T - np.outer(u, C)
    return A, np.cov(E, rowvar=False), (C, lam, p * (1 - p) * (1 - lam ** 2))
