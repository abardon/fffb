'''
Poisson GLM-HMM helpers for the GLM-HMM section of utils.py (from glmhmm/glmhmm.py). No data loading or saving.
Shared coupling, state-switching baselines ("fixed coupling, switching state"):

    y_t | z_t = k  ~  Poisson( exp( A y_{t-1} + B_k ) )      (spike counts per bin)
    z_t  ~  Markov(P),  z_0 ~ pi

K = 1 is the stationary Poisson GLM; couple=False fixes A = 0 (switching baseline only).
Soft EM (forward-backward posteriors), ridge 0.5 * lam * ||A||_F^2, no ground truth used.
Each trial (segment) is an independent chain: no lag pair or transition crosses a trial boundary.
Log-likelihoods include -log(y!), so they are true log-probabilities.

Shapes: Y, Xp (T, N) counts at t and t-1 | A (N, N), A[i, j] = effect of unit j's last-bin count on unit i
        B (K, N) log baseline (counts/bin) | P (K, K), P[j, k] = p(z_{t+1} = k | z_t = j) | G (T, K) posteriors

Functions / classes
-------------------
lag_pairs(X)                                (Y, Xp, seg_starts) from (n_samples, N) or (n_trials, n_samples, N) counts
log_emissions(Y, Xp, A, B)                  (T, K) Poisson log-likelihood of each bin under each state
forward_backward(le, P, pi, seg_starts)     posteriors, expected transitions, first-bin posteriors, log-lik
mstep(Y, Xp, G, A, B, lam, couple)          (A, B) maximising the expected log-lik (convex; L-BFGS)
GLMHMM(K, lam, couple, ...)                 the model: fit, loglik, posterior, stationary, n_params
pick_lam(Y, Xp, seg_starts, lams)           ridge lam for the K=1 GLM, scored on the last 20% of the data
homogeneous_ll(Y, rate)                     log-lik of a constant-rate Poisson (the bits/spike baseline)
'''
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

ETA_MAX = 12.0     # cap on the log rate; only reached by extreme line-search steps
LAMS = (1, 3, 10, 30, 100, 300, 1000, 3000)


def lag_pairs(X):
    '''
    Pairs each bin with the previous bin of the same trial (trials stacked).

    Parameters
    ----------
    X : array (n_samples, N) or (n_trials, n_samples, N)
        Spike counts per bin.

    Returns
    -------
    Y : array (n_pairs, N)
        Counts at t (each trial's bins 1..n_samples-1); n_pairs = n_trials * (n_samples - 1).
    Xp : array (n_pairs, N)
        Counts at t-1.
    seg_starts : array of int (n_trials,)
        Row of Y where each trial starts.
    '''
    X = np.asarray(X, dtype=float)
    X = X[None] if X.ndim == 2 else X
    n_tr, L, N = X.shape
    return (X[:, 1:].reshape(-1, N), X[:, :-1].reshape(-1, N), np.arange(n_tr) * (L - 1))


# ------------------------------------------------------------------ emissions
def log_emissions(Y, Xp, A, B):
    '''
    Poisson log-likelihood of each bin under each state: sum_n [y_tn eta_tkn - exp(eta_tkn) - log y_tn!],
    eta_tkn = (A x_{t-1})_n + B_kn (capped at ETA_MAX).

    Parameters
    ----------
    Y, Xp : arrays (T, N)
        Counts at t and t-1 (lag_pairs).
    A : array (N, N)
    B : array (K, N)

    Returns
    -------
    le : array (T, K)
    '''
    eta = np.minimum((Xp @ A.T)[:, None, :] + B[None], ETA_MAX)
    return (Y[:, None, :] * eta - np.exp(eta)).sum(2) - gammaln(Y + 1).sum(1)[:, None]


# ------------------------------------------------------------ forward-backward
def _fb_segment(le, P, pi):
    '''
    Scaled forward-backward on one segment (one independent Markov chain).

    Parameters
    ----------
    le : array (T, K)
        Log emissions.
    P : array (K, K)
        Transitions, P[j, k] = p(z_{t+1} = k | z_t = j).
    pi : array (K,)
        Initial state distribution.

    Returns
    -------
    gamma : array (T, K)
        Posterior p(z_t = k | y).
    xi : array (K, K)
        Expected transition counts, summed over t.
    loglik : float
        log p(y) of the segment.
    '''
    T, K = le.shape
    m = le.max(1, keepdims=True)
    e = np.exp(le - m)                                        # per-bin max removed against underflow
    alpha, c = np.empty((T, K)), np.empty(T)
    a = pi * e[0]; c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ P) * e[t]
        c[t] = a.sum(); alpha[t] = a / c[t]
    beta = np.empty((T, K)); beta[-1] = 1.
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (e[t + 1] * beta[t + 1]) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(1, keepdims=True)
    xi = P * (alpha[:-1].T @ ((e[1:] * beta[1:]) / c[1:, None])) if T > 1 else np.zeros((K, K))
    return gamma, xi, np.log(c).sum() + m.sum()


def forward_backward(le, P, pi, seg_starts=(0,)):
    '''
    Forward-backward over several segments, each an independent chain started from pi.

    Parameters
    ----------
    le : array (T, K)
        Log emissions, segments stacked.
    P : array (K, K)
    pi : array (K,)
    seg_starts : sequence of int
        Row where each segment starts (first must be 0).

    Returns
    -------
    gamma : array (T, K)
        Posteriors.
    xi : array (K, K)
        Expected transition counts, summed over segments.
    g0 : array (K,)
        Summed posteriors of each segment's first bin.
    loglik : float
        Total log p(y).
    '''
    T, K = le.shape
    bounds = list(seg_starts) + [T]
    gamma, xi, g0, ll = np.empty((T, K)), np.zeros((K, K)), np.zeros(K), 0.
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        g, x, l = _fb_segment(le[s0:s1], P, pi)
        gamma[s0:s1] = g; xi += x; g0 += g[0]; ll += l
    return gamma, xi, g0, ll


# ------------------------------------------------------------------- M-step
def _mstep_obj(theta, Y, Xp, G, lam, N, K, couple):
    '''
    Expected negative log-lik + ridge, and its gradient, for the M-step. With sum_k G_tk = 1:
    sum_k G_tk exp(eta_tkn) = exp((Xp A^T)_tn) (G exp(B))_tn = R_tn;
    df/dA = (R - Y)^T Xp + lam A,  df/dB_kn = exp(B_kn) sum_t G_tk exp((Xp A^T)_tn) - sum_t G_tk y_tn.

    Parameters
    ----------
    theta : array (N*N + K*N,) if couple else (K*N,)
        Flattened (A, B).
    Y, Xp : arrays (T, N)
    G : array (T, K)
        State posteriors.
    lam : float
    N, K : int
    couple : bool

    Returns
    -------
    f : float
    grad : array, same shape as theta
    '''
    if couple:
        A, B = theta[:N * N].reshape(N, N), theta[N * N:].reshape(K, N)
        XA = Xp @ A.T
    else:
        A, B, XA = None, theta.reshape(K, N), np.zeros_like(Y)
    XA = np.minimum(XA, ETA_MAX - B.max(0))                   # overflow guard, inactive at sensible values
    E, eB = np.exp(XA), np.exp(B)
    R = E * (G @ eB)
    f = R.sum() - (Y * XA).sum() - (Y * (G @ B)).sum()
    gB = eB * (G.T @ E) - G.T @ Y
    if couple:
        f += 0.5 * lam * (A * A).sum()
        return f, np.concatenate([((R - Y).T @ Xp + lam * A).ravel(), gB.ravel()])
    return f, gB.ravel()


def mstep(Y, Xp, G, A, B, lam, couple=True, maxiter=500):
    '''
    Exact (convex) M-step for (A, B), warm-started; with G = ones((T, 1)) it is a ridge Poisson GLM fit.

    Parameters
    ----------
    Y, Xp : arrays (T, N)
        Counts at t and t-1.
    G : array (T, K)
        State posteriors.
    A : array (N, N)
    B : array (K, N)
        Starting values.
    lam : float
        Ridge on A.
    couple : bool
        False keeps A = 0.
    maxiter : int
        L-BFGS-B iterations.

    Returns
    -------
    A : array (N, N)
    B : array (K, N)
    '''
    N, K = Y.shape[1], G.shape[1]
    th0 = np.concatenate([A.ravel(), B.ravel()]) if couple else B.ravel()
    r = minimize(_mstep_obj, th0, args=(Y, Xp, G, lam, N, K, couple), jac=True,
                 method='L-BFGS-B', options=dict(maxiter=maxiter, gtol=1e-6))
    if couple:
        return r.x[:N * N].reshape(N, N), r.x[N * N:].reshape(K, N)
    return np.zeros((N, N)), r.x.reshape(K, N)


# --------------------------------------------------------------------- model
class GLMHMM:
    '''
    Shared-coupling Poisson GLM-HMM.
    K        number of states (1 = stationary GLM)
    lam      ridge on A (0.5 * lam * ||A||_F^2 on the summed log-lik)
    couple   False -> A fixed at 0
    p_pseudo pseudo-count on the diagonal of the expected transition counts (weak stickiness prior)
    After fit(): A, B, P, pi, hist (penalized log-lik per EM iteration). State 0 = lowest mean baseline.
    '''

    def __init__(self, K=2, lam=10., couple=True, p_pseudo=1., max_em=200, tol=1e-7):
        '''
        Parameters
        ----------
        K : int
            Number of states (1 = stationary GLM).
        lam : float
            Ridge on A (0.5 * lam * ||A||_F^2 on the summed log-lik).
        couple : bool
            False fixes A = 0.
        p_pseudo : float
            Pseudo-count on the diagonal of the expected transition counts (weak stickiness prior).
        max_em : int
            Maximum EM iterations.
        tol : float
            Relative change of the penalized log-lik that stops EM.
        '''
        self.K, self.lam, self.couple = K, float(lam), couple
        self.p_pseudo, self.max_em, self.tol = p_pseudo, max_em, tol

    def penalized_ll(self, ll):
        '''
        Parameters
        ----------
        ll : float
            Log-likelihood.

        Returns
        -------
        float
            ll - 0.5 lam ||A||_F^2 (ll itself if couple is False).
        '''
        return ll - 0.5 * self.lam * (self.A ** 2).sum() if self.couple else ll

    def _init(self, Y, Xp, rng, mode, A0=None, b0=None):
        '''
        Initial A, B, P, pi: A and mean baseline from a K = 1 GLM fit (unless given), baselines spread by +-0.3
        ('split') or randomly ('random'), sticky P (0.95 self-transition), uniform pi.

        Parameters
        ----------
        Y, Xp : arrays (T, N)
        rng : np.random.Generator
        mode : 'split' or 'random'
        A0 : array (N, N) or None
        b0 : array (N,) or None
            Starting coupling and baseline (e.g. from a K = 1 fit).

        Returns
        -------
        None (sets self.A, self.B, self.P, self.pi)
        '''
        N, K = Y.shape[1], self.K
        if A0 is None:
            A0, b0 = mstep(Y, Xp, np.ones((len(Y), 1)), np.zeros((N, N)),
                           np.log(Y.mean(0) + 1e-3)[None], self.lam, self.couple)
            b0 = b0[0]
        self.A = A0.copy() if self.couple else np.zeros((N, N))
        if K == 1:
            self.B = b0[None].copy()
        elif mode == 'split':
            self.B = b0[None] + np.linspace(-0.3, 0.3, K)[:, None]
        else:
            self.B = b0[None] + 0.3 * rng.standard_normal((K, N))
        self.P = np.full((K, K), 0.05 / max(K - 1, 1))       # sticky start: 0.95 self-transition
        np.fill_diagonal(self.P, 0.95 if K > 1 else 1.)
        self.pi = np.full(K, 1. / K)

    def fit(self, Y, Xp, seg_starts=(0,), n_restarts=3, seed=0, A0=None, b0=None):
        '''
        EM from n_restarts inits ('split' + random); keeps the best penalized log-lik. K = 1 is fit once (convex).
        States are then ordered by mean baseline (state 0 = least excitable).

        Parameters
        ----------
        Y, Xp : arrays (T, N)
            Counts at t and t-1 (lag_pairs).
        seg_starts : sequence of int
            Row where each trial starts (independent chains).
        n_restarts : int
        seed : int
        A0, b0 : arrays (N, N), (N,) or None
            Start from these (e.g. the K = 1 fit).

        Returns
        -------
        self
            With A (N, N), B (K, N), P (K, K), pi (K,), hist (list of the penalized log-lik per EM iteration).
        '''
        rng, best = np.random.default_rng(seed), None
        modes = ['split'] + ['random'] * (n_restarts - 1) if self.K > 1 else ['split']
        for mode in modes:
            self._init(Y, Xp, rng, mode, A0, b0)
            hist = self._em(Y, Xp, seg_starts)
            if best is None or hist[-1] > best[0]:
                best = (hist[-1], self.A.copy(), self.B.copy(), self.P.copy(), self.pi.copy(), hist)
        _, self.A, self.B, self.P, self.pi, self.hist = best
        o = np.argsort(self.B.mean(1))                        # state 0 = least excitable
        self.B, self.P, self.pi = self.B[o], self.P[np.ix_(o, o)], self.pi[o]
        return self

    def _em(self, Y, Xp, seg_starts):
        '''
        EM iterations from the current parameters, until the relative change of the penalized log-lik is < tol.

        Parameters
        ----------
        Y, Xp : arrays (T, N)
        seg_starts : sequence of int

        Returns
        -------
        hist : list of float
            Penalized log-lik at each iteration (parameters are updated in place).
        '''
        hist = []
        for it in range(self.max_em):
            G, xi, g0, ll = forward_backward(log_emissions(Y, Xp, self.A, self.B), self.P, self.pi, seg_starts)
            hist.append(self.penalized_ll(ll))
            if it > 0 and abs(hist[-1] - hist[-2]) < self.tol * abs(hist[-2]):
                break
            self.A, self.B = mstep(Y, Xp, G, self.A, self.B, self.lam, self.couple)
            if self.K > 1:
                Pn = xi + self.p_pseudo * np.eye(self.K)
                self.P = Pn / Pn.sum(1, keepdims=True)
                self.pi = (g0 + 1e-2) / (g0 + 1e-2).sum()
        return hist

    def loglik(self, Y, Xp, seg_starts=(0,), pi=None):
        '''
        Marginal log p(Y), states summed out (forward algorithm). Unpenalized.

        Parameters
        ----------
        Y, Xp : arrays (T, N)
        seg_starts : sequence of int
        pi : array (K,) or None
            Initial state distribution of each segment; None = stationary().

        Returns
        -------
        loglik : float
            Nats; includes -log(y!), so it is a true log-probability.
        '''
        pi = self.stationary() if pi is None else pi
        return forward_backward(log_emissions(Y, Xp, self.A, self.B), self.P, pi, seg_starts)[3]

    def posterior(self, Y, Xp, seg_starts=(0,)):
        '''
        Smoothed state posteriors; each segment's chain starts at stationary().

        Parameters
        ----------
        Y, Xp : arrays (T, N)
        seg_starts : sequence of int

        Returns
        -------
        G : array (T, K)
            p(z_t = k | Y); rows sum to 1.
        '''
        return forward_backward(log_emissions(Y, Xp, self.A, self.B), self.P, self.stationary(), seg_starts)[0]

    def stationary(self):
        '''
        Stationary distribution of P.

        Returns
        -------
        p : array (K,)
            Sums to 1 (ones(1) for K = 1).
        '''
        if self.K == 1:
            return np.ones(1)
        w, v = np.linalg.eig(self.P.T)
        p = np.real(v[:, np.argmin(np.abs(w - 1))])
        return p / p.sum()

    def n_params(self):
        '''
        Number of free parameters: N*N (A, if coupled) + K*N (B) + K(K-1) (P) + K-1 (pi).

        Returns
        -------
        int
        '''
        N, K = self.B.shape[1], self.K
        return (N * N if self.couple else 0) + K * N + K * (K - 1) + (K - 1)


def pick_lam(Y, Xp, seg_starts=(0,), lams=LAMS):
    '''
    Ridge strength for the coupled K = 1 GLM: fit on the first 80% of bins, best log-lik on the last 20%.

    Parameters
    ----------
    Y, Xp : arrays (T, N)
    seg_starts : sequence of int
    lams : sequence of float
        Candidates.

    Returns
    -------
    lam : float
    '''
    cut = int(0.8 * len(Y))
    tr = [s for s in seg_starts if s < cut]
    te = [s - cut for s in seg_starts if s >= cut]
    te = [0] + te if not te or te[0] != 0 else te
    scores = {lam: GLMHMM(K=1, lam=lam).fit(Y[:cut], Xp[:cut], tr).loglik(Y[cut:], Xp[cut:], te) for lam in lams}
    return max(scores, key=scores.get)


def homogeneous_ll(Y, rate):
    '''
    Log-likelihood of counts under a constant per-unit Poisson rate (the bits/spike baseline).

    Parameters
    ----------
    Y : array (T, N)
        Counts.
    rate : array (N,)
        Counts/bin, e.g. the training mean.

    Returns
    -------
    loglik : float
        Nats, including -log(y!).
    '''
    lr = np.log(np.maximum(rate, 1e-8))
    return (Y * lr - rate).sum() - gammaln(Y + 1).sum()
