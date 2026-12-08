'''
Data loading for the anesthesia oddball sessions (numpy / scipy / pandas / h5py only, so it also runs in an env
without FCCA or torch, e.g. for the UoI VAR fits). utils.py re-exports everything here.

Per session: Kilosort 4 output (spike_times.npy at 30 kHz, spike_clusters.npy, cluster_info_mapped.tsv with
'group' and 'electrode') and a v7.3 .mat file with the trialInfo struct.

Functions
---------
load_binned_units(ks_dir, bin_size=100)     per-area Box-Cox(0.5) spike counts (n_bins, n_units) + unit ids
load_trial_info(mat_path)                   trialInfo task labels and trialStart times (s)
oddball_periods(task)                       trial indices of the pre / dur / recovery oddball blocks
valid_trials(starts, idxs, n_bins_total)    the trials whose window lies inside the recording
trial_windows(binned, starts, idxs)         (n_trials, n_bins_per_trial, n_units) windows from each trialStart
active_units(Xs, floor, min_active=0.01)    units active in at least min_active of the bins of every period
'''
import numpy as np

AREA_NAMES = ['LV', 'LD', 'RD', 'RV']                 # electrodes 0-31, 32-63, 64-95, 96-127
PERIODS = ['pre_oddball', 'dur_oddball', 'recovery_oddball']
FS_KILOSORT = 30000.
MIN_RATE_HZ = 0.1       # units firing below this (spikes/s over the whole recording) are excluded
MAX_RATE_MADS = 5       # units above median + 5 robust SDs (1.4826 MAD) of their area's rates are excluded


def load_binned_units(ks_dir, bin_size=100, lmbda=0.5):
    '''
    Binned, Box-Cox transformed spike counts of each area's 'good' Kilosort units over the whole recording.
      - spikes are histogrammed into int(tmax * 1000) equal bins on [0, tmax] (tmax = last spike), each clipped to
        at most 1 spike, and these ~1 ms bins are summed in groups of bin_size (the remainder at the end is dropped);
      - units are excluded per area by firing rate over the whole recording (spikes/s, after the clipping):
        rate < MIN_RATE_HZ (0.1 Hz) or rate > median + MAX_RATE_MADS robust SDs (1.4826 MAD) of the area's rates.

    Parameters
    ----------
    ks_dir : str
        Kilosort 4 output folder: spike_times.npy (samples at 30 kHz), spike_clusters.npy, cluster_info_mapped.tsv
        (columns 'cluster_id', 'group', 'electrode'; electrodes 0-31, 32-63, 64-95, 96-127 = AREA_NAMES).
    bin_size : int
        Bin width in ms.
    lmbda : float
        Box-Cox exponent: (x^lmbda - 1) / lmbda.

    Returns
    -------
    binned : list of 4 arrays (n_bins, n_units_area)
        One per AREA_NAMES; axis 0 = time bins from t = 0 (bin i = [i, i + 1) * bin_size ms), axis 1 = kept units.
    unit_ids : list of 4 arrays (n_units_area,)
        Kilosort cluster ids of the columns of binned.
    '''
    import pandas as pd
    from scipy.special import boxcox
    times = np.load(f'{ks_dir}/spike_times.npy').ravel() / FS_KILOSORT
    clusters = np.load(f'{ks_dir}/spike_clusters.npy').ravel()
    info = pd.read_csv(f'{ks_dir}/cluster_info_mapped.tsv', sep='\t')
    good = info[info['group'] == 'good']
    tmax = times.max()
    n_ms = int(tmax * 1000)
    n_bins = n_ms // bin_size
    binned, unit_ids = [], []
    for k in range(len(AREA_NAMES)):
        ids = good[(good['electrode'] >= 32 * k) & (good['electrode'] < 32 * (k + 1))]['cluster_id'].values
        counts, rates = [], []
        for u in ids:
            ms = np.minimum(np.histogram(times[clusters == u], bins=n_ms, range=(0, tmax))[0], 1)
            rates.append(ms.sum() / tmax)
            counts.append(ms[:n_bins * bin_size].reshape(n_bins, bin_size).sum(1))
        rates = np.array(rates)
        med = np.median(rates)
        keep = (rates >= MIN_RATE_HZ) & (rates <= med + MAX_RATE_MADS * 1.4826 * np.median(np.abs(rates - med)))
        X = np.array(counts, dtype=float).T[:, keep] if len(ids) else np.zeros((n_bins, 0))
        binned.append(boxcox(X, lmbda))
        unit_ids.append(ids[keep])
    return binned, unit_ids


def load_trial_info(mat_path):
    '''
    Task labels and trial start times from a session's v7.3 .mat file (read with h5py).

    Parameters
    ----------
    mat_path : str
        .mat file containing the struct trialInfo.

    Returns
    -------
    info : dict
        task : list of str (n_trials_session,), each trial's task label (e.g. 'oddball', 'lever');
        trialStart : array (n_trials_session,), trial start times in s, on the same clock as the spike times.
    '''
    import h5py
    with h5py.File(mat_path, 'r') as f:
        ti = f['trialInfo']
        task = [''.join(map(chr, f[r][()].ravel())) for r in ti['task'][()].ravel()]
        return dict(task=task, trialStart=np.asarray(ti['trialStart']).ravel())


def oddball_periods(task):
    '''
    Trial indices of the oddball blocks before, during and after anesthesia, from the switches of the task label.
    Session layout: pre_lever, pre_oddball, induction_lever, dur_oddball, dur_lever, recovery_oddball.
    The first trial after each switch is dropped (as in the original pipeline).

    Parameters
    ----------
    task : list of str (n_trials_session,)
        From load_trial_info.

    Returns
    -------
    periods : dict {period: array of int}
        Keys PERIODS ('pre_oddball', 'dur_oddball', 'recovery_oddball'); values = indices into the session's trials.
        Raises ValueError if there are fewer than 5 task switches.
    '''
    sw = [i for i in range(len(task) - 1) if task[i] != task[i + 1]]
    if len(sw) < 5:
        raise ValueError(f'expected >= 5 task switches, got {len(sw)}: session layout not as assumed')
    return {'pre_oddball': np.arange(sw[0] + 1, sw[1]),
            'dur_oddball': np.arange(sw[2] + 1, sw[3]),
            'recovery_oddball': np.arange(sw[4] + 1, len(task))}


def valid_trials(starts, idxs, n_bins_total, bin_size=100, trial_length=2000):
    '''
    The trials whose [trialStart, trialStart + trial_length) window lies inside the binned recording.

    Parameters
    ----------
    starts : array (n_trials_session,)
        trialStart times (s).
    idxs : array of int (n,)
        Candidate trial indices.
    n_bins_total : int
        Number of bins in the recording (binned[k].shape[0]).
    bin_size : int
        Bin width (ms).
    trial_length : int
        Window length (ms).

    Returns
    -------
    idxs_ok : array of int (n_ok,)
        The subset of idxs, in the same order.
    '''
    L = trial_length // bin_size
    b = (np.asarray(starts)[idxs] * 1000 / bin_size).astype(int)
    return np.asarray(idxs)[(b >= 0) & (b + L <= n_bins_total)]


def trial_windows(binned, starts, idxs, bin_size=100, trial_length=2000):
    '''
    Fixed-length windows of binned activity from each trial's start (bin = int(trialStart * 1000 / bin_size)).
    Trials stay separate, so lagged statistics never cross a trial boundary.

    Parameters
    ----------
    binned : array (n_bins, N)
        One area's binned activity (from load_binned_units).
    starts : array (n_trials_session,)
        trialStart times (s).
    idxs : array of int (n_trials,)
        Trials to take (check them with valid_trials first).
    bin_size, trial_length : int
        ms.

    Returns
    -------
    X : array (n_trials, trial_length // bin_size, N)
        Axis 0 = trials (order of idxs), axis 1 = time bins within the trial, axis 2 = units.
    '''
    L = trial_length // bin_size
    return np.stack([binned[int(starts[i] * 1000 / bin_size):][:L] for i in idxs])


def active_units(Xs, floor, min_active=0.01):
    '''
    Units active (above their empty-bin value) in at least min_active of the bins of every array in Xs. Used before
    the UoI VAR fits: near-silent units make the ADMM solver diverge, and keeping the same units in every period
    keeps the models comparable.

    Parameters
    ----------
    Xs : list of arrays (n_trials_i, n_samples, N)
        E.g. each period's training trials of one area (same N units in each).
    floor : float or array (N,)
        Value of an empty bin (Box-Cox(0) = -1 / lmbda = -2 for lmbda = 0.5).
    min_active : float
        Minimum fraction of bins with a spike.

    Returns
    -------
    keep : array of bool (N,)
    '''
    keep = np.ones(Xs[0].shape[-1], bool)
    for X in Xs:
        keep &= (np.asarray(X).reshape(-1, X.shape[-1]) > floor).mean(0) >= min_active
    return keep
