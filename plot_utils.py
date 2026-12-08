'''
Plotting helpers for the publication figures.

Style: one plot per file, square axes whose x axis prints at exactly AX_IN inches, text at PRINT_PT, no grid, few
ticks. Figures are drawn at DESIGN_SCALE x print size (so they look big in a notebook) and scaled down on save;
SVG keeps editable text, PNG is 300 dpi at print size.

Functions
---------
fixed_axes_fig(nrows=1, ncols=1)            figure with a grid of fixed-size square axes; returns (fig, axes array)
square_fig()                                one fixed-size square axes; returns (fig, ax)
save(fig, name, fig_dir='figures')          SVG + PNG at print size
ticks(ax, nx=None, ny=4)                    at most nx / ny ticks at round values
stars(p)                                    '***', '**', '*' or 'n.s.'
bar_dots(ax, wide, cols, colors, labels)    mean +- SEM bars, one dot per row of wide, rows joined across bars
sig_brackets(ax, tops, pvals)               significance brackets between bars (adjacent pairs, then first-last)
lines_vs_dim(ax, df, metric, groups, ...)   mean +- SEM vs subspace dimension d, one line per group
qq_curves(ax, quant, groups, ...)           normal Q-Q curves, one per session x area, with a Gaussian 95% band
identity_scatter(ax, x, y, colors)          y vs x per group with the identity line
'''
import os
import re

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

# ---- colors (brand-neutral palette) ----
PERIOD_C = {'pre_oddball': '#2a78d6', 'dur_oddball': '#eb6834', 'recovery_oddball': '#1baf7a'}
PERIOD_LABEL = {'pre_oddball': 'Pre', 'dur_oddball': 'During', 'recovery_oddball': 'Recovery'}
INK, INK2, AXIS = '#0b0b0b', '#52514e', '#6f6e69'
A_C, Q_C, ROT_C = '#c98500', '#c3c2b7', '#8f8e86'   # Figure 4: carried by A / by Q (new each bin) / Q rotated

# ---- size: every plot's x axis prints at AX_IN inches, text at PRINT_PT ----
PRINT_PT = 8
AX_IN = 1.5
DESIGN_SCALE = 2.0                    # drawn at 2x, scaled by 1/2 on save
AX_DESIGN = AX_IN * DESIGN_SCALE
MARGIN_IN = 1.8                       # room for labels around the axes; cropped on save
BASE_PT = PRINT_PT * DESIGN_SCALE
BAR_FADE = 0.45                       # bars blended this far toward white when dots are drawn on them

mpl.rcParams.update({
    'font.size': BASE_PT, 'axes.titlesize': BASE_PT, 'axes.labelsize': BASE_PT, 'xtick.labelsize': BASE_PT,
    'ytick.labelsize': BASE_PT, 'legend.fontsize': BASE_PT, 'axes.grid': False, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': AXIS, 'axes.linewidth': 1.0, 'xtick.color': AXIS,
    'ytick.color': AXIS, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK, 'axes.labelcolor': INK,
    'axes.titlecolor': INK, 'svg.fonttype': 'none', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05,
})


def fixed_axes_fig(nrows=1, ncols=1, wgap=1.3, hgap=1.2):
    '''
    Figure with a grid of square axes of fixed size (AX_DESIGN inches, printed at AX_IN after save), so every
    plot's x axis prints at the same length regardless of label widths. Margins are cropped on save.

    Parameters
    ----------
    nrows, ncols : int
        Grid of axes.
    wgap, hgap : float
        Gaps between axes (design inches, i.e. 2x print).

    Returns
    -------
    fig : matplotlib Figure
    axes : array of Axes (nrows, ncols)
    '''
    W = 2 * MARGIN_IN + ncols * AX_DESIGN + (ncols - 1) * wgap
    H = 2 * MARGIN_IN + nrows * AX_DESIGN + (nrows - 1) * hgap
    fig = plt.figure(figsize=(W, H))
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            x0 = MARGIN_IN + c * (AX_DESIGN + wgap)
            y0 = H - MARGIN_IN - (r + 1) * AX_DESIGN - r * hgap
            axes[r, c] = fig.add_axes([x0 / W, y0 / H, AX_DESIGN / W, AX_DESIGN / H])
    fig.tight_layout = lambda *a, **k: None       # keep the axes at their fixed size; save() crops the margins
    # matplotlib's tight bbox counts only the part of an axis label over its axes: add full labels and titles.
    # bbox_extra_artists REPLACES the default list (legends, ...), so keep the defaults too.
    orig = fig.get_tightbbox

    def tightbbox_full_labels(renderer=None, bbox_extra_artists=None, **kw):
        extra = [t for a in fig.axes for t in (a.xaxis.label, a.yaxis.label, a.title, *a.texts) if t.get_text()]
        base = fig.get_default_bbox_extra_artists() if bbox_extra_artists is None else list(bbox_extra_artists)
        return orig(renderer, bbox_extra_artists=base + extra, **kw)
    fig.get_tightbbox = tightbbox_full_labels
    return fig, axes


def square_fig():
    '''
    One fixed-size square axes (fixed_axes_fig(1, 1)).

    Returns
    -------
    fig : matplotlib Figure
    ax : Axes
    '''
    fig, axes = fixed_axes_fig()
    return fig, axes[0, 0]


def save(fig, name, fig_dir='figures'):
    '''
    Save a figure as SVG (editable text) and 300 dpi PNG, both at print size (1 / DESIGN_SCALE of the drawn size).

    Parameters
    ----------
    fig : matplotlib Figure
    name : str
        File name without extension.
    fig_dir : str
        Folder (created if needed).

    Returns
    -------
    None (writes fig_dir/name.svg and fig_dir/name.png)
    '''
    from PIL import Image
    os.makedirs(fig_dir, exist_ok=True)
    svg, png = f'{fig_dir}/{name}.svg', f'{fig_dir}/{name}.png'
    fig.savefig(svg)
    s = open(svg).read()
    head_end = s.index('>', s.index('<svg'))
    head = re.sub(r'(width|height)="([0-9.]+)pt"',
                  lambda m: f'{m.group(1)}="{float(m.group(2)) / DESIGN_SCALE:.3f}pt"', s[:head_end])
    open(svg, 'w').write(head + s[head_end:])                  # same drawing (viewBox), smaller page
    fig.savefig(png, dpi=300)
    Image.open(png).save(png, dpi=(300 * DESIGN_SCALE,) * 2)   # same pixels, print size


def ticks(ax, nx=None, ny=4):
    '''
    At most nx / ny ticks per axis, at round values (steps 1, 2, 5).

    Parameters
    ----------
    ax : Axes
    nx, ny : int or None
        None leaves that axis unchanged.
    '''
    if ny:
        ax.yaxis.set_major_locator(MaxNLocator(ny, steps=[1, 2, 5, 10]))
    if nx:
        ax.xaxis.set_major_locator(MaxNLocator(nx, steps=[1, 2, 5, 10]))


def stars(p):
    '''
    Parameters
    ----------
    p : float

    Returns
    -------
    str
        '***' (p < 0.001), '**' (< 0.01), '*' (< 0.05), else 'n.s.' (also for NaN).
    '''
    return 'n.s.' if not np.isfinite(p) else '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def _sem(x):
    '''
    Parameters
    ----------
    x : array-like (n,)

    Returns
    -------
    float
        Standard error of the mean over the finite values.
    '''
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(len(x))


def _fade(c, f=BAR_FADE):
    '''
    Parameters
    ----------
    c : matplotlib color
    f : float
        Fraction blended toward white.

    Returns
    -------
    tuple (r, g, b)
    '''
    r = np.array(mpl.colors.to_rgb(c))
    return tuple(r + (1 - r) * f)


def bar_dots(ax, wide, cols, colors, labels, jitter=0.12, seed=0, bars=True):
    '''
    Bars of the mean +- SEM of each column, faded, with one dot per row (jittered) and thin grey lines joining
    each row's dots across the bars. bars=False: no bars (a black mean +- SEM marker instead) and no line at 0, so
    the y axis can zoom in on the data (for values far from 0, e.g. MASE).

    Parameters
    ----------
    ax : Axes
    wide : DataFrame (n_rows, >= len(cols))
        One row per paired unit (e.g. session x area), one column per bar; NaNs are skipped.
    cols : list
        Columns of wide to plot, in order (bar k at x = k).
    colors : list of colors (len(cols),)
    labels : list of str (len(cols),)
        x tick labels.
    jitter : float
        Half-width of the uniform x jitter of the dots.
    seed : int
        Jitter seed.
    bars : bool
        Draw bars from 0 (True) or only the mean +- SEM marker (False).

    Returns
    -------
    tops : list of float (len(cols),)
        Top of each bar's data (max of mean + SEM, the dots, and 0 if bars), for sig_brackets.
    '''
    Y = wide[cols].to_numpy(float)
    X = np.arange(len(cols))[None, :] + np.random.default_rng(seed).uniform(-jitter, jitter, Y.shape)
    tops = []
    for k, c in enumerate(cols):
        v = Y[:, k][np.isfinite(Y[:, k])]
        if bars:
            ax.bar(k, v.mean(), width=0.7, color=_fade(colors[k]), edgecolor='white', lw=2)
            ax.errorbar(k, v.mean(), yerr=_sem(v), color=INK, lw=1.8, capsize=5, capthick=1.8, zorder=4)
        else:
            ax.errorbar(k + 0.3, v.mean(), yerr=_sem(v), color=INK, marker='_', ms=14, mew=2.5, lw=1.8, capsize=0,
                        zorder=4)
        tops.append(max(v.mean() + _sem(v), v.max(), 0 if bars else -np.inf))
    for xr, yr in zip(X, Y):
        ok = np.isfinite(yr)
        if ok.sum() > 1:
            ax.plot(xr[ok], yr[ok], color=AXIS, lw=0.7, alpha=0.35, zorder=2.5)
    for k, c in enumerate(colors):
        ax.scatter(X[:, k], Y[:, k], s=26, color=c, edgecolor='white', lw=0.6, zorder=3)
    ax.set(xticks=range(len(cols)), xticklabels=labels)
    ax.tick_params(axis='x', length=0)
    if bars:
        ax.axhline(0, color=AXIS, lw=1)
    return tops


def _bracket(ax, x0, x1, y, h, label):
    '''
    Draw one significance bracket.

    Parameters
    ----------
    ax : Axes
    x0, x1 : float
        Ends (data x).
    y, h : float
        Base height and bracket height (data y).
    label : str
        Text above the bracket.
    '''
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color=INK, lw=1.4, clip_on=False)
    ax.text((x0 + x1) / 2, y + h, label, ha='center', va='bottom', color=INK,
            fontsize=BASE_PT * (1.0 if label == 'n.s.' else 1.25))


def sig_brackets(ax, tops, pvals, zero=True):
    '''
    Brackets labelled with stars(p) above bars at x = 0..n-1; adjacent pairs (i, i+1) go in a lower row, any
    other pair (e.g. first vs last) above them. Extends the y limits to fit.

    Parameters
    ----------
    ax : Axes
    tops : list of float (n_bars,)
        From bar_dots.
    pvals : dict {(i, j): p}
        Bar indices (i < j) and their p-value.
    zero : bool
        Keep 0 inside the y range (True, for bars from 0); False for bar_dots(bars=False).
    '''
    lo, hi = ax.get_ylim()
    lo0, hi0 = (min(lo, 0), max(hi, 0)) if zero else (lo, hi)
    span = hi0 - lo0
    h, gap = 0.03 * span, 0.05 * span
    y_adj = {}
    for (i, j), p in pvals.items():
        if j == i + 1:
            y_adj[(i, j)] = max(tops[i:j + 1]) + gap
            _bracket(ax, i + (0.04 if i > 0 else 0), j - 0.04, y_adj[(i, j)], h, stars(p))
    y_top = max(list(y_adj.values()) + [max(tops)]) + h + 0.15 * span     # clear of the lower row's stars
    for (i, j), p in pvals.items():
        if j != i + 1:
            _bracket(ax, i, j, y_top, h, stars(p))
            y_top += h + 0.16 * span
    ax.set_ylim(lo0, y_top + 0.06 * span)


def lines_vs_dim(ax, df, metric, groups, colors, labels, offset=0.1, star_ds=()):
    '''
    Mean +- SEM of a metric vs subspace dimension d, one line per group (offset along x for readability).

    Parameters
    ----------
    ax : Axes
    df : DataFrame
        Long table with columns 'period', 'd' and metric; one row per observation (e.g. session x area x period x d).
    metric : str
    groups : list
        Values of df.period, one line each.
    colors, labels : lists (len(groups),)
    offset : float
        x offset between neighbouring lines.
    star_ds : iterable of d
        d values marked with * along the bottom.
    '''
    for k, g in enumerate(groups):
        s = df[df.period == g].groupby('d')[metric]
        mean, err = s.mean(), s.apply(_sem)
        ax.errorbar(mean.index + (k - (len(groups) - 1) / 2) * offset, mean.values, yerr=err.values, color=colors[k],
                    marker='o', ms=7, lw=2, capsize=3, label=labels[k])
    ax.set(xlabel='subspace dimension d', xticks=sorted(df.d.unique()))
    ticks(ax, ny=4)
    if len(star_ds):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.12 * (hi - lo), hi)                  # room for the stars under the data
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for d in star_ds:
            ax.text(d, 0.01, '*', transform=tr, ha='center', va='bottom', fontsize=BASE_PT * 1.6, color=INK)


def qq_curves(ax, quant, groups, colors, labels, n_band=None, n_sim=1000, seed=0, lim=4.5):
    '''
    Normal Q-Q curves (sample quantile vs Gaussian quantile), one per curve id, colored by group, with the identity
    line and a grey 95% band of Q-Q curves of iid Gaussian samples of size n_band.

    Parameters
    ----------
    ax : Axes
    quant : DataFrame
        Long table: columns 'period' (the group), 'prob' (quantile level in (0, 1)), 'quantile' (sample quantile of
        a z-scored sample) and 'curve' (one id per curve, e.g. session x area); one row per curve x prob.
    groups : list
        Values of quant.period to draw, in order (later ones on top).
    colors, labels : lists (len(groups),)
    n_band : int or None
        Sample size of the Gaussian band (e.g. the median n); None = no band.
    n_sim : int
        Gaussian samples simulated for the band.
    seed : int
    lim : float
        Axis limits (-lim, lim), in SD.
    '''
    import scipy.stats
    probs = np.sort(quant['prob'].unique())
    zq = scipy.stats.norm.ppf(probs)
    if n_band:
        sim = np.quantile(np.random.default_rng(seed).standard_normal((n_sim, int(n_band))), probs, axis=1)
        lo, hi = np.percentile(sim, [2.5, 97.5], axis=1)
        ax.fill_between(zq, lo, hi, color='#c3c2b7', alpha=0.6, lw=0, zorder=1)
    for k, g in enumerate(groups):
        for i, (_, c) in enumerate(quant[quant.period == g].groupby('curve')):
            c = c.sort_values('prob')
            ax.plot(scipy.stats.norm.ppf(c['prob']), c['quantile'], color=colors[k], lw=0.8, alpha=0.5, zorder=2 + k,
                    label=labels[k] if i == 0 else None)
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, ls='--', lw=1.2, zorder=10)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel='Gaussian quantile (SD)', ylabel='residual quantile (SD)')
    ticks(ax, nx=4, ny=4)


def identity_scatter(ax, x, y, colors, labels=None, pad=0.06, pct=(1, 99)):
    '''
    Scatter of y vs x with the identity line, square limits covering the pct percentiles of both.

    Parameters
    ----------
    ax : Axes
    x, y : list of arrays
        One pair per group (e.g. period); NaNs are dropped.
    colors : list of colors (n_groups,)
    labels : list of str (n_groups,) or None
    pad : float
        Margin around the data, as a fraction of the range.
    pct : (low, high)
        Percentiles of all values that set the limits (a few extreme points may fall outside).

    Returns
    -------
    n_out : int
        Points outside the axes.
    '''
    allv = np.concatenate([np.concatenate([np.asarray(a, float) for a in x]), np.concatenate([np.asarray(b, float) for b in y])])
    allv = allv[np.isfinite(allv)]
    lo, hi = np.percentile(allv, pct)
    lo, hi = lo - pad * (hi - lo), hi + pad * (hi - lo)
    n_out = 0
    for k, (a, b) in enumerate(zip(x, y)):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ok = np.isfinite(a) & np.isfinite(b)
        n_out += int(((a[ok] < lo) | (a[ok] > hi) | (b[ok] < lo) | (b[ok] > hi)).sum())
        ax.scatter(a[ok], b[ok], s=26, color=colors[k], edgecolor='white', lw=0.6, zorder=3,
                   label=labels[k] if labels else None)
    ax.plot([lo, hi], [lo, hi], color=AXIS, ls='--', lw=1.2, zorder=1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ticks(ax, nx=4, ny=4)
    return n_out
