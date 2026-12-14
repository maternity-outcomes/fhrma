"""FHR preprocessing and small signal utilities.

Ports of ``preprocess.m``, ``removesmallpart.m``, ``interpolFHR.m``,
``resamp.m``, ``avgsubsamp.m``, ``avgwin.m``, ``startendlist.m``,
``linearinterpolation.m`` and ``validaccident.m``.

Conventions: signals are 1-D NumPy arrays sampled at 4 Hz; missing signal is
coded as 0 (or NaN where stated). Event tables ("accidents") follow the MATLAB
layout: one column per event, rows ``[start; end(; peak)]``, in seconds unless
stated otherwise.
"""

from __future__ import annotations

import numpy as np

from ._matlab import interp, iround

__all__ = [
    "preprocess",
    "removesmallpart",
    "interpolFHR",
    "resamp",
    "avgsubsamp",
    "avgwin",
    "startendlist",
    "linearinterpolation",
    "validaccident",
]


def removesmallpart(fhr):
    """Remove aberrant values and short, untrustworthy pieces of signal."""
    fhr = np.array(fhr, dtype=float)
    fhr[(fhr > 220) | (fhr < 50)] = 0
    L = len(fhr)

    # 1) remove segments shorter than 5 s
    starts = np.flatnonzero((fhr[:-1] == 0) & (fhr[1:] > 0)) + 1  # 0-based
    for n in starts:
        z = np.flatnonzero(fhr[n:] == 0)
        if z.size == 0:
            continue
        f = z[0] + 1  # MATLAB 1-based offset of the first zero
        if f < 5 * 4:
            fhr[n : min(L, n + f + 1)] = 0

    # 2) remove segments shorter than 30 s that jump > 25 bpm away from
    #    their neighbours on both sides
    starts = np.flatnonzero((fhr[:-1] == 0) & (fhr[1:] > 0)) + 1
    for n in starts:
        z = np.flatnonzero(fhr[n:] == 0)
        if z.size == 0:
            continue
        f = z[0] + 1
        if f >= 30 * 4:
            continue
        before = np.flatnonzero(fhr[:n] > 0)
        after = np.flatnonzero(fhr[n + f :] > 0)
        if before.size == 0 or after.size == 0:
            continue  # MATLAB raises inside a try/catch here
        lastvalid = before[-1]
        nextvalid = after[0] + n + f
        seg_end = n + f - 2  # last sample of the segment (0-based)
        if fhr[n] - fhr[lastvalid] < -25 and fhr[seg_end] - fhr[nextvalid] < -25:
            fhr[n : min(L, n + f + 1)] = 0
        if fhr[n] - fhr[lastvalid] > 25 and fhr[seg_end] - fhr[nextvalid] > 25:
            fhr[n : min(L, n + f + 1)] = 0
    return fhr


def interpolFHR(fhr, return_bounds=False):
    """Linearly interpolate missing samples (0 or NaN).

    Missing samples before the first / after the last valid sample are set to
    that sample's value.

    Returns the interpolated signal, and if ``return_bounds`` is true also
    ``(d, f)``: the 0-based indices of the first and last valid samples
    (``None`` if there is no valid sample).
    """
    fhr = np.array(fhr, dtype=float)
    L = len(fhr)
    valid = (fhr > 0) & ~np.isnan(fhr)
    missing = (fhr == 0) | np.isnan(fhr)
    vidx = np.flatnonzero(valid)
    midx = np.flatnonzero(missing)
    if vidx.size == 0:
        return (fhr, None, None) if return_bounds else fhr

    n = int(vidx[0])  # 0-based
    fhr[: n + 1] = fhr[n]
    d = n
    while n is not None and n < L - 1:
        k = np.searchsorted(midx, n)
        if k >= midx.size:
            break
        n = int(midx[k])
        k = np.searchsorted(vidx, n)
        nf = int(vidx[k]) if k < vidx.size else None
        if nf is not None:
            fhr[n - 1 : nf + 1] = np.linspace(fhr[n - 1], fhr[nf], nf - n + 2)
        n = nf

    valid = (fhr > 0) & ~np.isnan(fhr)
    f = int(np.flatnonzero(valid)[-1])
    fhr[f:] = fhr[f]
    return (fhr, d, f) if return_bounds else fhr


def preprocess(fhr1, fhr2=None, toco=None, unreliable_signal=None):
    """Standard preprocessing of an FHR recording.

    Merges FHR1 and FHR2 (sample-wise maximum), blanks periods flagged as
    unreliable (``n x 2`` array of [start, end] in minutes), removes small
    untrustworthy segments and interpolates missing signal.

    Returns
    -------
    fhri : interpolated FHR
    fhr : FHR with NaN on missing signal
    toco : TOCO (unchanged)
    d, f : 0-based indices of the first / last non-missing samples
    """
    fhr1 = np.asarray(fhr1, dtype=float)
    if fhr2 is None or len(fhr2) == 0:
        fhr = fhr1.copy()
    else:
        fhr = np.maximum(fhr1, np.asarray(fhr2, dtype=float))
    if unreliable_signal is not None:
        u = np.atleast_2d(np.asarray(unreliable_signal, dtype=float))
        if u.size:
            for start, end in u.reshape(-1, 2):
                fhr[iround(start * 240 + 1) - 1 : iround(end * 240)] = 0
    fhr = removesmallpart(fhr)
    fhri, d, f = interpolFHR(fhr, return_bounds=True)
    fhr = fhr.copy()
    fhr[fhr == 0] = np.nan
    return fhri, fhr, toco, d, f


def resamp(x, factor, length, linear=False):
    """Upsample by ``factor`` (MATLAB ``interp`` or linear) and pad to ``length``."""
    x = np.asarray(x, dtype=float)
    if linear:
        y = np.zeros(len(x) * factor)
        for i in range(len(x) - 1):
            y[i * factor : (i + 1) * factor] = np.linspace(x[i], x[i + 1], factor + 1)[1:]
    else:
        y = interp(x, factor)
    if len(y) < length:
        y = np.concatenate([y, np.full(length - len(y), y[-1])])
    return y


def avgsubsamp(x, factor):
    """Subsample by averaging non-overlapping blocks of ``factor`` samples."""
    x = np.asarray(x, dtype=float)
    n = len(x) // factor
    return x[: n * factor].reshape(n, factor).mean(axis=1)


def avgwin(x, winl):
    """Mean on a sliding window ``[i-winl, i+winl]`` truncated at the edges."""
    x = np.asarray(x, dtype=float)
    L = len(x)
    i = np.arange(L)
    lo = np.maximum(0, i - winl)
    hi = np.minimum(L, i + winl + 1)
    # Sequential summation over each window (vectorised across windows) so
    # that results are bit-identical to MATLAB's mean(); some methods compare
    # these values for equality or round them.
    xp = np.concatenate([np.zeros(winl), x, np.zeros(winl)])
    acc = np.zeros(L)
    for k in range(2 * winl + 1):
        acc += xp[k : k + L]
    return acc / (hi - lo)


def startendlist(binsig):
    """Starts and ends (1-based, inclusive) of each run of true values.

    Returns a ``2 x n`` integer array.
    """
    b = np.concatenate([[False], np.asarray(binsig, dtype=bool), [False]])
    starts = np.flatnonzero(b[1:] & ~b[:-1]) + 1
    ends = np.flatnonzero(~b[1:] & b[:-1])
    return np.vstack([starts, ends]).astype(np.int64)


def linearinterpolation(x, y, xx):
    """Piecewise-linear interpolation with linear extrapolation at both ends."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xx = np.asarray(xx, dtype=float)
    yy = np.zeros(xx.shape)
    a = (y[1] - y[0]) / (x[1] - x[0])
    b = y[0] - a * x[0]
    m = xx < x[0]
    yy[m] = a * xx[m] + b
    for i in range(len(x) - 1):
        a = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
        b = y[i] - a * x[i]
        m = (xx >= x[i]) & (xx < x[i + 1])
        yy[m] = a * xx[m] + b
    m = xx >= x[-1]
    yy[m] = a * xx[m] + b
    return yy


def validaccident(accidents, varsig, duration_threshold, amplitude_threshold):
    """Keep accidents long and large enough to be true accelerations/decelerations.

    ``accidents`` is a ``k x n`` table in seconds. Returns ``(kept, rejected)``.
    """
    acc = np.asarray(accidents, dtype=float)
    if acc.ndim == 1:
        acc = acc.reshape(-1, 1) if acc.size else np.zeros((2, 0))
    acc = acc[:, acc[1, :] - acc[0, :] >= duration_threshold]
    varsig = np.asarray(varsig, dtype=float)
    keep = np.zeros(acc.shape[1], dtype=bool)
    for i in range(acc.shape[1]):
        s = iround(acc[0, i] * 4)
        e = iround(acc[1, i] * 4)
        keep[i] = np.max(varsig[max(s, 1) - 1 : e]) >= amplitude_threshold
    return acc[:, keep], acc[:, ~keep]
