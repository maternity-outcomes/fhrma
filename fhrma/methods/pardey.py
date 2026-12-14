"""Method P (``aampardey.m``), Dawes/Redman style baseline.

Pardey J, Moulden M, Redman CWG. A computer system for the numerical analysis
of nonstress tests. Am J Obstet Gynecol 2002;186:1095-1103.
"""

from __future__ import annotations

import numpy as np

from .._matlab import butterfilt, mround
from ..preprocessing import avgsubsamp, resamp
from .simple import simpleaddetection


def aampardey(fhr):
    """Pardey baseline with the standard simple A/D detection.

    Returns ``(baseline, acc, dec, falseacc, falsedec)``.
    """
    fhr = np.asarray(fhr, dtype=float)
    hbi = mround(60000.0 / fhr)
    shbi = avgsubsamp(hbi, 15)
    blhbi = _baselineloop(shbi)
    baseline = resamp(60000.0 / blhbi, 15, len(fhr))
    acc, dec, falseacc, falsedec = simpleaddetection(fhr, baseline)
    return baseline, acc, dec, falseacc, falsedec


def _window(hbi, i, n):
    """Window used for 32-sample block ``i`` (1-based): returns (bltmp slice for block)."""
    deb = max(1 - (i - 1) * 32, -495)
    fin = min(528, n - (i - 1) * 32)
    lo = (i - 1) * 32 + deb  # 1-based
    hi = (i - 1) * 32 + fin
    d = min(32, n - (i - 1) * 32)
    return deb, lo, hi, d


def _baselineloop(hbi):
    n = len(hbi)
    far = np.zeros(int(np.ceil(n / 32)))
    if n < 1024:
        return _baselinewindow(hbi, (-60, 60))
    bl = hbi.copy()
    for i in range(1, int(np.ceil((n - 32) / 32)) + 1):
        deb, lo, hi, d = _window(hbi, i, n)
        tmp = _baselinewindow(hbi[lo - 1 : hi], (-60, 60))
        blk = tmp[1 - deb : 1 - deb + d]
        bl[(i - 1) * 32 : (i - 1) * 32 + d] = blk
        diff = hbi[(i - 1) * 32 : (i - 1) * 32 + d] - blk
        # The original reads ``all(x)<0`` / ``all(x)>0`` (not ``all(x<0)``):
        # the first is never true, the second is true when no difference is 0.
        if np.all(diff != 0):
            far[i - 1] = -1
        for margin, sign in (((-60, 120), 1), ((-120, 60), -1)):
            if i >= 5 and np.all(far[i - 5 : i] * sign > 0):
                for j in range(i - 4, i + 1):
                    deb, lo, hi, d = _window(hbi, j, n)
                    tmp = _baselinewindow(hbi[lo - 1 : hi], margin)
                    bl[(j - 1) * 32 : (j - 1) * 32 + d] = tmp[1 - deb : 1 - deb + d]
    return bl


def _baselinewindow(hbi, margin):
    p = _baselineglobal(hbi)
    h = np.clip(hbi, p + margin[0], p + margin[1])
    return butterfilt(h, 16, 0, 0.1, 4, True)


def _baselineglobal(hbi):
    v = mround(hbi)
    v = v[~np.isnan(v)].astype(np.int64)
    hist = np.bincount(v - 1, minlength=2000).astype(float)[:2000] if v.size else np.zeros(2000)
    hist = np.convolve([0.25, 0.5, 0.25], hist)[1:-1]
    hist /= hist.sum()
    cs = np.cumsum(hist)
    mod = int(np.argmax(hist)) + 1
    c = hist[5:-1]
    peak = (c > hist[6:]) & (c > hist[4:-2]) & (c > hist[3:-3]) & (c > hist[2:-4]) & (c > hist[1:-5]) & (c > hist[:-6])
    peak = np.concatenate([np.zeros(5, bool), peak, [False]])
    k = np.flatnonzero((cs <= 0.875) & peak & ((np.abs(np.arange(1, 2001) - mod) < 30) | (hist > 0.05)))
    return int(k[-1]) + 1 if k.size else mod
