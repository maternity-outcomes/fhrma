"""Method L (``aamlu.m``): empirical mode decomposition baseline.

Lu Y, Wei S. Nonlinear baseline estimation of FHR signal using empirical
mode decomposition. ICSP 2012:1645-1649.
"""

from __future__ import annotations

import numpy as np

from .._matlab import spline, std
from ..preprocessing import avgsubsamp, avgwin, resamp
from .simple import simpleaddetection


def aamlu(fhr0):
    """Lu baseline with the standard simple A/D detection.

    Returns ``(baseline, acc, dec, falseacc, falsedec)``.
    """
    fhr0 = np.asarray(fhr0, dtype=float)
    l = len(fhr0)
    fhr = avgsubsamp(fhr0, 4)
    d = fhr.copy()
    r = [fhr.copy()]
    c = []
    for j in range(1, 9):
        SD = 1.0
        while SD > 0.1:
            eu, el = _enveloppe(d)
            m = (eu + el) / 2
            dprev = d
            d = d - m
            SD = np.sum((dprev - d) ** 2) / np.sum(dprev**2)
        c.append(d)
        r.append(r[j - 1] - d)
        # NB: with a single IMF MATLAB's sum(c) sums the whole row vector
        # (a scalar); this quirk is kept for fidelity.
        d = fhr - (c[0].sum() if j == 1 else np.sum(c, axis=0))
    baseline = np.sum(c[2:], axis=0) + r[8]
    baseline = _exclude(baseline, fhr, 4)
    baseline = resamp(baseline, 4, l)
    acc, dec, falseacc, falsedec = simpleaddetection(fhr0, baseline)
    return baseline, acc, dec, falseacc, falsedec


def _extrema(x):
    up = np.flatnonzero((x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:])) + 1
    lo = np.flatnonzero((x[1:-1] <= x[:-2]) & (x[1:-1] < x[2:])) + 1
    return up, lo


def _enveloppe(x):
    n = len(x)
    up, lo = _extrema(x)
    up = np.concatenate([[0], up, [n - 1]])
    lo = np.concatenate([[0], lo, [n - 1]])
    t = np.arange(n)
    return spline(up, x[up], t), spline(lo, x[lo], t)


def _exclude(x, fhr, factor):
    n = len(x)
    up, lo = _extrema(x)
    points = np.sort(np.concatenate([[1], up + 1, lo + 1, [n]]))  # 1-based
    D = np.abs(x[points[1:] - 1] - x[points[:-1] - 1])
    dlim = D.mean() + 0.5 * std(D)
    tp = D < dlim
    tp = np.concatenate([[True], tp]) & np.concatenate([tp, [True]])
    CP = []
    step = 2 * 240 // factor
    span = 20 * 240 // factor
    winstarts = np.arange(0, n - span + 1, step)
    wi0 = winstarts + 9 * 240 // factor
    wi1 = winstarts + 11 * 240 // factor
    wi0[0] = 0
    wi1[-1] = n
    for i, ws in enumerate(winstarts):
        p = points[tp & (points > ws) & (points <= ws + span)]
        me = x[p - 1].mean()
        st = std(x[p - 1])
        pint = points[tp & (points > wi0[i]) & (points <= wi1[i])]
        CP.extend(pint[np.abs(x[pint - 1] - me) < st].tolist())
    CP = np.array(CP, dtype=np.int64)
    baseline = _linearinterpolation(CP, x[CP - 1], n)
    return avgwin(baseline, 240 // factor)


def _linearinterpolation(x, y, n):
    """Lu's own variant: constant extrapolation, 1-based sample positions."""
    yy = np.zeros(n)
    yy[: x[0]] = y[0]
    for i in range(len(x) - 1):
        yy[x[i] - 1 : x[i + 1]] = np.linspace(y[i], y[i + 1], x[i + 1] - x[i] + 1)
    yy[x[-1] - 1 :] = y[-1]
    return yy
