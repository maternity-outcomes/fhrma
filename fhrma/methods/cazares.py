"""Method C (``aamcazares.m``).

Cazares S. Automated Identification of Abnormal Patterns in the Intrapartum
Cardiotocogram. PhD thesis, Oxford University, 2002.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from ..preprocessing import avgsubsamp, avgwin, resamp
from .simple import simpleaddetection


def aamcazares(fhr, simpleacc=False):
    """Cazares baseline (open-close-smooth) with its own A/D detection.

    With ``simpleacc=True`` the standard simple A/D detection is used instead.
    Returns ``(baseline, acc, dec, falseacc, falsedec)``.
    """
    fhr = np.asarray(fhr, dtype=float)
    ssfhr = avgsubsamp(fhr, 15)
    baseline = avgwin(_close(_open(ssfhr, 19), 137), 65)
    falseacc = np.zeros((3, 0))
    falsedec = np.zeros((3, 0))
    dec = _deceleration(ssfhr, baseline) * 15 / 4
    acc = _deceleration(240 - ssfhr, 240 - baseline) * 15 / 4
    baseline = resamp(baseline, 15, len(fhr))
    if simpleacc:
        acc, dec, _, _ = simpleaddetection(fhr, baseline)
    return baseline, acc, dec, falseacc, falsedec


def _erode(s, w):
    return minimum_filter1d(s, 2 * w + 1, mode="nearest")


def _dilate(s, w):
    return maximum_filter1d(s, 2 * w + 1, mode="nearest")


def _open(s, w):
    return _dilate(_erode(s, w), w)


def _close(s, w):
    return _erode(_dilate(s, w), w)


def _deceleration(fhr, baseline):
    vfhr = _open(fhr - baseline, 19)
    dv = np.diff(vfhr) * 16  # bpm/min
    winsize, step = 27 * 16, 16
    n = len(dv)
    th5 = np.zeros(n)
    th95 = np.zeros(n)
    in_start = list(range(1, n - winsize + 1, step)) + [n - winsize + 1]  # 1-based
    in_end = [s + winsize - 1 for s in in_start]
    out_start = [1] + [s + (winsize - step) // 2 for s in in_start[1:]]
    out_end = [s + (winsize + step) // 2 - 1 for s in in_start[:-1]] + [n]
    for i in range(len(in_start)):
        s = np.sort(dv[in_start[i] - 1 : in_end[i]])
        th5[out_start[i] - 1 : out_end[i]] = s[21]
        th95[out_start[i] - 1 : out_end[i]] = s[409]

    starts = np.flatnonzero((dv[1:] < th5[1:]) & (dv[:-1] >= th5[1:])) + 2  # 1-based
    ends = np.flatnonzero((dv[1:] > th95[1:]) & (dv[:-1] <= th95[1:])) + 2

    out = []
    i = 1
    while i <= len(starts):
        start = starts[i - 1]
        nxt = np.flatnonzero(ends > start)
        if nxt.size:
            first_end = nxt[0]
            k = np.flatnonzero(starts > ends[first_end])
            if k.size == 0:
                i = len(starts) + 1
                e = len(ends)
            else:
                i = int(k[0]) + 1
                e = int(np.flatnonzero(ends < starts[i - 1])[-1]) + 1
            end = ends[e - 1]
            mn = int(np.argmin(fhr[start - 1 : end])) + start
            out.append((start, end, mn))
        else:
            i = len(starts) + 1
    dec = np.array(out, dtype=float).T.reshape(3, -1)
    if dec.shape[1]:
        C = np.cumsum(baseline - fhr) / 16
        areas = C[dec[1].astype(int) - 1] - C[dec[0].astype(int) - 1]
        dec = dec[:, areas >= 6]
    return dec
