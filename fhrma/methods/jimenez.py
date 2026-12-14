"""Method J (``aamjimenez.m``).

Jimenez L. et al. Computerized algorithm for baseline estimation of fetal
heart rate. Computers in Cardiology 2002:477-480.
"""

from __future__ import annotations

import numpy as np

from .._matlab import butterfilt, hann, spline
from ..preprocessing import avgsubsamp, resamp
from .simple import simpleaddetection


def aamjimenez(fhr, simpleacc=False):
    """Jimenez baseline with its own A/D detection.

    With ``simpleacc=True`` the standard simple A/D detection is used instead.
    Returns ``(baseline, acc, dec, accb, decb)``.
    """
    fhr0 = np.asarray(fhr, dtype=float)
    l = len(fhr0)
    fhr = avgsubsamp(fhr0, 2)
    srate = 2
    N = len(fhr)

    ext = np.concatenate([fhr[12::-1], fhr, fhr[: N - 14 : -1]])
    h = hann(27)
    sfhr = np.convolve(h / h.sum(), ext)[26 : len(ext) + 26 - 26]
    sfhr = sfhr[:N]
    dfhr = np.diff(sfhr) * srate
    bp = np.abs(dfhr) <= 1
    bp = np.append(bp, bp[-1])

    W = 5 * 60 * srate
    for wind in list(range(1, N - W + 1, W)) + [N - W + 1]:
        win = np.arange(wind - 1, wind - 1 + W)  # 0-based indices
        for i in _segment_starts(bp, win):
            d = _first_zero(bp, win, i)
            if d < 15 * srate:
                bp[win[i - 1 : i + d - 1]] = False
        sel = sfhr[win[bp[win]]]
        muwin = np.median(sel) if sel.size else np.nan
        for i in _segment_starts(bp, win):
            d = _first_zero(bp, win, i)
            seg = sfhr[win[i : i + d - 1]]
            museg = seg.mean() if seg.size else np.nan
            if abs(museg - muwin) > 10:
                bp[win[i - 1 : i + d - 1]] = False

    sfhr = sfhr.copy()
    sfhr[~bp] = 0
    sfhr = _interpol(sfhr)
    baseline = butterfilt(sfhr, 2, 0, 0.033, 3, True)
    acc, dec = _accidents(baseline, fhr)
    accb = np.zeros((2, 0))
    decb = np.zeros((2, 0))
    baseline = resamp(baseline, 2, l)
    if simpleacc:
        acc, dec, accb, decb = simpleaddetection(fhr0, baseline)
    return baseline, acc, dec, accb, decb


def _segment_starts(bp, win):
    """1-based positions (within ``win``) preceding each stable period, plus 1."""
    b = bp[win]
    k = np.flatnonzero(~b[:-1] & b[1:]) + 1
    return [1] + [int(x) for x in k]


def _first_zero(bp, win, i):
    """MATLAB ``find([bp(win(i+1:end)) 0]==0,1,'first')``."""
    seg = np.append(bp[win[i:]], False)
    return int(np.argmax(~seg)) + 1


def _interpol(B):
    B = np.asarray(B, dtype=float)
    A = B.copy()
    L = len(B)
    D = list(np.flatnonzero((B[:-1] > 0) & (B[1:] == 0)) + 1)  # 1-based
    F = list(np.flatnonzero((B[:-1] == 0) & (B[1:] > 0)) + 1)
    if not D and not F:
        return A
    if F and (not D or F[0] < D[0]):
        f = F[0]
        delta = (B[f] - B[f + 10]) / 10
        A[:f] = np.linspace(B[f] + f * delta, B[f] + delta, f)
        F = F[1:]
    if D and (not F or D[-1] > F[-1]):
        d = D[-1]
        delta = (B[d - 1] - B[d - 11]) / 10
        A[d:] = np.linspace(B[d - 1] + delta, B[d - 1] + (L - d) * delta, L - d)
        D = D[:-1]
    for d, f in zip(D, F):
        x = np.array([d - 10, d, f + 1, f + 10])
        y = B[x - 1]
        A[d:f] = spline(x, y, np.arange(d + 1, f + 1))
    return A


def _accidents(BL, fhr):
    diff = BL - fhr
    n = len(fhr)
    trans = np.flatnonzero(((diff[:-1] >= 0) & (diff[1:] < 0)) | ((diff[:-1] < 0) & (diff[1:] >= 0))) + 1
    tp = np.concatenate([[1], trans, [n]])
    acc, dec = [], []
    for i in range(len(tp) - 1):
        t = diff[tp[i] : tp[i + 1]]  # MATLAB tp(i)+1 : tp(i+1)
        if t.size == 0:
            continue
        if diff[tp[i]] >= 0:
            p = int(np.argmax(t)) + 1
            if len(t) >= 30 and p < 60 and t[p - 1] >= 15:
                dec.append(((tp[i] + 1) / 2, tp[i + 1] / 2))
        else:
            p = int(np.argmin(t)) + 1
            if len(t) >= 30 and p < 60 and t[p - 1] <= -15:
                acc.append(((tp[i] + 1) / 2, tp[i + 1] / 2))
    return np.array(acc, dtype=float).T.reshape(2, -1), np.array(dec, dtype=float).T.reshape(2, -1)
