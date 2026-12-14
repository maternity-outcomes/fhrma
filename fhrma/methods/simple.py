"""Trivial acceleration/deceleration detection (``simpleaddetection.m``).

Used by most baseline methods (the "*" / "std" variants).
"""

from __future__ import annotations

import numpy as np


def _detectaccident(sig, thre):
    sig = np.asarray(sig, dtype=float)
    L = len(sig)
    peaks = np.flatnonzero(sig > thre) + 1  # 1-based
    neg = np.flatnonzero(sig < 0) + 1  # 1-based
    out = []
    while peaks.size:
        p = peaks[0]
        k = np.searchsorted(neg, p, side="right")  # negatives <= p
        dacc = int(neg[k - 1]) if k > 0 else 1
        k = np.searchsorted(neg, dacc, side="right")  # negatives > dacc
        facc = int(neg[k]) if k < neg.size else L
        macc = int(np.argmax(sig[dacc - 1 : facc])) + dacc
        if facc - dacc > 15 * 4:
            out.append((dacc / 4, facc / 4, macc / 4))
        peaks = peaks[peaks > facc]
    return np.array(out, dtype=float).T.reshape(3, -1)


def _minusint(a, f):
    for i in range(a.shape[1]):
        n = np.flatnonzero((f[0, :] >= a[0, i]) & (f[1, :] <= a[1, i]))
        if n.size:
            f = np.delete(f, n[0], axis=1)
    return f


def simpleaddetection(fhr, baseline):
    """Detect accelerations / decelerations as >15 bpm excursions lasting >15 s.

    Returns ``(acc, dec, falseacc, falsedec)``: ``3 x n`` tables of
    ``[start; end; peak]`` in seconds. ``falseacc``/``falsedec`` are the
    5 bpm excursions that are not true accelerations/decelerations.
    """
    fhr = np.asarray(fhr, dtype=float)
    baseline = np.asarray(baseline, dtype=float)[: len(fhr)]
    acc = _detectaccident(fhr - baseline, 15)
    dec = _detectaccident(baseline - fhr, 15)
    falseacc = _minusint(acc, _detectaccident(fhr - baseline, 5))
    falsedec = _minusint(dec, _detectaccident(baseline - fhr, 5))
    return acc, dec, falseacc, falsedec
