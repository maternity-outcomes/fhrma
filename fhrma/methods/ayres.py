"""Method A (``aamayres.m``), re-coded from SisPorto 2.0.

Ayres-de Campos D. et al. SisPorto 2.0: a program for automated analysis of
cardiotocograms. J Matern Fetal Med 2000;9:311-318.
"""

from __future__ import annotations

import numpy as np

from .._matlab import mround
from ..preprocessing import avgwin
from .simple import simpleaddetection


def aamayres(fhr):
    """Ayres baseline with the standard simple A/D detection.

    Returns ``(baseline, acc, dec, falseacc, falsedec)``.
    """
    fhr = np.asarray(fhr, dtype=float)
    winsize, winstep, srate = 10, 5, 240
    L = len(fhr)
    baseline = np.zeros(L)
    baseline[: (winsize + winstep) * srate // 2] = _baselinegraph(fhr[: winsize * srate])
    nwin = int(np.ceil((L / srate - winsize) / winstep))
    for i in range(1, nwin + 1):
        seg = fhr[(i - 1) * winstep * srate : (winsize + (i - 1) * winstep) * srate]
        start = (i - 1) * winstep * srate + (winsize - winstep) * srate // 2
        baseline[start : start + winstep * srate] = _baselinegraph(seg)
    baseline[L - (winsize + winstep) * srate // 2 :] = _baselinegraph(fhr[L - winsize * srate :])
    acc, dec, falseacc, falsedec = simpleaddetection(fhr, baseline)
    return baseline, acc, dec, falseacc, falsedec


def _baselinegraph(fhr):
    astv = np.sum(np.abs(np.diff(fhr)) <= 1) / (len(fhr) - 1)
    h, f = _histog(avgwin(fhr, 5))
    BL = f[0]
    if BL >= 110:
        if BL > 152:
            for i in range(1, len(f)):
                if f[i] < BL and f[i] > 110 and h[i] > 1.6 * astv * h[0]:
                    BL = f[i]
        else:
            if astv < 0.2:
                F = 4
            elif astv < 0.3:
                F = 2
            elif astv < 0.4:
                F = 1
            elif astv < 0.6:
                F = 0.5
            else:
                F = 1
            for i in range(1, len(f)):
                if f[i] < BL and f[i] > 110 and h[i] > F * astv * h[0]:
                    BL = f[i]
    else:
        for i in range(1, len(f)):
            if f[i] > 110 and h[i] > (1 - astv) / 3 * h[0]:
                return f[i]
        for i in range(len(f)):
            if f[i] < BL and h[i] > astv * h[0]:
                BL = f[i]
    return BL


def _histog(fhr):
    v = mround(fhr).astype(np.int64)
    histo = np.bincount(v - 1, minlength=240).astype(float)  # bins 1..240 (bpm)
    histo /= histo.sum()
    order = np.argsort(-histo, kind="stable")
    h = histo[order][:50]
    f = (order + 1)[:50]
    keep = h >= 0.05
    if not keep.any():
        k = int(np.argmax(histo))
        return np.array([histo[k]]), np.array([k + 1])
    return h[keep], f[keep]
