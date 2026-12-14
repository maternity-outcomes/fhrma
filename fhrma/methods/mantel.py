"""Method MT (``aammantel.m``).

Mantel R. et al. Computer analysis of antepartum fetal heart rate:
1. Baseline determination. Int J Biomed Comput 1990;25:261-272.
"""

from __future__ import annotations

import numpy as np

from .._matlab import mround
from ..preprocessing import avgsubsamp, interpolFHR, resamp
from .simple import simpleaddetection


def aammantel(fhr, fhr0, simpleacc=False):
    """Mantel baseline with its own A/D detection.

    ``fhr`` is the interpolated FHR, ``fhr0`` the raw FHR with 0 on missing
    signal. With ``simpleacc=True`` the standard simple A/D detection is used.
    Returns ``(baseline, acc, dec)``.
    """
    fhr = np.asarray(fhr, dtype=float)
    fhr0 = np.asarray(fhr0, dtype=float)
    hbi = avgsubsamp(mround(60000.0 / fhr), 10)
    support = _baselineloop(hbi)
    bl = _filterpass(hbi, support)
    for U in (20, 15, 10, 5):
        bl = _trimRR(hbi, bl, U, 20)
        bl = _filterpass(bl, support)
    baselinefhr = 60000.0 / bl

    n = len(baselinefhr)
    w = fhr0[: n * 10].reshape(n, 10)
    cnt = (w > 0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fhr0s = np.where(w > 0, w, 0).sum(axis=1) / cnt
    fhr0s[cnt == 0] = np.nan
    f00 = np.nan_to_num(fhr0s, nan=0.0)
    fhrs = interpolFHR(f00)
    acc = _mantel_accident(fhrs - baselinefhr, np.isnan(fhr0s))
    dec = _mantel_accident(baselinefhr - fhrs, np.isnan(fhr0s))
    baseline = resamp(baselinefhr, 10, len(fhr))
    if simpleacc:
        acc, dec, _, _ = simpleaddetection(fhr, baseline)
    return baseline, acc, dec


def _mantel_accident(s, signan):
    n = len(s)
    starts = list(np.flatnonzero((s[:-1] < 5) & (s[1:] >= 5)) + 2)  # 1-based
    ends = [0] * len(starts)
    valid = []
    for i, st in enumerate(starts):
        k = np.flatnonzero((s[st - 1 : -1] >= 5) & (s[st:] < 5))
        ends[i] = st + int(k[0]) if k.size else n
        valid.append(ends[i] - st >= 5 and np.any(s[st - 1 : ends[i]] > 10))
    valids = [i for i, v in enumerate(valid) if v]  # 0-based indices into starts

    # Try to enlarge accidents by merging close neighbours
    for vi, j in enumerate(valids):
        d = 0 if vi == 0 else valids[vi - 1] + 1
        f = len(starts) - 1 if vi == len(valids) - 1 else valids[vi + 1] - 1
        D = F = j
        for k in range(j - 1, d - 1, -1):
            if starts[k + 1] - ends[k] <= 5 and D == k + 1 and np.all(s[ends[k] - 1 : starts[k + 1]] > 0):
                D = k
        for k in range(j + 1, f + 1):
            if starts[k] - ends[k - 1] <= 5 and F == k - 1 and np.all(s[ends[k - 1] - 1 : starts[k]] > 0):
                F = k
        starts[j] = starts[D]
        ends[j] = ends[F]
        for k in list(range(D, j)) + list(range(j + 1, F + 1)):
            starts[k] = -10
            ends[k] = -10

    # Phase II: cut accidents on long signal losses
    acc = []
    for j in valids:
        st, en = starts[j], ends[j]
        k = np.flatnonzero(~signan[st - 1 :])
        if k.size == 0:
            continue
        st = st + int(k[0])
        back = ~signan[en - 1 :: -1]
        if not back.any():
            continue
        en = en - int(np.argmax(back))
        avgthre = max(1.00001, float(np.max(s[st - 1 : en] / 5)))
        a = signan[st - 1 : en - 1]
        b = signan[st:en]
        lost_start = st + np.flatnonzero(~a & b) + 1
        lost_end = st + np.flatnonzero(a & ~b)
        ncuts = np.flatnonzero(lost_end - lost_start + 1 >= avgthre)
        for c in range(len(ncuts) + 1):
            D = st if c == 0 else lost_end[ncuts[c - 1]] + 1
            F = en if c == len(ncuts) else lost_start[ncuts[c]] - 1
            acc.append((D, F))
    out = [(D, F) for D, F in acc if F - D >= 5 and np.any(s[D - 1 : F] > 10)]
    return np.array(out, dtype=float).T.reshape(2, -1) * 2.5


def _baselineloop(hbi):
    n = len(hbi)
    support = np.zeros(n)
    W = 1536  # 64 min windows of 24 samples/min
    if n < W:
        support[:] = _baselevelreference(hbi)
    else:
        for i in list(range(0, n - W, W)) + [n - W]:
            support[i : i + W] = _baselevelreference(hbi[i : i + W])
    return support


def _peakmask(h):
    c = h[5:-1]
    m = (c > h[6:]) & (c > h[4:-2]) & (c > h[3:-3]) & (c > h[2:-4]) & (c > h[1:-5]) & (c > h[:-6])
    return np.concatenate([np.zeros(5, bool), m, [False]])


def _baselevelreference(hbi):
    v = mround(hbi)
    v = v[~np.isnan(v)].astype(np.int64)
    v = v[(v > 300) & (v <= 600)]
    hist = np.bincount(v - 301, minlength=300).astype(float)
    hist /= hist.sum()
    cs = np.cumsum(hist)
    k = np.flatnonzero((cs <= 0.875) & _peakmask(hist))
    if k.size:
        return int(k[-1]) + 1 + 300
    # NB: the original omits the +300 offset in this fallback.
    return int(np.argmax(hist)) + 1


def _filterpass(B, P):
    B = np.array(B, dtype=float)
    n = len(B)
    B0 = P[0]
    for i in range(n - 1, -1, -1):
        if abs(B[i] - P[i]) <= 60:
            B0 = 0.95 * B0 + 0.05 * B[i]
    B[0] = 0.95 * B0 + 0.05 * B[0] if abs(B[0] - P[0]) <= 60 else B0
    for i in range(1, n):
        B[i] = 0.95 * B[i - 1] + 0.05 * B[i] if abs(B[i] - P[i]) <= 60 else B[i - 1]
    for i in range(n - 2, -1, -1):
        B[i] = 0.95 * B[i + 1] + 0.05 * B[i]
    return B


def _trimRR(A, B, U, L):
    n = len(A)
    keep = np.ones(n, dtype=bool)
    A = 60000.0 / np.asarray(A, dtype=float)
    B = 60000.0 / np.asarray(B, dtype=float)
    i = 1
    while i is not None and i < n:
        if A[i - 1] > B[i - 1] + U:
            below = np.flatnonzero(A[: i - 1] < B[: i - 1])
            d = int(below[-1]) + 2 if below.size else 1
            k = np.flatnonzero(A[d - 1 :] < B[d - 1 :])
            if k.size == 0:
                break
            f = int(k[0]) + d - 1
            keep[d - 1 : f] = False
            i = f + 1
        elif A[i - 1] < B[i - 1] - L:
            above = np.flatnonzero(A[: i - 1] > B[: i - 1])
            d = int(above[-1]) + 2 if above.size else 1
            k = np.flatnonzero(A[d - 1 :] > B[d - 1 :])
            if k.size == 0:
                break
            f = int(k[0]) + d - 1
            keep[d - 1 : f] = False
            i = f + 1
        else:
            i += 1
    B[keep] = A[keep]
    return 60000.0 / B
