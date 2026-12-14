"""Weighted Median Filter Baseline (WMFB) method (``aamwmfb.m``).

Boudet S. et al. Fetal heart rate baseline computation with a weighted
median filter. Computers in Biology and Medicine 2019;114:103468.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .._matlab import butterfilt, decimate, interp, iround
from ..preprocessing import startendlist, validaccident

_Q = np.array([-2.4744, 0.0266, 0.0413, 0.0105, 0.0036])


def aamwmfb(fhri):
    """WMFB baseline and acceleration/deceleration detection.

    Parameters
    ----------
    fhri : FHR sampled at 4 Hz with no signal loss (interpolated).

    Returns
    -------
    baseline : baseline at 4 Hz
    accelerations, decelerations : ``3 x n`` tables ``[start; end; peak]`` (s)
    false_acc, false_dec : candidates rejected by the duration/amplitude test
    """
    fhri = np.asarray(fhri, dtype=float)
    fhr1 = butterfilt(fhri, 240, 0, 1, 1)
    fhr2 = butterfilt(fhri, 240, 0, 2, 1)
    fhr4 = butterfilt(fhri, 240, 0, 4, 1)
    fhr8 = butterfilt(fhri, 240, 0, 8, 1)
    fhr16 = butterfilt(fhri, 240, 0, 16, 1)

    fcut = [0, 1, 3, 7]
    deriv = []
    for j in range(3):
        f = butterfilt(fhri, 240, fcut[j], fcut[j + 1], 1)
        deriv.append(np.concatenate([[0.0], np.diff(f)]) * 240)
    t = np.column_stack(
        [
            np.abs(deriv[0]),
            _enveloppe(deriv[0], 240, 0, 2 * fcut[1]),
            _enveloppe(deriv[1], 240, 0, 2 * fcut[2]),
            _enveloppe(deriv[2], 240, 0, 2 * fcut[3]),
        ]
    )
    P = 1 - expit(_Q[0] + t @ _Q[1:])

    distancecoef = np.concatenate([np.linspace(0, 1, 200), [1.0], np.linspace(1, 0, 200)])
    bl1, mp1 = _medgliss(fhr2, distancecoef, P, 24)
    P2 = P * expit(3.21 - 0.19 * np.abs(fhr1 - bl1))
    bl2, _ = _medgliss(fhr2, distancecoef**2, P2, 24, bl1, mp1, 0.1)
    P3 = P * expit(2.5 - 0.19 * np.abs(fhr4 - bl2))
    bl3, _ = _medgliss(fhr4, distancecoef**4, P3, 24, bl2, mp1, 0.1)
    P4 = P * expit(2 - 0.19 * np.abs(fhr8 - bl3))
    bl4, _ = _medgliss(fhr8, distancecoef**8, P4, 24, bl3, mp1, 0.1)
    P5 = P * expit(1.5 - 0.19 * np.abs(fhr16 - bl4))
    bl5, _ = _medgliss(fhr16, distancecoef**16, P5, 24, bl4, mp1, 0.1)
    P6 = P * expit(1 - 0.19 * np.abs(fhr16 - bl5))
    bl6, _ = _medgliss(fhr16, distancecoef**16, P6, 24, bl5, mp1, 0.1)
    baseline = bl6

    acc = _accidentcandidat(fhr1, baseline, 5)
    acc = _adjustduration(acc, fhri - baseline) / 4
    acc, false_acc = validaccident(acc, fhri - baseline, 15, 15)
    dec = _accidentcandidat(baseline, fhr1, 5)
    dec = _adjustduration(dec, baseline - fhri) / 4
    dec, false_dec = validaccident(dec, baseline - fhri, 15, 15)
    return baseline, acc, dec, false_acc, false_dec


def _adjustduration(sel, s):
    """Trim each candidate to where ``s`` stays positive; split off long tails."""
    cols = [list(map(int, sel[:, i])) for i in range(sel.shape[1])]
    i = 0
    while i < len(cols):
        start, end, peak = cols[i]
        seg = s[peak - 1 : end] < 0
        k = int(np.argmax(seg)) + 1 if seg.any() else len(seg) + 1
        newend = peak - 1 + k
        if end - newend >= 15 * 4:
            part = s[newend : end]
            imax = int(np.argmax(part)) + 1
            if part[imax - 1] > 0:
                cols.append([newend + 1, end, newend + imax])
        cols[i][1] = newend - 1

        seg = s[start - 1 : peak] < 0
        k = int(np.flatnonzero(seg)[-1]) + 2 if seg.any() else 1
        newdeb = start - 1 + k
        if newdeb - start >= 15 * 4:
            part = s[start - 1 : newdeb - 1]
            imax = int(np.argmax(part)) + 1
            if part[imax - 1] > 0:
                cols.append([start, newdeb - 1, start + imax - 1])
        cols[i][0] = newdeb
        i += 1
    return np.array(cols, dtype=float).T.reshape(3, -1)


def _accidentcandidat(s1, s2, seuil):
    se = startendlist(s1 - s2 > seuil)
    out = np.zeros((3, se.shape[1]), dtype=np.int64)
    out[:2] = se
    d = s1 - s2
    for i in range(se.shape[1]):
        out[2, i] = se[0, i] + int(np.argmax(d[se[0, i] - 1 : se[1, i]]))
    return out


def _medgliss(X, win, coef, decim, X2=None, p2=None, c=None):
    """Weighted sliding median on a decimated signal, then re-interpolated."""
    Xd = butterfilt(X, 240, 0, 240 / 2.2 / decim, 8, 1)[::decim]
    if X2 is not None:
        X2d = np.asarray(X2)[::decim]
    coefd = decimate(coef, decim)
    coefd = coefd * (coefd > 0)
    win = np.asarray(win, dtype=float)
    midwin = (len(win) - 1) // 2
    n = len(Xd)
    Yd = np.zeros(n)
    mp = np.zeros(n)
    mintol = np.zeros(n)
    maxtol = np.full(n, 255.0)
    step = iround(240 / 2 / decim)
    span = iround(10 * 240 / decim)
    for i in range(0, n - span, step):  # MATLAB i=1:step:n-span (1-based)
        tw = slice(i, i + span + 1)
        mi = Xd[tw].min()
        ma = Xd[tw].max()
        seg = mintol[tw]
        seg[seg <= mi] = mi
        seg = maxtol[tw]
        seg[seg <= ma] = ma

    for i in range(1, n + 1):  # 1-based like the original
        if i - 1 < midwin:
            mwm = i - 1
            mwp = min(max(mwm, (midwin - mwm) // 2), n - i)
        elif n - i < midwin:
            mwp = n - i
            mwm = min(max(mwp, (midwin - mwp) // 2), i - 1)
        else:
            mwm = mwp = midwin
        pts = slice(i - mwm - 1, i + mwp)
        Xp = Xd[pts]
        w = win[midwin - mwm : midwin + mwp + 1]
        cw = coefd[pts] * w * ((Xp >= mintol[i - 1]) & (Xp <= maxtol[i - 1]))
        s = cw.sum()
        scoef = w.sum()
        if X2 is not None:
            # NB: p2 is indexed with the decimated index, as in the original.
            Xp = np.append(Xp, X2d[i - 1])
            cw = np.append(cw, max(0.0, c * p2[i - 1] * scoef - s))
            s = cw.sum()
        order = np.argsort(Xp, kind="stable")
        cs = np.cumsum(cw[order])
        Yd[i - 1] = Xp[order][int(np.argmax(cs >= s / 2))]
        mp[i - 1] = s / scoef
    L = len(X)
    Y = interp(Yd, decim)[:L]
    mp = interp(mp, decim)[:L]
    return Y, mp


def _enveloppe(x, srate, f0, f1):
    """Amplitude envelope of the band ``[f0, f1]`` of ``x`` (via FFT)."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    fftx = np.fft.fft(x)
    siglen = N / srate
    first = iround(f0 * siglen + 1)
    last = iround(f1 * siglen + 1)
    K = last - first + 1
    if (last - first) % 2 == 1:
        m, p = (K - 4) // 2, (K + 2) // 2
    else:
        m, p = (K - 3) // 2, (K + 1) // 2
    idx = np.concatenate([np.arange(N - 1 - m, N), np.arange(0, p)])
    ffty = np.zeros(N, dtype=complex)
    ffty[idx] = fftx[first - 1 : last]
    return 2 * np.abs(np.fft.ifft(ffty))
