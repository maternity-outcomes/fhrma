"""Method MG (``aammongelli.m``): the low frequency line.

Mongelli M. et al. Computerised estimation of the baseline fetal heart rate
in labour: the low frequency line. BJOG 1997;104(10):1128-1133.
"""

from __future__ import annotations

import numpy as np

from .._matlab import mround
from ..preprocessing import avgsubsamp, avgwin, resamp
from .simple import simpleaddetection


def aammongelli(fhr):
    """Mongelli baseline with the standard simple A/D detection.

    Returns ``(baseline, acc, dec, falseacc, falsedec)``.
    """
    fhr = np.asarray(fhr, dtype=float)
    s = avgsubsamp(fhr, 8)
    n = len(s)
    W, H = 6 * 30, 3 * 30
    arr = np.zeros(n, dtype=np.int64)  # 1: main array, -1: secondary array
    baseline = np.zeros(n)
    level = _mode(s[:W], 8)[0]
    baseline[:H] = level
    arr[:W] = -1
    arr[:W][np.abs(s[:W] - level) <= 8] = 1

    # running statistics replacing sum(Arrays) and mean(sFHR(Arrays==1))
    tot = int(arr.sum())
    n_main = int((arr == 1).sum())
    sum_main = float(s[arr == 1].sum())

    def set_arr(k, v):
        nonlocal tot, n_main, sum_main
        old = arr[k]
        if old == v:
            return
        tot += v - old
        if old == 1:
            n_main -= 1
            sum_main -= s[k]
        if v == 1:
            n_main += 1
            sum_main += s[k]
        arr[k] = v

    ws = 0
    for ws in range(1, n - W + 1):  # 1-based window start, as in MATLAB
        level = baseline[ws + H - 2]
        set_arr(ws + W - 1, 1 if abs(s[ws + W - 1] - level) <= 8 else -1)
        set_arr(ws - 1, 0)
        if tot < 0:
            win = s[ws : ws + W]
            y, ny = _mode(win, 8)
            if (ny >= H or ny >= 2 * n_main) and abs(y - level) > 8:
                arr[:] = 0
                arr[ws : ws + W] = np.where(np.abs(win - y) <= 8, 1, -1)
                tot = int(arr.sum())
                n_main = int((arr == 1).sum())
                sum_main = float(s[arr == 1].sum())
        baseline[ws + H - 1] = sum_main / n_main if n_main else np.nan
        if n_main and (ws % 500 == 0):
            # refresh the running sum to avoid floating point drift
            sum_main = float(s[arr == 1].sum())
    baseline[ws + H - 1 :] = baseline[ws + H - 1]
    baseline = avgwin(baseline, W)
    baseline = resamp(baseline, 8, len(fhr))
    acc, dec, falseacc, falsedec = simpleaddetection(fhr, baseline)
    return baseline, acc, dec, falseacc, falsedec


def _mode(points, n):
    """Most populated ``+-n`` bpm band: returns ``(value, count)``."""
    r = mround(points).astype(np.int64)
    idx = (r[:, None] + np.arange(-n, n + 1)[None, :]).ravel()
    density = np.bincount(idx - 1, minlength=250)
    y = int(np.argmax(density))
    return y + 1, int(density[y])
