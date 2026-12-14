"""Re-implementations of MATLAB built-ins whose exact behaviour the FHRMA
algorithms depend on.

The FHRMA toolbox was written against MATLAB and the Signal Processing
Toolbox. Several of those built-ins behave differently from their closest
NumPy/SciPy counterparts (rounding of halves, filter padding, the FIR design
used by ``interp``, ...). Reproducing them here keeps the Python port's
outputs as close as possible to the published MATLAB results.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline


def mround(x):
    """MATLAB ``round``: halves are rounded away from zero."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def iround(x):
    """MATLAB ``round`` returning ``int`` (scalar) or an int array."""
    r = mround(x)
    if np.ndim(r) == 0:
        return int(r)
    return r.astype(np.int64)


def filtfilt(b, a, x):
    """MATLAB ``filtfilt`` (odd reflection over ``3*(nfilt-1)`` samples)."""
    b = np.atleast_1d(np.asarray(b, dtype=float))
    a = np.atleast_1d(np.asarray(a, dtype=float))
    nfilt = max(len(a), len(b))
    return signal.filtfilt(b, a, x, axis=-1, padtype="odd", padlen=3 * (nfilt - 1))


def butterfilt(data, srate, f1, f2, order=6, zero_phase=True):
    """Butterworth filtering as done by the toolbox's ``butterfilt.m``.

    ``f1 == 0``: low pass at ``f2``; ``f2 == 0``: high pass at ``f1``;
    ``f1 < f2``: band pass; ``f1 > f2``: band stop.
    """
    data = np.asarray(data, dtype=float)
    if f1 > 0 and f2 == 0:
        b, a = signal.butter(order, 2 * f1 / srate, "high")
    elif f1 == 0 and f2 > 0:
        b, a = signal.butter(order, 2 * f2 / srate, "low")
    elif f1 > 0 and f2 > 0 and f2 < f1:
        b, a = signal.butter(order, [2 * f2 / srate, 2 * f1 / srate], "bandstop")
    elif f1 > 0 and f2 > 0 and f2 > f1:
        b, a = signal.butter(order, [2 * f1 / srate, 2 * f2 / srate], "bandpass")
    else:
        raise ValueError("invalid cut-off frequencies")
    if zero_phase:
        return filtfilt(b, a, data)
    return signal.lfilter(b, a, data, axis=-1)


def _interp_filter(r, l, alpha):
    """FIR filter designed by MATLAB ``interp`` (Oetken, Parks & Schuessler).

    The filter has ``2*l*r+1`` taps and passes exactly through the original
    samples.
    """
    eps = np.finfo(float).eps
    s1 = np.abs(np.subtract.outer(np.arange(l), np.arange(l))).astype(float) + eps
    def hankel1(col):  # MATLAB hankel(c): zeros below the anti-diagonal
        n = len(col)
        return np.array([[col[i + j] if i + j < n else 0.0 for j in range(n)] for i in range(n)])

    s2 = hankel1(np.arange(2 * l - 1, l - 1, -1, dtype=float))
    s2p = hankel1(np.concatenate([np.arange(1, l, dtype=float), [0.0]]))
    s2 = s2 + eps + s2p[::-1, ::-1]
    s1 = np.sin(alpha * np.pi * s1) / (alpha * np.pi * s1)
    s2 = np.sin(alpha * np.pi * s2) / (alpha * np.pi * s2)
    ap = s1 + s2
    am = s1 - s2
    U = np.linalg.cholesky(ap).T  # MATLAB chol returns the upper factor
    Ui = np.linalg.inv(U)
    ap = Ui @ Ui.T
    U = np.linalg.cholesky(am).T
    Ui = np.linalg.inv(U)
    am = Ui @ Ui.T
    d = np.zeros((2 * l, l))
    d[0::2, :] = ap + am
    d[1::2, :] = ap - am
    x = np.arange(r) / r
    y = np.zeros(2 * l)
    y[0::2] = np.arange(l, 0, -1)
    y[1::2] = np.arange(l - 1, -1, -1)
    X = np.ones(2 * l)
    X[0::2] = -1
    XX = eps + np.outer(y, np.ones(r)) + np.outer(X, x)
    h = 0.5 * d.T @ (np.sin(np.pi * alpha * XX) / (alpha * np.pi * XX))
    b = np.zeros(2 * l * r + 1)
    b[: l * r] = h.ravel(order="C")
    b[l * r] = 1
    b[l * r :] = b[l * r :: -1]
    return b


def interp(x, r, l=4, alpha=0.5):
    """MATLAB ``interp``: increase the sample rate by integer factor ``r``."""
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    if n < 2 * l + 1:
        raise ValueError("interp: signal too short")
    b = _interp_filter(r, l, alpha)
    lr = l * r

    od = np.zeros(2 * lr)
    od[::r] = 2 * x[0] - x[1 : 2 * l + 1][::-1]
    zi0 = np.zeros(len(b) - 1)
    _, zi = signal.lfilter(b, 1.0, od, zi=zi0)

    out = np.zeros(r * n)
    out[::r] = x
    out, zf = signal.lfilter(b, 1.0, out, zi=zi)
    out[: (n - l) * r] = out[lr : n * r].copy()

    od = np.zeros(2 * lr)
    od[::r] = 2 * x[-1] - x[n - 2 * l - 1 : n - 1][::-1]
    od, _ = signal.lfilter(b, 1.0, od, zi=zf)
    out[n * r - lr :] = od[:lr]
    return out


def _filtmag_db(b, a, f):
    top = np.exp(-1j * np.arange(len(b)) * np.pi * f) @ b
    bot = np.exp(-1j * np.arange(len(a)) * np.pi * f) @ a
    return 20 * np.log10(np.abs(top / bot))


def decimate(x, r):
    """MATLAB ``decimate`` with the default order-8 Chebyshev I IIR filter."""
    x = np.asarray(x, dtype=float).ravel()
    if r == 1:
        return x.copy()
    nfilt = 8
    rip = 0.05
    b, a = signal.cheby1(nfilt, rip, 0.8 / r)
    while np.all(b == 0) or abs(_filtmag_db(b, a, 0.8 / r) + rip) > 1e-6:
        nfilt -= 1
        if nfilt == 0:
            break
        b, a = signal.cheby1(nfilt, rip, 0.8 / r)
    nd = len(x)
    nout = int(np.ceil(nd / r))
    y = filtfilt(b, a, x)
    nbeg = r - (r * nout - nd)  # 1-based
    return y[nbeg - 1 :: r]


def spline(x, y, xx):
    """MATLAB ``spline`` (not-a-knot end conditions) evaluated at ``xx``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 2:  # straight line, extrapolated
        return y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (np.asarray(xx, dtype=float) - x[0])
    return CubicSpline(x, y, bc_type="not-a-knot", extrapolate=True)(xx)


def hann(n):
    """MATLAB ``hann(n)`` (symmetric, zero end points)."""
    return signal.windows.hann(n, sym=True)


def std(x):
    """MATLAB ``std`` (normalised by N-1)."""
    x = np.asarray(x, dtype=float)
    if x.size <= 1:
        return 0.0
    return float(np.std(x, ddof=1))


def linspace(a, b, n):
    """MATLAB ``linspace`` (returns ``b`` when ``n == 1``)."""
    n = int(n)
    if n <= 0:
        return np.zeros(0)
    if n == 1:
        return np.array([float(b)])
    return np.linspace(a, b, n)


def find_first(mask):
    """1-based index of the first true element or ``None`` (``find(m,1)``)."""
    idx = np.flatnonzero(mask)
    return int(idx[0]) + 1 if idx.size else None


def find_last(mask):
    """1-based index of the last true element or ``None`` (``find(m,1,'last')``)."""
    idx = np.flatnonzero(mask)
    return int(idx[-1]) + 1 if idx.size else None


def setgrow(arr, idx1, value):
    """Assign ``arr(idx1) = value`` with MATLAB auto-growth (1-based index).

    ``arr`` is a Python list; missing elements are filled with zeros.
    """
    while len(arr) < idx1:
        arr.append(0.0)
    arr[idx1 - 1] = value
