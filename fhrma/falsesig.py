"""False signal (FS) detection with the FSDop, FSMHR and FSScalp models.

Ports of ``FalseSigDetectDopMHR.m`` and ``FalseSigDetectScalp.m``.

Boudet S. et al. Use of deep learning to detect the maternal heart rate and
false signals on fetal heart rate recordings. Biosensors 2022;12(9):691.

The models are bidirectional GRU networks trained with Keras; like the MATLAB
toolbox, inference is re-implemented here (NumPy only) from the weights
stored in ``models/FSDop.mat`` and ``models/FSScalp.mat``.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np
import scipy.io as sio

__all__ = ["FalseSigDetectDopMHR", "FalseSigDetectScalp", "removeholds"]


@lru_cache(maxsize=None)
def _load_model(name):
    with resources.as_file(resources.files("fhrma.models") / f"{name}.mat") as p:
        m = sio.loadmat(p)
    out = {}
    for k, v in m.items():
        if k.startswith("__"):
            continue
        out[k] = tuple(np.asarray(x, dtype=float) for x in v.ravel())
    return out


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _gru(I, W, U, B):
    """Keras GRU layer (``reset_after=True``) applied to a ``T x F x D`` tensor.

    ``D`` independent sequences (MATLAB's third dimension) are processed in
    parallel. Returns ``T x n x D``.
    """
    T, _, D = I.shape
    n = W.shape[1] // 3
    Wx = np.einsum("tfd,fg->tdg", I, W)  # T x D x 3n
    xz = Wx[:, :, :n] + B[0, :n] + B[1, :n]
    xr = Wx[:, :, n : 2 * n] + B[0, n : 2 * n] + B[1, n : 2 * n]
    xh = Wx[:, :, 2 * n :] + B[0, 2 * n :]
    bh = B[1, 2 * n :]
    Uz, Ur, Uh = U[:, :n], U[:, n : 2 * n], U[:, 2 * n :]
    O = np.empty((T, D, n))
    # first step: previous state is 0
    z = _sigmoid(xz[0])
    r = _sigmoid(xr[0])
    h = (1 - z) * np.tanh(xh[0] + bh * r)
    O[0] = h
    for t in range(1, T):
        z = _sigmoid(xz[t] + h @ Uz)
        r = _sigmoid(xr[t] + h @ Ur)
        hh = np.tanh(xh[t] + (h @ Uh + bh) * r)
        h = z * h + (1 - z) * hh
        O[t] = h
    return O.transpose(0, 2, 1)


def _dense(I, W, b):
    """Fully connected layer with sigmoid activation on ``T x F x D``."""
    return _sigmoid(np.einsum("tfd,fg->tgd", I, W) + b.reshape(1, -1, 1))


def _bidir(G):
    """Concatenate forward output and time-reversed backward output."""
    fwd = np.concatenate([G[:, :, :1], G[::-1, :, 1:]], axis=1)
    bwd = np.concatenate([G[::-1, :, :1], G[:, :, 1:]], axis=1)
    return fwd, bwd


def _fsdop(I):
    M = _load_model("FSDop")
    I = I.T[:, :, None]  # T x 5 x 1
    RevI = I[::-1]
    G = _gru(np.concatenate([I, RevI], axis=2), *M["GRU1MHR"])
    IPMat = _bidir(G)[0]
    PMat = _dense(IPMat, *M["DensePmat"])  # T x 1 x 1
    RPMat = PMat[::-1]
    L = np.concatenate([np.concatenate([PMat, I], axis=1), np.concatenate([RPMat, RevI], axis=1)], axis=2)
    for layer in ("GRU1", "GRU2", "GRU3"):
        G = _gru(L, *M[layer])
        if layer == "GRU3":
            break
        fwd, bwd = _bidir(G)
        L = np.concatenate(
            [np.concatenate([fwd, PMat, I], axis=1), np.concatenate([bwd, RPMat, RevI], axis=1)], axis=2
        )
    CDop = _bidir(G)[0]
    PDop = _dense(CDop, *M["Dense1"])
    return PDop[:, 0, 0], PMat[:, 0, 0]


def _fsscalp(I):
    M = _load_model("FSScalp")
    I = I.T[:, :, None]
    RevI = I[::-1]
    L = np.concatenate([I, RevI], axis=2)
    for layer in ("GRU1", "GRU2", "GRU3"):
        G = _gru(L, *M[layer])
        if layer == "GRU3":
            break
        fwd, bwd = _bidir(G)
        L = np.concatenate([np.concatenate([fwd, I], axis=1), np.concatenate([bwd, RevI], axis=1)], axis=2)
    C = _bidir(G)[0]
    return _dense(C, *M["Dense1"])[:, 0, 0]


def _stage2_vector(is_stage2, n):
    if is_stage2 is None:
        return np.zeros(n)
    s = np.asarray(is_stage2, dtype=float)
    if s.ndim == 0:
        raise ValueError("is_stage2 must be a vector with one value per sample")
    return s


def FalseSigDetectDopMHR(fhr, mhr, is_stage2=None):
    """Probability of false signal for Doppler FHR and MHR (FSDop/FSMHR models).

    Parameters
    ----------
    fhr, mhr : FHR (Doppler) and maternal heart rate at 4 Hz (0 = missing).
    is_stage2 : per-sample 0/1 vector, 1 during the second stage of labour.

    Returns
    -------
    pfhr, pmhr : probability of each sample being a false signal
    fhr_true, mhr_true : signals with samples where p >= 0.5 set to 0
    """
    fhr = np.asarray(fhr, dtype=float)
    mhr = np.asarray(mhr, dtype=float)
    s2 = _stage2_vector(is_stage2, len(fhr))
    I = np.vstack([(fhr > 0) * (fhr - 120) / 60, fhr > 0, (mhr > 0) * (mhr - 120) / 60, mhr > 0, s2])
    pfhr, pmhr = _fsdop(I)
    fhr_true = np.where(pfhr < 0.5, fhr, 0.0)
    mhr_true = np.where(pmhr < 0.5, mhr, 0.0)
    return pfhr, pmhr, fhr_true, mhr_true


def FalseSigDetectScalp(fhr, is_stage2=None):
    """Probability of false signal for scalp-ECG FHR (FSScalp model).

    Returns ``(pfhr, fhr_true, fhr_without_holds)``.
    """
    fhr = removeholds(np.asarray(fhr, dtype=float))
    s2 = _stage2_vector(is_stage2, len(fhr))
    I = np.vstack([(fhr > 0) * (fhr - 120) / 60, fhr > 0, s2])
    p = _fsscalp(I)
    fhr_true = np.where(p < 0.5, fhr, 0.0)
    return p, fhr_true, fhr


def removeholds(x):
    """Blank "holds" (runs of >= 12 identical samples) and tiny isolated pieces."""
    x = np.array(x, dtype=float)
    L = len(x)
    c = x[1:-3]
    starts = np.flatnonzero((x[:-4] != c) & (c > 0) & (c == x[2:-2]) & (c == x[3:-1]) & (c == x[4:])) + 1
    for i in starts:  # i: 1-based index of the sample before the hold
        seg = x[i + 1 : min(L, i + 30 * 240)] != x[i]
        if seg.any():
            h = int(np.argmax(seg)) + 1
            if h >= 12:
                x[i : i + h] = 0

    ends = np.flatnonzero((x[:-1] > 0) & (x[1:] == 0)) + 1  # 1-based last valid sample
    for i in ends:
        if i < 2:
            continue
        seg = x[max(i - 17, 1) - 1 : i - 1][::-1] != x[i - 1]
        if seg.any():
            h = int(np.argmax(seg)) + 1
            if h > 4:
                x[i - h + 1 : i] = 0

    n = np.flatnonzero((x[1:-1] > 0) & (x[2:] == 0) & (x[:-2] == 0)) + 1
    x[n] = 0
    n = np.flatnonzero((x[1:-2] > 0) & (x[1:-2] == x[2:-1]) & (x[3:] == 0) & (x[:-3] == 0)) + 1
    for i in n:
        x[i : i + 2] = 0
    n = np.flatnonzero(
        (x[1:-3] > 0) & (x[1:-3] == x[2:-2]) & (x[1:-3] == x[3:-1]) & (x[4:] == 0) & (x[:-4] == 0)
    ) + 1
    for i in n:
        x[i : i + 3] = 0
    return x
