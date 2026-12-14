"""Comparison of morphological analyses (``statscompare.m``, ``evaluateaam.m``).

The main criterion is the Morphological Analysis Discordance Index (MADI);
see Houze de l'Aulnoit A. et al., Biomed Signal Process Control 2019;49:113-123.
"""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

from ._matlab import iround
from .datasets import fhrma_file_path, load_expert_analyses, load_saved_analysis
from .io import fhropen
from .methods import Method, get_method
from .preprocessing import interpolFHR, preprocess

__all__ = ["statscompare", "evaluateaam", "STAT_FIELDS"]

STAT_FIELDS = [
    "MADI", "RMSD_bpm", "Diff_Over_15_bpm_prct", "Index_Agreement",
    "Dec_Match", "Dec_Only_1", "Dec_Only_2", "Dec_Doubled_On_1", "Dec_Doubled_On_2",
    "Dec_Only_1_Rate", "Dec_Only_2_Rate", "Dec_Fmes",
    "Dec_Start_RMSD_s", "Dec_Start_Avg_2_M_1_s", "Dec_Length_RMSD_s", "Dec_Length_Avg_2_M_1_s",
    "Acc_Match", "Acc_Only_1", "Acc_Only_2", "Acc_Doubled_On_1", "Acc_Doubled_On_2",
    "Acc_Only_1_Rate", "Acc_Only_2_Rate", "Acc_Fmes",
    "Acc_Start_RMSD_s", "Acc_Start_Avg_2_M_1_s", "Acc_Length_RMSD_s", "Acc_Length_Avg_2_M_1_s",
    "ASI_prct", "DSI_prct", "SI_prct",
]  # fmt: skip


def _mean(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)) if x.size else float("nan")


def _periods(a):
    a = np.asarray(a, dtype=float)
    return a.reshape(-1, 2) if a.size else np.zeros((0, 2))


def _filteraccident(acc, fhr):
    keep = np.ones(len(acc), dtype=bool)
    L = len(fhr)
    for i, (s, e) in enumerate(acc):
        seg = fhr[iround(s * 240 + 1) - 1 : min(L, iround(e * 240))] == 0
        if seg.size and seg.sum() / seg.size > 1 / 3:
            keep[i] = False
    return acc[keep]


def _accmatch(a1, a2, e):
    n1, n2 = len(a1), len(a2)
    Q = np.zeros((n1, n2))
    T = np.zeros((4, 4))
    c1 = np.zeros(n1, dtype=int)  # matched partner (1-based) or -1/-2/-3
    c2 = np.zeros(n2, dtype=int)
    tol = 5 / 60
    M1 = [list(np.flatnonzero((a2[:, 1] > a1[i, 0] + tol) & (a2[:, 0] + tol < a1[i, 1]))) for i in range(n1)]
    M2 = [list(np.flatnonzero((a1[:, 1] > a2[i, 0] + tol) & (a1[:, 0] + tol < a2[i, 1]))) for i in range(n2)]
    true_match = []

    def overshoot(a):
        return np.any((np.abs(a[0] - e[:, 0]) < 15 / 60) & (np.abs(a[1] - e[:, 1]) < 15 / 60))

    for i in range(n1):
        Q[i, M1[i]] = 1
        if not M1[i]:
            if overshoot(a1[i]):
                T[0, 1] += 1
                c1[i] = -2
            else:
                T[0, 2] += 1
                c1[i] = -1
    for i in range(n2):
        Q[M2[i], i] = 1
        if not M2[i]:
            if overshoot(a2[i]):
                T[1, 0] += 1
                c2[i] = -2
            else:
                T[2, 0] += 1
                c2[i] = -1
        elif len(M2[i]) == 1 and len(M1[M2[i][0]]) == 1:
            j = M2[i][0]
            T[0, 0] += 1
            c2[i] = j + 1
            c1[j] = i + 1
            true_match.append([a1[j, 0], a1[j, 1], a2[i, 0], a2[i, 1]])

    while np.any(c1 == 0) or np.any(c2 == 0):
        before = (c1.copy(), c2.copy())
        for i in range(n1):
            if not M1[i] and c1[i] == 0:
                T[0, 3] += 1
                c1[i] = -3
            elif len(M1[i]) == 1 and c1[i] == 0:
                j = M1[i][0]
                for k in list(M2[j]):
                    if k != i:
                        M1[k] = [x for x in M1[k] if x != j]
                M2[j] = [i]
                T[0, 0] += 1
                c1[i] = j + 1
                c2[j] = i + 1
        for i in range(n2):
            if not M2[i] and c2[i] == 0:
                T[3, 0] += 1
                c2[i] = -3
            elif len(M2[i]) == 1 and c2[i] == 0:
                j = M2[i][0]
                for k in list(M1[j]):
                    if k != i:
                        M2[k] = [x for x in M2[k] if x != j]
                M1[j] = [i]
                T[0, 0] += 1
                c2[i] = j + 1
                c1[j] = i + 1
        if np.array_equal(before[0], c1) and np.array_equal(before[1], c2):
            warnings.warn("accMatch: ambiguous matching left unresolved (MATLAB would loop forever)")
            break

    Q = Q[np.ix_(c1 != -2, c2 != -2)]
    # MATLAB's sum(Q) of a single-row matrix is a scalar (whole-row sum)
    colsum = np.full(Q.shape[1], Q.sum()) if Q.shape[0] == 1 else Q.sum(axis=0)
    Q = np.vstack([Q, (colsum == 0)[None, :]])
    Q = np.hstack([Q, (Q.sum(axis=1) == 0)[:, None]])
    tm = np.array(true_match, dtype=float).reshape(-1, 4)
    return T, tm, Q


def _ad_stats(stats, prefix, T, tm):
    o1 = (T[0, 2] + T[0, 3]) / (T[0, 0] + T[0, 2] + T[0, 3]) if (T[0, 0] + T[0, 2] + T[0, 3]) else 0.0
    o2 = (T[2, 0] + T[3, 0]) / (T[0, 0] + T[2, 0] + T[3, 0]) if (T[0, 0] + T[2, 0] + T[3, 0]) else 0.0
    stats[f"{prefix}_Match"] = T[0, 0]
    stats[f"{prefix}_Only_1"] = T[0, 2] + T[0, 3]
    stats[f"{prefix}_Only_2"] = T[2, 0] + T[3, 0]
    stats[f"{prefix}_Doubled_On_1"] = T[0, 3]
    stats[f"{prefix}_Doubled_On_2"] = T[3, 0]
    stats[f"{prefix}_Only_1_Rate"] = o1
    stats[f"{prefix}_Only_2_Rate"] = o2
    den = (1 - o1) + (1 - o2)
    stats[f"{prefix}_Fmes"] = (1 - o1) * (1 - o2) / den if den else float("nan")
    d_start = tm[:, 0] - tm[:, 2]
    d_len = tm[:, 1] - tm[:, 0] - tm[:, 3] + tm[:, 2]
    stats[f"{prefix}_Start_RMSD_s"] = 60 * np.sqrt(_mean(d_start**2))
    stats[f"{prefix}_Start_Avg_2_M_1_s"] = -60 * _mean(d_start)
    stats[f"{prefix}_Length_RMSD_s"] = 60 * np.sqrt(_mean(d_len**2))
    stats[f"{prefix}_Length_Avg_2_M_1_s"] = -60 * _mean(d_len)


def statscompare(fhr, ldb1, ldb2, acc1, acc2, overshoots=None):
    """Discordance indices between two morphological analyses.

    Parameters
    ----------
    fhr : FHR at 4 Hz with 0 on missing / excluded signal
    ldb1, ldb2 : baselines of analyses 1 (reference) and 2
    acc1, acc2 : ``(accelerations, decelerations)`` of each analysis,
        ``n x 2`` arrays of [start, end] in minutes
    overshoots : ``n x 2`` overshoot periods (minutes) of analysis 1

    Returns a dict with the indices listed in :data:`STAT_FIELDS`.
    """
    fhr = np.asarray(fhr, dtype=float)
    ldb1 = np.asarray(ldb1, dtype=float)
    ldb2 = np.asarray(ldb2, dtype=float)
    ov = _periods(overshoots if overshoots is not None else [])
    nz = fhr != 0
    fu, L1, L2 = fhr[nz], ldb1[: len(fhr)][nz], ldb2[: len(fhr)][nz]
    a1 = [_filteraccident(_periods(acc1[0]), fhr), _filteraccident(_periods(acc1[1]), fhr)]
    a2 = [_filteraccident(_periods(acc2[0]), fhr), _filteraccident(_periods(acc2[1]), fhr)]
    ov = _filteraccident(ov, fhr)

    stats = {}
    k = np.ones(240) / 240
    D1 = np.sqrt(np.convolve((L1 - fu) ** 2, k)[240 : len(fu)]) + 3
    D2 = np.sqrt(np.convolve((L2 - fu) ** 2, k)[240 : len(fu)]) + 3
    D = (L1[120 : len(L1) - 120] - L2[120 : len(L2) - 120]) ** 2
    stats["MADI"] = _mean(D / (D1 * D2 + D))
    stats["RMSD_bpm"] = float(np.sqrt(_mean((L1 - L2) ** 2)))
    stats["Diff_Over_15_bpm_prct"] = _mean(np.abs(L1 - L2) > 15) * 100
    with np.errstate(invalid="ignore", divide="ignore"):
        stats["Index_Agreement"] = 1 - np.sum((L1 - L2) ** 2) / np.sum(
            (np.abs(L1 - L1.mean()) + np.abs(L2 - L2.mean())) ** 2
        )

    Td, tmd, Qd = _accmatch(a1[1], a2[1], np.zeros((0, 2)))
    _ad_stats(stats, "Dec", Td, tmd)
    Ta, tma, Qa = _accmatch(a1[0], a2[0], ov)
    _ad_stats(stats, "Acc", Ta, tma)

    # synthetic inconsistency indices (Jezewski)
    fhri = interpolFHR(fhr)
    c1 = np.cumsum(fhri - ldb1[: len(fhr)]) / 240
    c2 = np.cumsum(fhri - ldb2[: len(fhr)]) / 240

    def area(c, a, sign):
        if len(a) == 0:
            return np.array([0.0])
        v = c[iround(a[:, 1] * 240) - 1] - c[iround(a[:, 0] * 240 + 1) - 1]
        return np.append(sign * v, 0.0)

    acc_a1, acc_a2 = area(c1, a1[0], 1), area(c2, a2[0], 1)
    dec_a1, dec_a2 = area(c1, a1[1], -1), area(c2, a2[1], -1)
    d = dmax = dc = dmaxc = 0.0
    for i, j in zip(*np.nonzero(Qa == 1)):
        d += (acc_a1[i] - acc_a2[j]) ** 2
        dmax += max(acc_a1[i], acc_a2[j]) ** 2
        dc += abs(acc_a1[i] - acc_a2[j])
        dmaxc += max(acc_a1[i], acc_a2[j])
    with np.errstate(invalid="ignore", divide="ignore"):
        stats["ASI_prct"] = float(np.sqrt(d) / np.sqrt(dmax) * 100) if dmaxc != 0 else 0.0
    d = dmax = 0.0
    for i, j in zip(*np.nonzero(Qd == 1)):
        d += (dec_a1[i] - dec_a2[j]) ** 2
        dmax += max(dec_a1[i], dec_a2[j]) ** 2
    stats["DSI_prct"] = float(np.sqrt(d) / np.sqrt(dmax) * 100) if dmax != 0 else 0.0
    stats["SI_prct"] = (stats["ASI_prct"] + 2 * stats["DSI_prct"]) / 3
    return {k: float(v) for k, v in stats.items()}


def evaluateaam(method, expertbase=None, root=None, progress=False):
    """Evaluate a method against the expert consensus of the FHRMA dataset.

    Parameters
    ----------
    method : a method name from :data:`fhrma.methods.METHODS` (e.g. ``"WMFB"``),
        a :class:`~fhrma.methods.Method`, a callable
        ``f(fhri, fhr0, toco) -> (baseline, acc, dec)`` with A/D tables in
        seconds (MATLAB layout), or the path of a saved analysis ``.mat``.
    expertbase : list of expert analyses (default: the training subset, as
        returned by :func:`fhrma.datasets.load_expert_analyses`).

    Returns
    -------
    list of dicts, one per file, preceded by a ``"Median"`` row. The main
    criterion is ``results[0]["MADI"]``.
    """
    if expertbase is None:
        expertbase = load_expert_analyses(root, subset="train")
    saved = None
    func: Callable | None = None
    if isinstance(method, str) and method.endswith(".mat"):
        saved = load_saved_analysis(method)
    elif isinstance(method, str):
        func = get_method(method)
    elif isinstance(method, Method) or callable(method):
        func = method
    else:
        raise TypeError("method must be a name, a callable or a .mat path")

    rows = []
    for e in expertbase:
        rec = fhropen(fhrma_file_path(e["filename"], root))
        fhri, fhr_raw, toco, _, _ = preprocess(rec.fhr1, rec.fhr2, rec.toco, e["unreliableSignal"])
        fhr0 = np.nan_to_num(fhr_raw, nan=0.0)
        if saved is not None:
            s = saved[e["filename"]]
            ad = (s["accelerations"], s["decelerations"])
            baseline = s["baseline"]
        else:
            fhr0_in = fhr0.copy()
            baseline, acc, dec = func(fhri, fhr0_in, toco)[:3]
            ad = (np.asarray(acc)[:2].T / 60, np.asarray(dec)[:2].T / 60)
        L = len(fhri)
        rj = np.vstack([e["notToAnalyse"], [[L / 240 - 1, L / 240]]])
        for s0, s1 in rj:
            fhr0[iround(s0 * 240 + 1) - 1 : iround(s1 * 240)] = 0
        st = statscompare(
            fhr0, e["baseline"], baseline, (e["accelerations"], e["decelerations"]), ad, e["overshoots"]
        )
        rows.append({"filename": e["filename"], **st})
        if progress:
            print(".", end="", flush=True)
    if progress:
        print()
    median = {"filename": "Median"}
    for k in STAT_FIELDS:
        median[k] = float(np.median([r[k] for r in rows]))
    return [median, *rows]
