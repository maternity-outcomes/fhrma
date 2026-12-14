"""Evaluation of false-signal detection (``EvalFSForDataset.m``).

Statistics of a model on an annotated subset of the FS dataset.
"""

from __future__ import annotations

import numpy as np
import scipy.io as sio
from scipy.stats import rankdata

from .datasets import fs_file_path, load_fs_annotations, stage2_vector
from .falsesig import FalseSigDetectDopMHR, FalseSigDetectScalp
from .io import fhropen

__all__ = ["eval_fs_for_dataset", "eval_period", "auc"]


def auc(labels, scores):
    """Area under the ROC curve (positive class = 1), ties counted half.

    Equivalent to MATLAB ``perfcurve(labels, scores, 1)``'s AUC.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _round(x):
    return int(np.sign(x) * np.floor(abs(x) + 0.5))


def eval_period(P, S, T, F):
    """Statistics for one recording (``evalPeriod``).

    ``P`` probabilities of false signal, ``S`` the signal (0 = missing),
    ``T``/``F`` true/false signal periods (``n x 2``, 1-based samples).
    """
    P = np.array(P, dtype=float)
    S = np.asarray(S, dtype=float)
    n = len(S)
    P[S == 0] = 1
    st = {"SigLen": n, "NotLoss": int(np.sum(S > 0))}
    truth = np.full(n, 0.5)
    for a, b in np.asarray(T).reshape(-1, 2):
        truth[max(1, _round(a)) - 1 : min(n, _round(b))] = 1
    for a, b in np.asarray(F).reshape(-1, 2):
        truth[max(1, _round(a)) - 1 : min(n, _round(b))] = 0
    truth[S == 0] = 0.5
    ann = truth != 0.5
    with np.errstate(divide="ignore"):
        w = np.full(n, np.sqrt(n / ann.sum()) if ann.sum() else np.inf)
    w[~ann] = 0
    st["Annotated"] = int(ann.sum())
    st["sumWeights"] = float(w.sum())
    if st["Annotated"] > 0:
        neg, pos = P < 0.5, P >= 0.5
        t1, t0 = truth == 1, truth == 0
        st["Contingence"] = np.array([[np.sum(t1 & neg), np.sum(t0 & neg)], [np.sum(t1 & pos), np.sum(t0 & pos)]]) / st["Annotated"]
        st["WeightedContingence"] = np.array(
            [[np.sum((t1 & neg) * w), np.sum((t0 & neg) * w)], [np.sum((t1 & pos) * w), np.sum((t0 & pos) * w)]]
        ) / st["sumWeights"]
        Pc = np.clip(P, 1e-5, 1 - 1e-6)
        ll = np.log(Pc) * t0 + np.log(1 - Pc) * t1
        st["CrossEntropy"] = float(-np.sum(ll * ann) / st["Annotated"])
        st["WeightedCrossEntropy"] = float(-np.sum(ll * w) / st["sumWeights"])
        st["AUCdata"] = np.vstack([truth[w > 0], 1 - Pc[w > 0]])
    else:
        st["Contingence"] = np.zeros((2, 2))
        st["WeightedContingence"] = np.zeros((2, 2))
        st["CrossEntropy"] = 0.0
        st["WeightedCrossEntropy"] = 0.0
        st["AUCdata"] = np.zeros((2, 0))
        Pc = P
    tw = truth[w > 0]
    st["AUC"] = auc(tw, 1 - Pc[w > 0]) if (np.any(tw == 1) and np.any(tw == 0)) else 0.0
    st["accuracy"] = float(np.trace(st["Contingence"]))
    st["WeightedAccuracy"] = float(np.trace(st["WeightedContingence"]))
    st["P"], st["S"], st["Y"] = Pc, S, truth
    return st


def _stage_selected(stage, s2):
    is_num = s2 is not None and not isinstance(s2, str)
    if stage == 0:
        return True
    if stage == -1:
        return s2 == "Antepartum"
    if stage == 1:
        return s2 is None or (is_num and s2 > 1)
    if stage == 2:
        return is_num
    raise ValueError("stage must be -1, 0, 1 or 2")


def eval_fs_for_dataset(model, stage, dataset, censor_mhr=False, root=None, progress=False):
    """Evaluate an FS model on an annotated dataset.

    Parameters
    ----------
    model : ``"FSDop"``, ``"FSScalp"``, ``"FSMHR"``, or the path of a ``.mat``
        file with an ``n x 2`` cell ``PDop``, ``PScalp`` or ``PMHR`` (file
        name, per-sample probabilities) as produced by
        ``SaveFSAndEvalCustomModel.m``; a dict ``{"PDop": {filename: P}}``
        is also accepted.
    stage : 1 first stage, 2 second stage, -1 antepartum, 0 all.
    dataset : ``DopMHRTrain``, ``DopMHRVal``, ``ScalpTrain`` or ``ScalpVal``.
    censor_mhr : hide the MHR from the model.

    Returns ``(stats, results)``: aggregated statistics and per-recording ones.
    """
    custom = None
    if model not in ("FSDop", "FSScalp", "FSMHR"):
        if isinstance(model, dict):
            custom = model
        else:
            m = sio.loadmat(model, squeeze_me=True)
            custom = {}
            for key in ("PDop", "PScalp", "PMHR"):
                if key in m:
                    custom[key] = {str(r[0]): np.asarray(r[1], dtype=float).ravel() for r in m[key]}

    stats = {"dataset": dataset, "stage": stage, "model": model if isinstance(model, str) else "custom",
             "MHRcensored": bool(censor_mhr)}  # fmt: skip
    tot = dict(SigLen=0, NotLoss=0, Annotated=0, CrossEntropy=0.0, WeightedCrossEntropy=0.0)
    sum_w = 0.0
    cont = np.zeros((2, 2))
    wcont = np.zeros((2, 2))
    aucdata = [np.zeros((2, 0))]
    results = []

    for i, d in enumerate(load_fs_annotations(root)):
        if d["dataset"] != dataset or not _stage_selected(stage, d["Stage2_Start"]):
            continue
        s2 = d["Stage2_Start"]
        is_num = s2 is not None and not isinstance(s2, str)
        rec = fhropen(fs_file_path(d["filename"], root))
        sigs = {1: rec.mhr.copy(), 2: rec.fhr1, 3: rec.fhr2}
        if censor_mhr:
            sigs[1][:] = 0
        isst2 = stage2_vector(s2 if is_num else None, len(rec.fhr1))
        if model == "FSMHR":
            prob = FalseSigDetectDopMHR(sigs[2], sigs[1], isst2)[1]
            sig = 1
        elif model == "FSDop":
            prob = FalseSigDetectDopMHR(sigs[2], sigs[1], isst2)[0]
            sig = 2
        elif model == "FSScalp":
            prob = FalseSigDetectScalp(sigs[3], isst2)[0]
            sig = 3
        else:
            for key, sig in (("PDop", 2), ("PScalp", 3), ("PMHR", 1)):
                if key in custom:
                    prob = custom[key][d["filename"]]
                    break
        T = (d["TS_MHR"], d["TS_FHR"])[min(sig, 2) - 1].copy()
        F = (d["FS_MHR"], d["FS_FHR"])[min(sig, 2) - 1].copy()
        TF = np.vstack([T, F])
        if TF.size == 0 or not np.any((TF[:, 1] > 0) & (TF[:, 0] < len(sigs[1]))):
            continue
        s, e = 1, len(sigs[1])
        if stage == 2 and is_num:
            prob = prob[int(s2) - 1 :]
            T, F = T - s2 + 1, F - s2 + 1
            s = _round(s2)
        elif stage == 1 and is_num:
            prob = prob[: _round(s2) - 1]
            e = _round(s2) - 1
        per = eval_period(prob, sigs[sig][s - 1 : e], T, F)
        per["dataNum"] = i + 1
        per["filename"] = d["filename"]
        results.append(per)
        for k in ("SigLen", "NotLoss", "Annotated"):
            tot[k] += per[k]
        tot["CrossEntropy"] += per["CrossEntropy"] * per["Annotated"]
        tot["WeightedCrossEntropy"] += per["WeightedCrossEntropy"] * per["sumWeights"]
        sum_w += per["sumWeights"]
        cont += per["Contingence"] * per["Annotated"]
        wcont += per["WeightedContingence"] * per["sumWeights"]
        aucdata.append(per["AUCdata"])
        if progress:
            print(".", end="", flush=True)
    if progress:
        print()

    A = np.hstack(aucdata)
    stats["MatchingPeriods"] = len(results)
    stats.update({k: tot[k] for k in ("SigLen", "NotLoss", "Annotated")})
    with np.errstate(invalid="ignore", divide="ignore"):
        cont = cont / tot["Annotated"]
        wcont = wcont / sum_w
        stats["Accuracy"] = float(np.trace(cont))
        stats["Sensibility"] = float(cont[1, 1] / cont[:, 1].sum())
        stats["Specificity"] = float(cont[0, 0] / cont[:, 0].sum())
        stats["PPV"] = float(cont[1, 1] / cont[1, :].sum())
        stats["PPN"] = float(cont[0, 0] / cont[0, :].sum())
        stats["AUC"] = auc(A[0], A[1])
        stats["CrossEntropy"] = tot["CrossEntropy"] / tot["Annotated"]
        stats["WeightedAccuracy"] = float(np.trace(wcont))
        stats["WeightedCrossEntropy"] = tot["WeightedCrossEntropy"] / sum_w
    return stats, results
