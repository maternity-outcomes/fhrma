"""End-to-end analysis of a recording (``FHRMA.m``).

False-signal detection (FSDop/FSMHR/FSScalp), merging of the channels,
interpolation, WMFB baseline with accelerations/decelerations and detection
of uterine contractions on the TOCO.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._matlab import iround
from .falsesig import FalseSigDetectDopMHR, FalseSigDetectScalp
from .io import Recording, fhropen
from .methods.wmfb import aamwmfb
from .preprocessing import interpolFHR

__all__ = ["Analysis", "analyse", "analyse_file"]


@dataclass
class Analysis:
    """Result of :func:`analyse`. Signals are at 4 Hz; events in seconds."""

    recording: Recording
    is_stage2: np.ndarray
    dop_true: np.ndarray  # Doppler FHR with false signal removed
    scalp_true: np.ndarray  # scalp-ECG FHR with false signal removed
    mhr_true: np.ndarray  # MHR with false signal removed
    p_dop: np.ndarray | None
    p_mhr: np.ndarray | None
    p_scalp: np.ndarray | None
    fhr: np.ndarray  # merged FHR (0 = missing)
    fhri: np.ndarray  # interpolated FHR
    baseline: np.ndarray
    accelerations: np.ndarray  # 3 x n [start; end; peak] (s)
    decelerations: np.ndarray
    toco_baseline: np.ndarray
    contractions: np.ndarray  # 3 x n [start; end; peak] (s)
    ma_signals: np.ndarray = field(repr=False, default=None)  # baseline / dec / acc traces

    @property
    def time_min(self):
        return np.arange(len(self.fhri)) / 240


def analyse(rec: Recording, stage2_start=None) -> Analysis:
    """Run the full FHRMA analysis on a recording.

    ``stage2_start`` is the 1-based sample at which the second stage of
    labour begins (``None`` if there is no second stage). The CTU-UHB
    recordings conventionally use minute 60 (sample 14401).
    """
    fhr_dop, fhr_scalp, mhr, toco = rec.fhr1, rec.fhr2, rec.mhr, rec.toco
    n = len(fhr_dop)
    is_stage2 = np.zeros(n)
    if stage2_start is not None and not np.isnan(stage2_start):
        is_stage2[max(iround(stage2_start) - 1, 0) :] = 1

    p_dop = p_mhr = p_scalp = None
    if np.any(fhr_dop > 0) or np.any(mhr > 0):
        p_dop, p_mhr, dop_true, mhr_true = FalseSigDetectDopMHR(fhr_dop, mhr, is_stage2)
    else:
        dop_true = np.zeros(n)
        mhr_true = np.zeros(n)
    if np.any(fhr_scalp > 0):
        p_scalp, scalp_true, _ = FalseSigDetectScalp(fhr_scalp, is_stage2)
    else:
        scalp_true = np.zeros(n)

    fhr = scalp_true.copy()
    fhr[fhr == 0] = dop_true[fhr == 0]
    fhri = interpolFHR(fhr)
    baseline, acc, dec, _, _ = aamwmfb(fhri)

    acc_s = iround(acc * 4)
    dec_s = iround(dec * 4)
    ma = np.vstack([baseline, baseline, baseline])
    for j in range(acc_s.shape[1]):  # require >= 10 s of real signal
        a, b = acc_s[0, j], acc_s[1, j]
        if np.sum(fhr[a:b] > 0) >= 10 * 4:
            ma[2, a:b] = fhri[a:b]
    for j in range(dec_s.shape[1]):
        a, b = dec_s[0, j], dec_s[1, j]
        if np.sum(fhr[a:b] > 0) >= 10 * 4:
            ma[1, a:b] = fhri[a:b]
    ma[1, fhr == 0] = baseline[fhr == 0]
    ma[2, fhr == 0] = baseline[fhr == 0]

    toco_bl, ctu, _, _, _ = aamwmfb(toco * 2)
    toco_bl = toco_bl / 2

    return Analysis(
        recording=rec,
        is_stage2=is_stage2,
        dop_true=dop_true,
        scalp_true=scalp_true,
        mhr_true=mhr_true,
        p_dop=p_dop,
        p_mhr=p_mhr,
        p_scalp=p_scalp,
        fhr=fhr,
        fhri=fhri,
        baseline=baseline,
        accelerations=acc,
        decelerations=dec,
        toco_baseline=toco_bl,
        contractions=ctu,
        ma_signals=ma,
    )


def analyse_file(path, stage2_start=None, stage2_start_min=None, root=None) -> Analysis:
    """Open a recording and analyse it (``FHRMA(file)``).

    If neither ``stage2_start`` (1-based sample) nor ``stage2_start_min``
    (minutes) is given, the FS dataset annotations are searched for the file
    (if the dataset can be found); otherwise no second stage is assumed.
    """
    rec = fhropen(path)
    if stage2_start is None and stage2_start_min is not None:
        stage2_start = float(stage2_start_min) * 240 + 1
    if stage2_start is None:
        try:
            from .datasets import load_fs_annotations

            name = Path(path).name
            for d in load_fs_annotations(root):
                if d["filename"] == name:
                    s = d["Stage2_Start"]
                    stage2_start = None if isinstance(s, str) else s
                    break
        except FileNotFoundError:
            pass
    return analyse(rec, stage2_start)
