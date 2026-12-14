"""Method MD (``aammaeda.m``).

Maeda K. et al. Central computerized automatic fetal heart rate diagnosis
with a rapid and direct alarm system. Open Med Devices J 2012;4(1).
"""

from __future__ import annotations

import numpy as np

from ..preprocessing import avgsubsamp
from .simple import simpleaddetection


def aammaeda(fhr):
    """Maeda baseline (histogram mode on 5 min windows) with simple A/D detection.

    Returns ``(baseline, acc, dec, falseacc, falsedec)``.
    """
    fhr = np.asarray(fhr, dtype=float)
    sfhr = avgsubsamp(fhr, 8)
    n = len(sfhr)
    baseline = np.zeros(len(fhr))
    bins_idx = np.ceil(sfhr / 10).astype(np.int64)  # 1-based bin of each sample
    wins = list(range(0, n - 150, 150)) + [n - 150]
    for win in wins:
        bins = np.bincount(bins_idx[win : win + 150] - 1, minlength=25)
        best = int(np.argmax(bins[:20])) + 1
        # NB: as in the original, the mean is over the whole recording.
        sel = sfhr[(sfhr <= best * 10) & (sfhr > (best - 1) * 10)]
        baseline[win * 8 : win * 8 + 1200] = sel.mean()
    baseline[win * 8 + 1200 :] = baseline[win * 8 + 1199]
    acc, dec, falseacc, falsedec = simpleaddetection(fhr, baseline)
    return baseline, acc, dec, falseacc, falsedec
