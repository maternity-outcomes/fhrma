"""Method W (``aamwrobel.m``): myriad filtering.

Wrobel J. et al. Improving fetal heart rate signal interpretation by
application of myriad filtering. Biocybern Biomed Eng 2013;33:211-221.
"""

from __future__ import annotations

import numpy as np

from .._matlab import mround
from ..preprocessing import avgsubsamp, resamp
from .simple import simpleaddetection


def aamwrobel(fhr):
    """Wrobel baseline with the standard simple A/D detection.

    Returns ``(baseline, acc, dec, falseacc, falsedec)``.
    """
    fhr = np.asarray(fhr, dtype=float)
    s = avgsubsamp(fhr, 10)
    n = len(s)
    baseline = np.zeros(n)
    for i in range(n):
        baseline[i] = _myriad(s[max(0, i - 160) : min(n, i + 161)], 0.25)
    # Linear resampling (the original leaves the last block at 0).
    baseline = resamp(baseline, 10, len(fhr), linear=True)
    acc, dec, falseacc, falsedec = simpleaddetection(fhr, baseline)
    return baseline, acc, dec, falseacc, falsedec


def _myriad(x, k2):
    ma = int(mround(x.max()))
    mi = int(mround(x.min()))
    cand = np.arange(ma - mi + 1) + mi
    cost = np.log(k2 + (x[None, :] - cand[:, None]) ** 2).sum(axis=1)
    # NB: the original returns the 1-based index plus ``mi``.
    return int(np.argmin(cost)) + 1 + mi
