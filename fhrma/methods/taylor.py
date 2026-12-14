"""Method T (``aamtaylor.m``).

Taylor GM et al. The development and validation of an algorithm for
real-time computerised fetal heart rate monitoring in labour. BJOG
2000;107(9):1130-1137.
"""

from __future__ import annotations

import numpy as np

from .._matlab import butterfilt
from ..preprocessing import interpolFHR, startendlist, validaccident
from .simple import simpleaddetection


def aamtaylor(fhr, simpleacc=False):
    """Taylor baseline with its own A/D detection.

    With ``simpleacc=True`` the standard simple A/D detection is used instead.
    Returns ``(baseline, acc, dec)``.
    """
    fhri = np.asarray(fhr, dtype=float)
    fhrbl = fhri.copy()
    bl1 = butterfilt(fhri, 4, 0, 0.008, 3, True)
    fhrbl[(fhri - bl1 > 5) | (fhri - bl1 < -5)] = 0
    bl2 = butterfilt(interpolFHR(fhrbl), 4, 0, 0.006, 3, True)
    fhrbl[(fhri - bl2 > 5) | (fhri - bl2 < -5)] = 0
    bl3 = butterfilt(interpolFHR(fhrbl), 4, 0, 0.006, 3, True)
    fhrbl[(fhri - bl3 > 10) | (fhri - bl3 < -5)] = 0
    baseline = butterfilt(interpolFHR(fhrbl), 4, 0, 0.006, 3, True)
    fuzzy = butterfilt(fhri, 4, 0, 0.02, 4, True)
    if simpleacc:
        acc, dec, _, _ = simpleaddetection(fhri, baseline)
    else:
        acc = startendlist(fuzzy - baseline > 10) / 4
        acc, _ = validaccident(acc, fhri - baseline, 15, 15)
        dec = startendlist(fuzzy - baseline < -5) / 4
        dec, _ = validaccident(dec, baseline - fhri, 15, 15)
    return baseline, acc, dec
