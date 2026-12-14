"""FHRMA: Fetal Heart Rate Morphological Analysis (Python port).

Python port of the FHRMA MATLAB toolbox by S. Boudet et al.
(https://github.com/utsb-fmm/FHRMA). Signals are sampled at 4 Hz.

Quick start::

    import fhrma
    rec = fhrma.fhropen("recording.fhrm")
    fhri, fhr, toco, d, f = fhrma.preprocess(rec.fhr1, rec.fhr2, rec.toco)
    baseline, acc, dec, *_ = fhrma.aamwmfb(fhri)

    result = fhrma.analyse_file("recording.fhrm")  # full pipeline incl. false signals
"""

from .evaluation import evaluateaam, statscompare
from .falsesig import FalseSigDetectDopMHR, FalseSigDetectScalp
from .io import Recording, fhropen, fhrsave
from .methods import (
    METHODS,
    aamayres,
    aamcazares,
    aamhouze,
    aamjimenez,
    aamlu,
    aammaeda,
    aammantel,
    aammongelli,
    aampardey,
    aamtaylor,
    aamwmfb,
    aamwrobel,
    get_method,
    simpleaddetection,
)
from .pipeline import Analysis, analyse, analyse_file
from .preprocessing import interpolFHR, preprocess, removesmallpart

__version__ = "2.1.1"

__all__ = [
    "Analysis", "FalseSigDetectDopMHR", "FalseSigDetectScalp", "METHODS", "Recording",
    "aamayres", "aamcazares", "aamhouze", "aamjimenez", "aamlu", "aammaeda", "aammantel",
    "aammongelli", "aampardey", "aamtaylor", "aamwmfb", "aamwrobel", "analyse", "analyse_file",
    "evaluateaam", "fhropen", "fhrsave", "get_method", "interpolFHR", "preprocess",
    "removesmallpart", "simpleaddetection", "statscompare",
]  # fmt: skip
