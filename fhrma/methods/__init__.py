"""Baseline and acceleration/deceleration (A/D) methods.

Every ``aam*`` function mirrors its MATLAB namesake: it takes the
interpolated FHR at 4 Hz (and, for some methods, the raw FHR or the TOCO) and
returns ``baseline, accelerations, decelerations[, ...]``.  Event tables use
the MATLAB layout: one column per event, rows ``[start; end(; peak)]`` in
seconds.

:data:`METHODS` gives every variant evaluated in the FHRMA papers a uniform
signature ``f(fhri, fhr0, toco) -> (baseline, acc, dec)``. Names ending in
``*`` use the standard "simple" A/D detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .ayres import aamayres
from .cazares import aamcazares
from .houze import aamhouze
from .jimenez import aamjimenez
from .lu import aamlu
from .maeda import aammaeda
from .mantel import aammantel
from .mongelli import aammongelli
from .pardey import aampardey
from .simple import simpleaddetection
from .taylor import aamtaylor
from .wmfb import aamwmfb
from .wrobel import aamwrobel


@dataclass(frozen=True)
class Method:
    name: str
    func: Callable
    analysis_file: str  # name of the saved MATLAB analysis in FHRMAdataset/analyses
    description: str

    def __call__(self, fhri, fhr0=None, toco=None):
        out = self.func(fhri, fhr0, toco)
        return out[0], out[1], out[2]


METHODS: dict[str, Method] = {
    m.name: m
    for m in [
        Method("Ayres*", lambda f, f0, t: aamayres(f), "A_std", "Ayres (SisPorto)"),
        Method("Cazares", lambda f, f0, t: aamcazares(f), "C_orig", "Cazares, own A/D"),
        Method("Cazares*", lambda f, f0, t: aamcazares(f, True), "C_std", "Cazares"),
        Method("Houze*", lambda f, f0, t: aamhouze(f, t, True), "H_std", "Houze de l'Aulnoit"),
        Method("Jimenez", lambda f, f0, t: aamjimenez(f), "J_orig", "Jimenez, own A/D"),
        Method("Jimenez*", lambda f, f0, t: aamjimenez(f, True), "J_std", "Jimenez"),
        Method("Lu*", lambda f, f0, t: aamlu(f), "L_std", "Lu (EMD)"),
        Method("Maeda*", lambda f, f0, t: aammaeda(f), "MD_std", "Maeda"),
        Method("Mantel", lambda f, f0, t: aammantel(f, f0), "MT_orig", "Mantel, own A/D"),
        Method("Mantel*", lambda f, f0, t: aammantel(f, f0, True), "MT_std", "Mantel"),
        Method("Mongelli*", lambda f, f0, t: aammongelli(f), "MG_std", "Mongelli"),
        Method("Pardey*", lambda f, f0, t: aampardey(f), "P_std", "Pardey (Dawes/Redman)"),
        Method("Taylor", lambda f, f0, t: aamtaylor(f), "T_orig", "Taylor, own A/D"),
        Method("Taylor*", lambda f, f0, t: aamtaylor(f, True), "T_std", "Taylor"),
        Method("Wrobel*", lambda f, f0, t: aamwrobel(f), "W_std", "Wrobel (myriad filter)"),
        Method("WMFB", lambda f, f0, t: aamwmfb(f), "WMFB_orig", "Weighted median filter baseline"),
    ]
}


def get_method(name: str) -> Method:
    """Look a method up by name (case-insensitive, ``_std`` accepted for ``*``)."""
    key = name.strip()
    if key in METHODS:
        return METHODS[key]
    norm = key.lower().replace("_std", "*").replace("_orig", "")
    for m in METHODS.values():
        if m.name.lower() == norm or m.analysis_file.lower() == key.lower():
            return m
    raise KeyError(f"Unknown method {name!r}. Available: {', '.join(METHODS)}")


__all__ = [
    "METHODS",
    "Method",
    "get_method",
    "simpleaddetection",
    "aamayres",
    "aamcazares",
    "aamhouze",
    "aamjimenez",
    "aamlu",
    "aammaeda",
    "aammantel",
    "aammongelli",
    "aampardey",
    "aamtaylor",
    "aamwmfb",
    "aamwrobel",
]
