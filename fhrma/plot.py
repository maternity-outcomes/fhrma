"""Static CTG plots with matplotlib (replaces the interactive MATLAB viewers).

The MATLAB toolbox ships interactive annotation GUIs (``fhrplot``,
``fhrmorpho``, ``FSDopGUI``...). This module offers read-only figures of the
same content: FHR/MHR channels, baseline, accelerations/decelerations and
TOCO with detected contractions. Requires ``matplotlib``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["plot_ctg", "plot_analysis"]

# Categorical slots in fixed order (validated reference palette)
_BLUE, _ORANGE, _AQUA, _MAGENTA = "#257de0", "#f47230", "#00b894", "#ee7fac"
_TEXT, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


def _masked(x):
    x = np.asarray(x, dtype=float).copy()
    x[x <= 0] = np.nan
    return x


def _shade(ax, t, top, bottom, events, color, label):
    first = True
    for j in range(np.asarray(events).shape[1] if np.size(events) else 0):
        a, b = int(round(events[0, j] * 4)), int(round(events[1, j] * 4))
        ax.fill_between(t[a:b], bottom[a:b], top[a:b], color=color, alpha=0.35, linewidth=0,
                        label=label if first else None)  # fmt: skip
        first = False


def plot_ctg(fhr=None, toco=None, baseline=None, accelerations=None, decelerations=None, mhr=None,
             fhr2=None, contractions=None, title=None, start_min=0.0, duration_min=None, fhri=None,
             fig=None):  # fmt: skip
    """Plot a CTG.

    Signals at 4 Hz (0 = missing). ``accelerations``/``decelerations``/
    ``contractions`` are MATLAB-layout tables (rows start/end in seconds).
    ``start_min``/``duration_min`` select the displayed window.
    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    n = len(next(x for x in (fhr, fhri, toco, mhr) if x is not None))
    t = np.arange(n) / 240
    if fig is None:
        fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    axt = fig.add_subplot(gs[1], sharex=ax)

    if fhr is not None:
        ax.plot(t, _masked(fhr), color=_BLUE, lw=1, label="FHR")
    if fhr2 is not None and np.any(np.asarray(fhr2) > 0):
        ax.plot(t, _masked(fhr2), color=_AQUA, lw=1, label="FHR2")
    if mhr is not None and np.any(np.asarray(mhr) > 0):
        ax.plot(t, _masked(mhr), color=_MAGENTA, lw=1, label="MHR")
    if baseline is not None:
        bl = np.asarray(baseline, dtype=float)[:n]
        ax.plot(t, bl, color=_TEXT, lw=2, label="Baseline")
        ref = np.asarray(fhri if fhri is not None else fhr, dtype=float)[:n]
        if accelerations is not None:
            _shade(ax, t, ref, bl, accelerations, _AQUA, "Acceleration")
        if decelerations is not None:
            _shade(ax, t, bl, ref, decelerations, _ORANGE, "Deceleration")
    ax.set_ylim(50, 210)
    ax.set_yticks(range(60, 211, 20))
    ax.set_ylabel("bpm", color=_MUTED)
    ax.legend(loc="upper right", ncol=6, frameon=False, fontsize=9)
    if title:
        ax.set_title(title, color=_TEXT, loc="left")

    if toco is not None:
        axt.plot(t, np.asarray(toco, dtype=float), color=_MUTED, lw=1)
        if contractions is not None and np.size(contractions):
            c = np.asarray(contractions)
            for j in range(c.shape[1]):
                axt.axvspan(c[0, j] / 60, c[1, j] / 60, color=_BLUE, alpha=0.15, lw=0)
    axt.set_ylim(0, 100)
    axt.set_ylabel("TOCO", color=_MUTED)
    axt.set_xlabel("time (min)", color=_MUTED)

    for a in (ax, axt):
        a.grid(True, color=_GRID, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=_MUTED, labelsize=9)
    plt.setp(ax.get_xticklabels(), visible=False)
    end = t[-1] if duration_min is None else start_min + duration_min
    ax.set_xlim(start_min, end)
    return fig


def plot_analysis(analysis, start_min=0.0, duration_min=None, title=None):
    """Plot the result of :func:`fhrma.pipeline.analyse`."""
    rec = analysis.recording
    return plot_ctg(
        fhr=analysis.fhr,
        fhri=analysis.fhri,
        toco=rec.toco,
        baseline=analysis.baseline,
        accelerations=analysis.accelerations,
        decelerations=analysis.decelerations,
        mhr=analysis.mhr_true,
        contractions=analysis.contractions,
        title=title or (f"FHRMA - {rec.filename}" if rec.filename else "FHRMA"),
        start_min=start_min,
        duration_min=duration_min,
    )
