"""Access to the FHRMA and FS datasets.

The datasets ship in the project's ``data/`` folder (``data/FHRMAdataset``,
``data/FSdataset``, ``data/Examples``), next to the ``fhrma/`` package
directory. The data folder is found, in this order, from the ``root``
argument, the ``FHRMA_DATA`` environment variable, the project ``data/``
folder, then the current directory and its parents (each also checked for a
``data/`` sub-folder).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io as sio

__all__ = [
    "find_root",
    "load_expert_analyses",
    "load_saved_analysis",
    "load_fs_annotations",
    "fhrma_file_path",
    "fs_file_path",
    "stage2_vector",
]


# ``data/`` next to the ``fhrma/`` package directory
PROJECT_DATA = Path(__file__).resolve().parents[1] / "data"


def _has_data(p: Path) -> bool:
    return (p / "FHRMAdataset").is_dir() or (p / "FSdataset").is_dir()


def find_root(root=None) -> Path:
    """Locate the data folder holding ``FHRMAdataset`` / ``FSdataset``."""
    if root is not None:
        return Path(root)
    env = os.environ.get("FHRMA_DATA")
    if env:
        return Path(env)
    if _has_data(PROJECT_DATA):
        return PROJECT_DATA
    here = Path.cwd()
    for p in [here, *here.parents]:
        for cand in (p, p / "data"):
            if _has_data(cand):
                return cand
    raise FileNotFoundError(
        "FHRMA datasets not found: pass root=... or set the FHRMA_DATA environment variable "
        "to the folder containing FHRMAdataset/ and FSdataset/ (the project's data/ folder)."
    )


def _periods(x):
    a = np.asarray(x, dtype=float)
    return a.reshape(-1, 2) if a.size else np.zeros((0, 2))


def _scalar(x):
    a = np.asarray(x)
    if a.size == 0:
        return None
    if a.dtype.kind in "US":
        return str(a)
    return a.item() if a.size == 1 else a


@lru_cache(maxsize=4)
def _load_expert(root: str):
    data = sio.loadmat(Path(root) / "FHRMAdataset" / "analyses" / "expertAnalyses.mat", squeeze_me=True)["data"]
    out = []
    for e in np.atleast_1d(data):
        bl = np.asarray(e["baseline"], dtype=float).ravel()
        pts = np.asarray(e["expertPts"], dtype=float)
        out.append(
            {
                "filename": str(e["filename"]),
                "expertPts": pts.reshape(2, -1) if pts.size else np.zeros((2, 0)),
                "trainingData": int(_scalar(e["trainingData"]) or 0),
                "baseline": bl,
                "accelerations": _periods(e["accelerations"]),
                "decelerations": _periods(e["decelerations"]),
                "overshoots": _periods(e["overshoots"]),
                "unreliableSignal": _periods(e["unreliableSignal"]),
                "notToAnalyse": _periods(e["notToAnalyse"]),
            }
        )
    return out


def load_expert_analyses(root=None, subset=None):
    """Expert consensus analyses of the FHRMA dataset (``expertAnalyses.mat``).

    Each entry is a dict with ``filename``, ``baseline`` (4 Hz), and periods
    (``n x 2``, minutes) for ``accelerations``, ``decelerations``,
    ``overshoots``, ``unreliableSignal`` and ``notToAnalyse``.
    ``subset`` may be ``"train"`` (``trainingData == 1``), ``"test"`` or ``None``.
    """
    data = _load_expert(str(find_root(root)))
    if subset == "train":
        return [d for d in data if d["trainingData"] == 1]
    if subset == "test":
        return [d for d in data if d["trainingData"] == 0]
    return list(data)


def load_saved_analysis(name_or_path, root=None):
    """Load a saved method analysis (e.g. ``"WMFB_orig"`` or a ``.mat`` path).

    Returns a dict ``filename -> {"baseline", "accelerations", "decelerations"}``
    with periods in minutes. Note: in the distributed dataset the contents of
    ``C_orig.mat`` and ``C_std.mat`` are swapped with respect to their names.
    """
    p = Path(name_or_path)
    if p.suffix != ".mat":
        p = find_root(root) / "FHRMAdataset" / "analyses" / f"{name_or_path}.mat"
    data = sio.loadmat(p, squeeze_me=True)["data"]
    return {
        str(e["filename"]): {
            "baseline": np.asarray(e["baseline"], dtype=float).ravel(),
            "accelerations": _periods(e["accelerations"]),
            "decelerations": _periods(e["decelerations"]),
        }
        for e in np.atleast_1d(data)
    }


def fhrma_file_path(filename, root=None) -> Path:
    """Path of a ``trainNN.fhr`` / ``testNN.fhr`` file of the FHRMA dataset."""
    r = find_root(root) / "FHRMAdataset"
    for sub in ("traindata", "testdata"):
        p = r / sub / filename
        if p.exists():
            return p
    raise FileNotFoundError(filename)


@lru_cache(maxsize=4)
def _load_fs(root: str):
    DB = sio.loadmat(Path(root) / "FSdataset" / "expertAnnotations.mat", squeeze_me=True)["DB"]
    out = []
    for d in np.atleast_1d(DB):
        out.append(
            {
                "filename": str(d["filename"]),
                "dataset": str(d["dataset"]),
                "TS_FHR": _periods(d["TS_FHR"]),
                "FS_FHR": _periods(d["FS_FHR"]),
                "TS_MHR": _periods(d["TS_MHR"]),
                "FS_MHR": _periods(d["FS_MHR"]),
                "Stage2_Start": _scalar(d["Stage2_Start"]),
                "Comment": str(d["Comment"]) if np.asarray(d["Comment"]).size else "",
            }
        )
    return out


def load_fs_annotations(root=None, dataset=None):
    """Expert false-signal annotations (``FSdataset/expertAnnotations.mat``).

    ``TS_*``/``FS_*`` periods are in samples (1-based, 4 Hz). ``Stage2_Start``
    is a 1-based sample index, ``None`` (no second stage) or ``"Antepartum"``.
    ``dataset`` filters on the dataset name (e.g. ``"DopMHRTrain"``); a
    substring such as ``"Dop"`` selects all matching datasets.
    """
    db = _load_fs(str(find_root(root)))
    if dataset is None:
        return list(db)
    exact = [d for d in db if d["dataset"] == dataset]
    return exact if exact else [d for d in db if dataset in d["dataset"]]


@lru_cache(maxsize=4)
def _fs_index(root: str):
    base = Path(root) / "FSdataset"
    return {p.name: p for p in base.rglob("*") if p.is_file()}


def fs_file_path(filename, root=None) -> Path:
    """Path of a recording of the FS dataset."""
    idx = _fs_index(str(find_root(root)))
    if filename not in idx:
        raise FileNotFoundError(filename)
    return idx[filename]


def stage2_vector(stage2_start, n):
    """Per-sample 0/1 second-stage indicator from a 1-based start sample."""
    v = np.zeros(n)
    if stage2_start is not None and not isinstance(stage2_start, str):
        s = float(stage2_start)
        if not np.isnan(s):
            v[max(int(round(s)) - 1, 0) :] = 1
    return v
