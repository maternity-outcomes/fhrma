"""Tests for the fhrma package.

Regression tests compare against the MATLAB results shipped with the FHRMA
repository (``FHRMAdataset/analyses/*.mat``, ``MyFSDopMethodAnalysis.mat``).
They use the project's ``data/`` folder (or ``FHRMA_DATA``) and are skipped
when the datasets cannot be found.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

import fhrma
from fhrma import _matlab as M
from fhrma.datasets import find_root, fhrma_file_path, fs_file_path, load_expert_analyses, load_fs_annotations
from fhrma.evaluation import statscompare
from fhrma.fs_evaluation import auc
from fhrma.methods import METHODS

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data"


def _root():
    try:
        return find_root(os.environ.get("FHRMA_DATA") or DEFAULT_ROOT)
    except FileNotFoundError:
        return None


ROOT = _root()
needs_data = pytest.mark.skipif(
    ROOT is None or not (ROOT / "FHRMAdataset").is_dir(), reason="FHRMA datasets not available"
)


# ----------------------------------------------------------------- unit tests
def test_mround_half_away_from_zero():
    assert M.mround(2.5) == 3 and M.mround(-2.5) == -3 and M.mround(0.5) == 1


def test_interp_passes_through_samples():
    x = np.random.default_rng(0).normal(size=60)
    y = M.interp(x, 24)
    assert len(y) == 60 * 24
    np.testing.assert_allclose(y[::24], x, atol=1e-9)


def test_decimate_length():
    assert len(M.decimate(np.arange(1000.0), 24)) == int(np.ceil(1000 / 24))


def test_interpolfhr():
    x = np.array([0, 0, 120, 0, 0, 130, 0, np.nan, 140, 0], dtype=float)
    y, d, f = fhrma.interpolFHR(x, return_bounds=True)
    np.testing.assert_allclose(y, [120, 120, 120, 123.33333333, 126.66666667, 130, 133.33333333, 136.66666667, 140, 140])
    assert (d, f) == (2, 8)


def test_startendlist():
    from fhrma.preprocessing import startendlist

    np.testing.assert_array_equal(startendlist([0, 1, 1, 0, 1]), [[2, 5], [3, 5]])


def test_avgwin_matches_naive():
    from fhrma.preprocessing import avgwin

    x = np.random.default_rng(1).normal(size=50)
    naive = [x[max(0, i - 3) : i + 4].mean() for i in range(50)]
    np.testing.assert_allclose(avgwin(x, 3), naive)


def test_io_roundtrip(tmp_path):
    n = 100
    rng = np.random.default_rng(2)
    fhr1 = np.round(rng.uniform(100, 160, n) * 4) / 4
    fhr2 = np.zeros(n)
    mhr = np.round(rng.uniform(70, 90, n) * 4) / 4
    toco = np.round(rng.uniform(0, 100, n) * 2) / 2
    infos = {k: rng.integers(0, 2, n).astype(bool) for k in ("Q1", "isECG1", "Q2", "isECG2", "Qm", "isTOCOMHR", "isIUP")}
    p = tmp_path / "x.fhrm"
    fhrma.fhrsave(p, fhr1, fhr2, mhr, toco, 1234, infos)
    r = fhrma.fhropen(p)
    np.testing.assert_array_equal(r.fhr1, fhr1)
    np.testing.assert_array_equal(r.mhr, mhr)
    np.testing.assert_array_equal(r.toco, toco)
    assert r.timestamp == 1234
    for k, v in infos.items():
        np.testing.assert_array_equal(r.infos[k], v)
    p = tmp_path / "x.fhr"
    fhrma.fhrsave(p, fhr1, fhr2, None, toco, 7)
    r = fhrma.fhropen(p)
    np.testing.assert_array_equal(r.fhr1, fhr1)
    np.testing.assert_array_equal(r.toco, toco)


def test_simpleaddetection_finds_acceleration():
    fhr = np.full(4 * 600, 140.0)
    fhr[1000:1200] = 160  # 50 s, +20 bpm
    acc, dec, _, _ = fhrma.simpleaddetection(fhr, np.full_like(fhr, 140.5))
    assert acc.shape[1] == 1 and dec.shape[1] == 0
    assert acc[0, 0] <= 1000 / 4 and acc[1, 0] > 1200 / 4


def test_statscompare_identical_analyses():
    rng = np.random.default_rng(3)
    fhr = 140 + rng.normal(0, 3, 4 * 1200)
    bl = np.full_like(fhr, 140.0)
    acc = np.array([[5.0, 6.0]])
    dec = np.array([[10.0, 11.0]])
    s = statscompare(fhr, bl, bl, (acc, dec), (acc, dec), np.zeros((0, 2)))
    assert s["MADI"] == 0 and s["RMSD_bpm"] == 0
    assert s["Acc_Match"] == 1 and s["Dec_Match"] == 1 and s["Acc_Only_1"] == 0


def test_auc():
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


@pytest.mark.parametrize("name", list(METHODS))
def test_methods_run_on_synthetic(name):
    rng = np.random.default_rng(4)
    t = np.arange(4 * 60 * 40) / 240
    fhr = 140 + 5 * np.sin(2 * np.pi * t / 3) + rng.normal(0, 2, t.size)
    fhr = np.round(fhr * 4) / 4
    toco = 20 + 30 * np.clip(np.sin(2 * np.pi * t / 3), 0, None)
    bl, acc, dec = METHODS[name](fhr, fhr.copy(), toco)
    assert len(bl) == len(fhr)
    assert np.all(np.isfinite(bl[: len(fhr) - 100]))
    assert acc.shape[0] >= 2 and dec.shape[0] >= 2


# ------------------------------------------------- regression against MATLAB
# Files chosen to cover the test and training sets.
REG_FILES = ["test01.fhr", "test02.fhr", "test30.fhr", "test70.fhr", "train06.fhr", "train31.fhr", "train50.fhr"]
# C_orig/C_std contents are swapped w.r.t. their names in the distributed data.
REF_FILE = {"Cazares": "C_std", "Cazares*": "C_orig"}
# Baseline tolerance (bpm). WMFB uses order-8 IIR filters whose coefficients
# differ slightly between MATLAB and SciPy.
TOL = {"WMFB": 0.2}


@pytest.fixture(scope="module")
def prepared():
    exp = {e["filename"]: e for e in load_expert_analyses(ROOT)}
    out = {}
    for fn in REG_FILES:
        rec = fhrma.fhropen(fhrma_file_path(fn, ROOT))
        fhri, fhr, toco, _, _ = fhrma.preprocess(rec.fhr1, rec.fhr2, rec.toco, exp[fn]["unreliableSignal"])
        out[fn] = (fhri, np.nan_to_num(fhr), toco)
    return out


def _events(a):
    return {tuple(x) for x in np.round(np.asarray(a, float).reshape(-1, 2) * 240).astype(int).tolist()}


@needs_data
@pytest.mark.parametrize("name", list(METHODS))
def test_methods_match_matlab(name, prepared):
    m = METHODS[name]
    ref = sio.loadmat(ROOT / "FHRMAdataset" / "analyses" / f"{REF_FILE.get(name, m.analysis_file)}.mat", squeeze_me=True)["data"]
    ref = {str(r["filename"]): r for r in ref}
    n_same_events = 0
    for fn, (fhri, fhr0, toco) in prepared.items():
        bl, acc, dec = m(fhri, fhr0, toco)
        r = ref[fn]
        np.testing.assert_allclose(bl, np.asarray(r["baseline"], float), atol=TOL.get(name, 1e-6), rtol=0)
        same = _events(acc[:2].T / 60) == _events(r["accelerations"]) and _events(dec[:2].T / 60) == _events(r["decelerations"])
        n_same_events += same
    # Rare exact-threshold ties can move one event boundary by a sample.
    assert n_same_events >= len(prepared) - 1


@needs_data
def test_fsdop_matches_matlab():
    P = sio.loadmat(ROOT / "MyFSDopMethodAnalysis.mat", squeeze_me=True)["PDop"]
    ref = {str(r[0]): np.asarray(r[1], float) for r in P}
    db = {d["filename"]: d for d in load_fs_annotations(ROOT)}
    for fn in ["DopMHRTestCP0016.fhrm", "DopMHRTestDbS0003.fhrm"]:
        rec = fhrma.fhropen(fs_file_path(fn, ROOT))
        from fhrma.datasets import stage2_vector

        s2 = db[fn]["Stage2_Start"]
        p, _, _, _ = fhrma.FalseSigDetectDopMHR(rec.fhr1, rec.mhr, stage2_vector(None if isinstance(s2, str) else s2, len(rec.fhr1)))
        # MATLAB ran the network in single precision (float32 weights)
        np.testing.assert_allclose(p, ref[fn], atol=1e-4)


@needs_data
def test_fsscalp_runs():
    db = [d for d in load_fs_annotations(ROOT, "ScalpVal")][:1]
    rec = fhrma.fhropen(fs_file_path(db[0]["filename"], ROOT))
    p, true, _ = fhrma.FalseSigDetectScalp(rec.fhr2)
    assert p.shape == rec.fhr2.shape and np.all((p >= 0) & (p <= 1))


@needs_data
def test_evaluate_saved_equals_live():
    from fhrma.evaluation import evaluateaam

    base = load_expert_analyses(ROOT, "train")[:3]
    live = evaluateaam("Jimenez*", base, root=ROOT)
    saved = evaluateaam(str(ROOT / "FHRMAdataset" / "analyses" / "J_std.mat"), base, root=ROOT)
    for a, b in zip(live, saved):
        assert a["MADI"] == pytest.approx(b["MADI"], abs=1e-9)
        assert a["Dec_Match"] == b["Dec_Match"]
