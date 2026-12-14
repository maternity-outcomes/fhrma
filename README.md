# fhrma — Fetal Heart Rate Morphological Analysis (Python)

A Python port of the [FHRMA MATLAB toolbox](https://github.com/utsb-fmm/FHRMA)
by S. Boudet et al. It provides:

- **I/O** for `.fhr`, `.fhrm`, `.rcf`, `.rcfm` and CTU-UHB `.dat` recordings (`fhropen`, `fhrsave`)
- **Preprocessing**: merging of channels, removal of aberrant/short segments, interpolation (`preprocess`)
- **12 baseline + acceleration/deceleration methods**, including WMFB (the current best)
- **False-signal detection** with the FSDop / FSMHR / FSScalp deep-learning models (pure NumPy inference, no TensorFlow)
- **Evaluation** against the expert consensus (MADI, SI, F-measures…) and of FS models
- **Plots** (matplotlib) and a **command line tool**

Signals are sampled at 4 Hz; missing signal is coded 0.

## Installation

```bash
pip install fhrma              # NumPy + SciPy only
pip install "fhrma[plot]"      # + matplotlib for fhrma.plot
```

This installs the package, the FS model weights and the `fhrma` command.
The datasets (~440 MB) are not on PyPI: clone the
[repository](https://github.com/maternity-outcomes/fhrma) for `data/`, then
point to it with `FHRMA_DATA` or `root=` / `--root` (or work from the clone,
where it is found automatically).

To work from a clone (tests, notebooks, development):

```bash
git clone https://github.com/maternity-outcomes/fhrma.git
cd fhrma
pip install -e ".[examples,test]"
```

The notebook `analyse_all_methods.ipynb` loads a recording, runs every
method, and compares them with the expert consensus.

## Quick start

```python
import numpy as np
import fhrma

# Full pipeline, as FHRMA.m: false signals removed, WMFB baseline, A/D, contractions
a = fhrma.analyse_file("data/Examples/Example 4 Doppler stage 2 at min 360.fhrm", stage2_start_min=360)
a.baseline, a.accelerations, a.decelerations, a.contractions

from fhrma.plot import plot_analysis
plot_analysis(a, start_min=300, duration_min=60).savefig("ctg.png")

# Step by step
rec = fhrma.fhropen("data/FHRMAdataset/traindata/train01.fhr")
fhri, fhr, toco, d, f = fhrma.preprocess(rec.fhr1, rec.fhr2, rec.toco)
baseline, acc, dec, false_acc, false_dec = fhrma.aamwmfb(fhri)

# Any method, with a uniform signature
bl, acc, dec = fhrma.METHODS["Mantel*"](fhri, fhr0=np.nan_to_num(fhr), toco=toco)

# False signals (is_stage2: per-sample 0/1 second-stage indicator)
is_stage2 = np.zeros(len(rec.fhr1))
p_fhr, p_mhr, fhr_true, mhr_true = fhrma.FalseSigDetectDopMHR(rec.fhr1, rec.mhr, is_stage2)
```

### Command line

```bash
fhrma methods
fhrma analyse "data/Examples/Example 4 Doppler stage 2 at min 360.fhrm" --stage2 360 --plot ctg.png
fhrma evaluate WMFB --subset train
fhrma evaluate data/FHRMAdataset/analyses/WMFB_orig.mat
fhrma fs-eval FSDop DopMHRVal --stage 1
```

## Project layout and data

This folder is self-contained: code, data, the example notebook and tests.

```
fhrma-python/
├── fhrma/                the package (model weights in fhrma/models/)
├── data/
│   ├── FHRMAdataset/     156 recordings, expert consensus, saved MATLAB analyses
│   ├── FSdataset/        false-signal dataset and expert annotations
│   ├── Examples/         example .fhrm recordings
│   └── MyFSDopMethodAnalysis.mat   FSDop probabilities computed by MATLAB
├── training/             original Python/Keras notebooks used to train the FS models
├── tests/
├── analyse_all_methods.ipynb   example: every method on one recording
└── requirements.txt
```

`fhrma.datasets`, `evaluateaam` and the CLI read the datasets (~440 MB) from
`data/` next to the `fhrma/` package. To use data stored elsewhere, pass
`root=` / `--root` or set `FHRMA_DATA`.

## Conventions (same as MATLAB)

- Event tables ("accidents") keep the MATLAB layout: **one column per event**,
  rows `[start; end(; peak)]`, **in seconds**. Expert annotations and saved
  analyses use `n x 2` arrays in **minutes**, as in the `.mat` files.
- `preprocess` and `interpolFHR(..., return_bounds=True)` return **0-based**
  first/last sample indices.
- Function names follow the MATLAB toolbox (`aamwmfb`, `aammantel`, …) so the
  [wiki](https://github.com/utsb-fmm/FHRMA/wiki) and papers map directly.

| MATLAB | Python |
|---|---|
| `fhropen`, `fhrsave` | `fhrma.fhropen` (returns a `Recording`, unpackable), `fhrma.fhrsave` |
| `preprocess`, `interpolFHR`, `removesmallpart`, … | `fhrma.preprocessing` |
| `aam*.m`, `simpleaddetection` | `fhrma.methods` (registry: `METHODS`) |
| `FalseSigDetectDopMHR`, `FalseSigDetectScalp` | `fhrma.falsesig` |
| `statscompare`, `evaluateaam` | `fhrma.evaluation` |
| `EvalFSForDataset` | `fhrma.fs_evaluation.eval_fs_for_dataset` |
| `FHRMA.m` | `fhrma.analyse_file` / `fhrma.analyse` |
| `fhrplot`, `fhrmorpho`, `FSDopGUI`, … (GUIs) | `fhrma.plot` (static figures only) |

## Fidelity to the MATLAB code

MATLAB built-ins whose exact behaviour matters were re-implemented in
`fhrma/_matlab.py`: `round` (halves away from zero), `filtfilt` padding,
`interp` (its Oetken–Parks–Schüssler filter), `decimate`, `spline`, `std`.
Quirks of the original code that affect results were kept and are commented
(e.g. `sum` of a single-row matrix in Lu's method and in `accMatch`, the
`all(x)<0` test in Pardey's method).

Checked against the MATLAB results distributed in `data/FHRMAdataset/analyses`
on all 156 recordings:

| Method | Baseline max. abs. difference | Identical A/D events |
|---|---|---|
| Ayres*, Houze*, Jimenez(*), Lu*, Maeda*, Mantel(*), Mongelli*, Pardey*, Taylor(*), Wrobel* | < 1e-6 bpm | 156/156 |
| Cazares / Cazares* | < 1e-9 bpm | 152/156, 148/156 (a boundary moved by a few samples on exact-threshold ties) |
| WMFB | median 1e-4 bpm (max 0.5 bpm on a few files) | 156/156 |

WMFB's small residual comes from order-8 IIR filter coefficients that differ
in the last digits between MATLAB and SciPy and are amplified locally by the
weighted median. False-signal probabilities match MATLAB to ~1e-5 (MATLAB
computes in single precision because the weights are stored as float32).

Notes:
- In the distributed data, the contents of `C_orig.mat` and `C_std.mat` are
  swapped with respect to their names (`C_orig.mat` holds Cazares with the
  simple A/D detection).
- The interactive annotation GUIs are not ported; `fhrma.plot` gives read-only figures.
- The notebooks used to train the FS models are in `training/` (copied from
  `FS training python sources/` of the original repository).

## Tests

```bash
pytest
```

Regression tests compare against the MATLAB results in `data/`; they are skipped if the data folder is missing.

## Citation and licence

GPL-3.0-or-later, like the original toolbox. Please cite the papers listed in
the original README: [4] for the toolbox, [1] for the morphological analysis,
[3] for the FHRMA dataset, [5] for WMFB, [6] for false-signal detection.
