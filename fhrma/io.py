"""Reading and writing FHR recordings (``fhropen.m`` / ``fhrsave.m``).

Supported formats
-----------------
``.fhr`` / ``.rcf``
    uint32 timestamp, then per sample: 2 x uint16 (FHR1*4, FHR2*4), uint8 TOCO*2,
    uint8 unused.
``.fhrm`` / ``.rcfm``
    uint32 timestamp, then per sample: 3 x uint16 (FHR1*4, FHR2*4, MHR*4),
    uint8 TOCO*2, uint8 quality/sensor flags.
``.dat`` (Physionet CTU-UHB)
    per sample 2 x uint16 (FHR*100, TOCO*100), no header.

All signals are sampled at 4 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FS = 4  # sampling rate in Hz
SAMPLES_PER_MIN = 240


@dataclass
class Recording:
    """A CTG recording.

    Attributes mirror the outputs of MATLAB ``fhropen``:
    ``[FHR1, FHR2, MHR, TOCO, timestamp, infos]``.
    """

    fhr1: np.ndarray
    fhr2: np.ndarray
    mhr: np.ndarray
    toco: np.ndarray
    timestamp: int = 0
    infos: dict | None = None
    filename: str | None = field(default=None, repr=False)

    def __iter__(self):
        # allows ``fhr1, fhr2, mhr, toco, ts, infos = fhropen(path)``
        return iter((self.fhr1, self.fhr2, self.mhr, self.toco, self.timestamp, self.infos))

    def __len__(self):
        return len(self.fhr1)


_INFO_BITS = ("Q1", "isECG1", "Q2", "isECG2", "Qm", "isTOCOMHR", "isIUP")


def fhropen(filename) -> Recording:
    """Open a ``.fhr``, ``.fhrm``, ``.rcf``, ``.rcfm`` or ``.dat`` file."""
    path = Path(filename)
    raw = path.read_bytes()
    name = path.name.lower()
    infos = None

    if name.endswith(".dat"):
        n = len(raw) // 4
        data = np.frombuffer(raw[: n * 4], dtype="<u2").reshape(n, 2).astype(float) / 100
        fhr1 = data[:, 0].copy()
        toco = data[:, 1].copy()
        fhr2 = np.zeros_like(fhr1)
        mhr = np.zeros_like(fhr1)
        timestamp = 0
    elif name.endswith((".fhr", ".rcf")):
        timestamp = int(np.frombuffer(raw[:4], dtype="<u4")[0])
        body = raw[4:]
        n = len(body) // 6
        rec = np.frombuffer(body[: n * 6], dtype=np.dtype([("f1", "<u2"), ("f2", "<u2"), ("toco", "u1"), ("x", "u1")]))
        fhr1 = rec["f1"].astype(float) / 4
        fhr2 = rec["f2"].astype(float) / 4
        toco = rec["toco"].astype(float) / 2
        mhr = np.zeros_like(fhr1)
    elif name.endswith((".fhrm", ".rcfm")):
        timestamp = int(np.frombuffer(raw[:4], dtype="<u4")[0])
        body = raw[4:]
        n = len(body) // 8
        rec = np.frombuffer(
            body[: n * 8],
            dtype=np.dtype([("f1", "<u2"), ("f2", "<u2"), ("m", "<u2"), ("toco", "u1"), ("q", "u1")]),
        )
        fhr1 = rec["f1"].astype(float) / 4
        fhr2 = rec["f2"].astype(float) / 4
        mhr = rec["m"].astype(float) / 4
        toco = rec["toco"].astype(float) / 2
        q = rec["q"].astype(np.uint8)
        infos = {key: ((q >> bit) & 1).astype(bool) for bit, key in enumerate(_INFO_BITS)}
    else:
        raise ValueError(f"Unsupported file extension: {path.suffix}")

    return Recording(fhr1, fhr2, mhr, toco, timestamp, infos, filename=str(path))


def fhrsave(filename, fhr1, fhr2, mhr, toco, timestamp=0, infos=None, fhri=None, baseline=None):
    """Save a recording in the binary ``.fhr``/``.fhrm`` layout.

    If ``mhr`` is ``None`` or empty the ``.fhr`` layout (no MHR) is used.
    If ``fhri`` and ``baseline`` are given they are appended to each sample
    (as in MATLAB ``fhrsave`` with 9 arguments).
    """
    fhr1 = np.asarray(fhr1, dtype=float)
    n = len(fhr1)
    q = np.zeros(n, dtype=np.uint8)
    if infos:
        for bit, key in enumerate(_INFO_BITS):
            q |= (np.asarray(infos[key]).astype(np.uint8) & 1) << bit

    def u16(v):
        return np.clip(np.floor(np.asarray(v, dtype=float) * 4 + 0.5), 0, 65535).astype("<u2")

    def u8(v):
        return np.clip(np.floor(np.asarray(v, dtype=float) + 0.5), 0, 255).astype("u1")

    fields = [("f1", "<u2"), ("f2", "<u2")]
    has_mhr = mhr is not None and len(mhr) > 0
    if has_mhr:
        fields.append(("m", "<u2"))
    fields += [("toco", "u1"), ("q", "u1")]
    has_extra = fhri is not None and baseline is not None
    if has_extra:
        fields += [("fhri", "<u2"), ("bl", "<u2")]
    rec = np.zeros(n, dtype=np.dtype(fields))
    rec["f1"] = u16(fhr1)
    rec["f2"] = u16(fhr2)
    if has_mhr:
        rec["m"] = u16(mhr)
    rec["toco"] = u8(np.asarray(toco, dtype=float) * 2)
    rec["q"] = q
    if has_extra:
        rec["fhri"] = u16(fhri)
        rec["bl"] = u16(baseline)
    with open(filename, "wb") as f:
        f.write(np.array([timestamp], dtype="<u4").tobytes())
        f.write(rec.tobytes())
