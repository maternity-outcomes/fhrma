"""Method H (``aamhouze.m``).

Houze de l'Aulnoit D, Beuscart R, Brabant G, Carette L, Delcroix M.
Real-time analysis of the fetal heart rate. IEEE EMBS 1990:1994-1995.

The original is a translation of an old BASIC real-time program organised as
a state machine. This port keeps its structure (and its 1-based indexing,
through a padding element at index 0 of the internal windows) so that it can
be checked line by line against the MATLAB code.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .._matlab import setgrow
from .simple import simpleaddetection

_SMOOTH = np.array([-21, 5, 26, 41, 50, 53, 50, 41, 26, 5, -21], dtype=float)


def aamhouze(fhr, toco, simpleacc=True):
    """Houze baseline.

    With ``simpleacc=True`` (the ``H*``/"std" variant used in the FHRMA
    papers) A/D are detected with the standard simple method and the function
    returns ``(baseline, acc, dec, falseacc, falsedec)``. Otherwise the
    method's own A/D are returned: ``(baseline, acc, dec)`` (``2 x n``, s).
    """
    fhr = np.asarray(fhr, dtype=float)
    toco = np.asarray(toco, dtype=float)
    BL, accel_infor, ralen1 = _fhranalysor(fhr, toco)
    L = len(fhr)
    baseline = np.zeros(L)
    t = BL[3].astype(np.int64)  # 1-based sample times
    for i in range(BL.shape[1] - 1):
        baseline[t[i] - 1 : t[i + 1]] = np.linspace(BL[1, i], BL[1, i + 1], t[i + 1] - t[i] + 1)
    baseline[: t[2]] = BL[1, 2]
    baseline[t[-1] - 1 :] = BL[1, -1]
    if simpleacc:
        acc, dec, accb, decb = simpleaddetection(fhr, baseline)
        return baseline, acc, dec, accb, decb
    a = np.asarray(accel_infor, dtype=float)
    npair = (len(a) - 1) // 2
    acc = a[1 : 1 + 2 * npair].reshape(-1, 2).T / 4
    r = np.asarray(ralen1, dtype=float)
    npair = len(r) // 2
    dec = r[: 2 * npair].reshape(-1, 2).T / 4
    return baseline, acc, dec


def _fhranalysor(fhr, toco):
    lys = _court_lys(fhr)
    cu_state = _detect_cu(toco)
    long_lys, dc1, dc2 = _mean_rythme(fhr)
    return _baseline(lys, cu_state, long_lys, dc1, dc2)


def _smooth_first(p):
    """Initial short smoothing shared by CourtLys and DetectCu (1-based arrays)."""
    l = np.zeros(12)
    for i in range(1, 12):
        l[i] = (p[i] + p[i + 1] + p[i + 3] + p[i + 4]) / 4
        p[i + 2] = l[i]
    return l


def _short_smoothing(sig, on_step=None):
    """Common skeleton of CourtLys / DetectCu. Returns Lys (0-based list)."""
    p = np.concatenate([[np.nan], sig[:180].reshape(15, 12).mean(axis=1)])
    l = _smooth_first(p)
    a = _SMOOTH @ l[1:] / 256
    if abs(l[6] - a) > a * 0.05:
        l[6] = a
    lys = [l[6]]
    for pc in range(192, len(sig) + 1, 12):
        l[1:11] = l[2:12]
        p2 = sig[pc - 24 : pc].reshape(2, 12).mean(axis=1)
        l[11] = (l[9] + l[10] + p2[0] + p2[1]) / 4
        a = _SMOOTH @ l[1:] / 256
        if abs(l[6] - a) > a * 0.05:
            l[6] = a
        setgrow(lys, (pc - 168) // 12, l[6])
        if on_step is not None:
            on_step(pc, l)
    return lys


def _court_lys(fhr):
    return np.asarray(_short_smoothing(fhr))


def _detect_cu(toco):
    cu = SimpleNamespace(cont=0, Min_d=0.0, fin=0.0, fincu=1, debutcu=0, seuil=0.0)
    cu_state = []

    def step(pc, l):
        k = (pc - 180) // 12
        lim_a, lim_b = (6, 5) if (pc - 180) / 12 < 65 else (11, 10)
        if cu.fincu == 0:
            if 0 < cu.debutcu < lim_a:
                setgrow(cu_state, k, 1)
            if cu.debutcu > lim_b:
                setgrow(cu_state, k, 2)
        else:
            setgrow(cu_state, k, 3)
        _contraction(cu, l)

    _short_smoothing(toco, step)
    return np.asarray(cu_state, dtype=float)


def _contraction(cu, l):
    """Contraction detection state update (only the state used by CuState)."""
    b = (27 * (l[9] - l[3]) + 18 * (l[8] - l[4]) + 9 * (l[7] - l[5])) / 256
    if cu.cont == 0:
        if b > 1:
            cu.cont = 1
            cu.seuil = l[5]
            cu.debutcu = 1
            cu.fincu = 0
        return
    if cu.fin > 0 and b > 1:
        cu.seuil = l[5] - 5
        cu.Min_d = 0.0
        cu.fin = 0.0
    if b > 0:
        cu.debutcu += 1
        return
    if b < 0 and b < cu.Min_d:
        cu.Min_d = b
        cu.fin = l[6]
        return
    if b < 0 and b > cu.Min_d:
        cu.fin = cu.fin + cu.Min_d
    if cu.fin <= cu.seuil + 3:
        cu.cont = 0
        cu.Min_d = 0.0
        cu.debutcu = 0
        cu.fin = 0.0
        cu.fincu = 1


def _mean_rythme(sig):
    lc = np.concatenate([[np.nan], sig[:528].reshape(11, 48).mean(axis=1)])
    ac = _SMOOTH @ lc[1:] / 256
    dc1 = [(27 * (lc[9] - lc[3]) + 18 * (lc[8] - lc[4]) + 9 * (lc[7] - lc[5])) / 256]
    dc2 = [0.0]
    if abs(lc[6] - ac) > ac * 0.05:
        lc[6] = ac
    rcflis = [lc[6]]
    for i in range(576, len(sig) + 1, 48):
        lc[1:11] = lc[2:12]
        lc[11] = sig[i - 48 : i].mean()
        ac = _SMOOTH @ lc[1:] / 256
        k = (i - 480) // 48
        setgrow(dc1, k, (27 * (lc[9] - lc[3]) + 18 * (lc[8] - lc[4]) + 9 * (lc[7] - lc[5])) / 256)
        setgrow(dc2, k, dc1[k - 1] - dc1[(i - 528) // 48 - 1])
        if abs(lc[6] - ac) > ac * 0.05:
            lc[6] = ac
        setgrow(rcflis, k, lc[6])
    return np.asarray(rcflis), np.asarray(dc1), np.asarray(dc2)


def _one(x):
    """Prepend a padding element so that ``x[1]`` is MATLAB's ``x(1)``."""
    return np.concatenate([[np.nan], np.asarray(x, dtype=float)])


def _baseline(lys, cu_state, long_lys, dc1, dc2):
    accel = [0.0]
    ralen1 = []
    BL = []
    bl = SimpleNamespace(
        ectlissupDETECT=1.1,
        ectlisinfDETECT=1.25,
        slismoyenne=0.0,
        ect_lis=np.nan,
        ect_lis_sup=200.0,
        ect_lis_inf=60.0,
        t_lis_moy=480,
        count=[None, 2, 1, 0, 0, 0],  # 1-based
        GRILLE=np.nan,
        diff_rcf=0.0,
        t_tal=0,
        apres_RALEN=np.nan,
        DUREE_zone_residuelle=np.nan,
        DUREE_RALENV=60,
        surf_ralenV=50,
        RALEN=0,
        DUREE_RALEN=0,
        debut_RALEN_vari=0,
        RALEN_cu=0,
        surf_RALEN=0.0,
        bool_RALEN=0,
        Min_RALEN=0.0,
        aprescu=0,
        DUREE_accel=0,
        bool_accel=0,
        Max_accel=0.0,
    )
    lys = np.concatenate([lys[:65], [0.0], lys[65:]])  # FHR_Lys(66)=0 insertion
    lys1 = _one(lys)
    cu1 = _one(cu_state)
    long1 = _one(long_lys)
    dc1_1 = _one(dc1)
    dc2_1 = _one(dc2)
    nlong = len(long_lys)

    def validate():
        bl.count[2] += 1
        setgrow(ralen1, bl.count[2], bl.t_tal)
        bl.count[2] += 1

    for k in range(11, nlong + 1):
        bl.slislong = _one(long1[k - 10 : k + 1])
        bl.bclis = _one(dc1_1[k - 10 : k + 1])
        bl.bc3lis = _one(dc2_1[k - 10 : k + 1])
        bl.fenetre_rcf = _one(lys1[4 * k - 38 : 4 * k + 27])
        bl.fenetre_cu = _one(cu1[4 * k - 40 : 4 * k + 25])
        bl.t_lis_moy += 48

        # ---- decelerations (ralentissements)
        if bl.RALEN == 1:
            bl.apres_RALEN = 0
            duree_detect = 360 if bl.ect_lis * bl.ectlisinfDETECT < 4 else 240
            if (
                (bl.RALEN_cu != 1 or bl.DUREE_zone_residuelle > 240)
                and bl.DUREE_RALEN > duree_detect
                and bl.bclis[6] < 1
                and bl.bc3lis[6] < 0.5
            ):
                if bl.slislong[6] > 100:
                    if bl.surf_RALEN > 300 and (bl.fenetre_rcf[65] > (bl.ect_lis_inf - 20) or bl.Min_RALEN > 40):
                        validate()
                    _ralen_maz(bl)
                    bl.slislong[1:7] = bl.slislong[7]
                    if bl.bool_accel == 1:
                        _accelere(bl, accel)
                    _recalcul(bl)
            _ralentiss(bl, ralen1)
        elif bl.slislong[6] < bl.ect_lis_inf and bl.bclis[6] < -0.5:
            bl.RALEN = 1
            _ralentiss(bl, ralen1)

        # ---- accelerations
        if bl.bool_accel == 1:
            _accelere(bl, accel)
        elif bl.slislong[6] > bl.ect_lis_sup:
            bl.bool_accel = 1
            _accelere(bl, accel)

        # ---- adaptation of the mean rhythm to slow fluctuations
        if (
            bl.ect_lis_inf < bl.slislong[6] < bl.ect_lis_sup
            and bl.bc3lis[7] > -0.3
            and -0.3 < bl.bc3lis[8] < 0.4
            and bl.bool_RALEN == 0
        ):
            if bl.bool_accel == 1:
                _accelere(bl, accel)
            _recalcul(bl)
        if bl.slislong[6] > bl.ect_lis_sup and bl.bclis[6] > 0 and bl.RALEN == 0:
            if bl.bool_accel == 1:
                _accelere(bl, accel)
            _recalcul(bl)
        if bl.apres_RALEN == 1 and bl.bclis[6] > -1:
            bl.apres_RALEN = 0
            if bl.bool_accel == 1:
                _accelere(bl, accel)
            _recalcul(bl)

        bl.count[5] += 1
        if bl.slismoyenne > 0:
            BL.append((bl.ect_lis_sup, bl.slismoyenne, bl.ect_lis_inf, bl.t_lis_moy))
        else:
            BL.append((140.0, 140.0, 140.0, bl.t_lis_moy))
        long1[k - 10 : k + 1] = bl.slislong[1:]
        if k == nlong and bl.RALEN == 1:
            if bl.DUREE_RALEN > bl.DUREE_RALENV and bl.surf_RALEN > bl.surf_ralenV:
                validate()
    return np.array(BL, dtype=float).T, accel, ralen1


def _recalcul(bl):
    s = 0.0
    s2 = 0.0
    for v in bl.slislong[1:12]:  # sequential sums, as in the original loop
        s += v
        s2 += v**2
    # MATLAB returns a complex number for a tiny negative variance; only its
    # (zero) real part matters in later comparisons.
    bl.ect_lis = np.sqrt(max(0.0, (s2 - s**2 / 11) / 10))
    bl.slismoyenne = s / 11
    bl.ect_lis_sup = bl.slismoyenne + bl.ect_lis * bl.ectlissupDETECT
    bl.ect_lis_inf = bl.slismoyenne - bl.ect_lis * bl.ectlisinfDETECT


def _ralen_maz(bl):
    bl.RALEN = 0
    bl.bool_RALEN = 0
    bl.DUREE_RALEN = 0
    bl.surf_RALEN = 0.0
    bl.debut_RALEN_vari = 0
    bl.RALEN_cu = 0
    bl.Min_RALEN = 0.0
    bl.aprescu = 0


def _ralentiss(bl, ralen1):
    for un in range(30, 34):
        bl.GRILLE = 0 if bl.DUREE_RALEN <= 120 else 3
        r = bl.fenetre_rcf[un]
        if r < (bl.ect_lis_inf - bl.GRILLE) or (r <= bl.slismoyenne and bl.slislong[6] < (bl.ect_lis_inf - bl.GRILLE)):
            bl.bool_RALEN = 1
            if bl.DUREE_RALEN == 12:
                setgrow(ralen1, bl.count[2], bl.t_tal)
            bl.DUREE_RALEN += 12
            bl.diff_rcf = float(np.sign(bl.slismoyenne - r) * np.floor(abs(bl.slismoyenne - r) + 0.5))
            bl.Min_RALEN = max(bl.diff_rcf, bl.Min_RALEN)
            bl.surf_RALEN += bl.diff_rcf
            cu = bl.fenetre_cu[un]
            if bl.DUREE_RALEN == 12:
                if cu == 1:
                    bl.RALEN_cu = 1
                elif cu == 2:
                    bl.RALEN_cu = 2
                elif cu == 3:
                    bl.aprescu = 1
                    bl.RALEN_cu = 0
                    bl.debut_RALEN_vari = 1
            elif bl.DUREE_RALEN > 12:
                if cu == 3:
                    bl.aprescu = 1
                    if bl.RALEN_cu > 0:
                        bl.DUREE_zone_residuelle += 12
                elif cu < 3:
                    if bl.aprescu == 1:
                        if bl.debut_RALEN_vari == 1:
                            if bl.DUREE_RALEN < 180:
                                bl.RALEN_cu = 1
                                bl.debut_RALEN_vari = 0
                                bl.aprescu = 0
                        elif bl.debut_RALEN_vari == 0:
                            bl.DUREE_zone_residuelle = 0
                            bl.debut_RALEN_vari = 1
                            bl.RALEN_cu = 0
            bl.t_tal = bl.t_lis_moy + 12 * (un - 33)
        else:
            if bl.bool_RALEN == 1:
                if bl.DUREE_RALEN > bl.DUREE_RALENV and bl.surf_RALEN > bl.surf_ralenV:
                    bl.count[2] += 1
                    setgrow(ralen1, bl.count[2], bl.t_tal)
                    bl.count[2] += 1
                _ralen_maz(bl)
                bl.DUREE_zone_residuelle = 0
                bl.apres_RALEN = 1
                bl.slislong[1:7] = bl.slislong[7]
            return


def _accelere(bl, accel):
    for un in range(30, 34):
        r = bl.fenetre_rcf[un]
        if r > bl.ect_lis_sup or (r > bl.slismoyenne and bl.slislong[6] > bl.ect_lis_sup):
            if bl.DUREE_accel == 12:
                setgrow(accel, bl.count[1], bl.t_tal)  # start of an acceleration
            bl.DUREE_accel += 12
            bl.diff_rcf = r - bl.slismoyenne
            bl.Max_accel = max(bl.Max_accel, bl.diff_rcf)
            bl.t_tal = bl.t_lis_moy + 12 * (un - 33)
        elif bl.slislong[6] < bl.ect_lis_sup:
            if bl.Max_accel > 3 * bl.ect_lis and bl.Max_accel > 5:
                bl.count[1] += 1
                setgrow(accel, bl.count[1], bl.t_tal)  # end of an acceleration
                bl.count[1] += 1
            elif bl.Max_accel > 1.5 * bl.ect_lis and bl.Max_accel > 5:
                accel[0] += 1  # validated oscillation
            bl.DUREE_accel = 0
            bl.bool_accel = 0
            bl.Max_accel = 0.0
            return
