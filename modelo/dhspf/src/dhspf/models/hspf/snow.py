"""PERLND/IMPLND ATEMP + SNOW -- differentiable PyTorch port.

Source converted
----------------
HSPsquared ``src/hsp2/hsp2/ATEMP.py`` (``_atemp_``) and ``SNOW.py``
(``_snow_``, ``vapor``) -- RESPEC, LGPL2; ports of HSPF HPERAIR / HPERSNO.

Equations
---------
HSPF User Manual, Module Section ATEMP (eq. 1) and SNOW 4.2(1).2:
METEOR (eqs. 4-6), EFFPRC, COMPAC, SNOWEV, HEXCHR (+ ALBEDO), COOLER, WARMUP,
MELTER, LIQUID, ICING, GMELT. The degree-day option (SNOPFG = 1, KMELT,
TBASE) is implemented exactly as in HSP2; it is NOT documented in the manual
version held in the project (verify against HSPF >= 12.2 documentation).

Conventions (same as pwater.py)
-------------------------------
* tensors [ngrid, nmul]; English units: inches (water), deg F, langleys/ivl
  (SOLRAD), miles/ivl (WINMOV), DELT in minutes.
* calendar flags that are identical for all basins (HRFG, HR6IND, summer
  season) are Python bools per step, so they use plain ``if`` (exact).
* HSP2 branches kept exact with ``torch.where``; unsafe expressions in the
  non-selected branch are guarded (double-where).
* NaN sentinels of HSP2 (RDENPF, MNEGHS after NOPACK) are replaced by 0.0
  internally: HSP2 never reads them before re-assigning them (a NaN in a
  state tensor would poison the backward pass).
"""

from typing import NamedTuple

import torch

from dhspf.models.hspf.pwater import _const_table

# HSP2 utilities.SVP: saturation vapour pressure table (mbar), 5 degF steps
_SVP = (1.005, 1.005, 1.005, 1.005, 1.005, 1.005, 1.005, 1.005, 1.005,
        1.005, 1.01, 1.01, 1.015, 1.02, 1.03, 1.04, 1.06, 1.08, 1.1, 1.29,
        1.66, 2.13, 2.74, 3.49, 4.40, 5.55, 6.87, 8.36, 10.1, 12.2, 14.6,
        17.5, 20.9, 24.8, 29.3, 34.6, 40.7, 47.7, 55.7, 64.9)
# HSP2 utilities.LAPSE: dry lapse rate (degF/ft) for hours 0..23
LAPSE = (0.0035, 0.0035, 0.0035, 0.0035, 0.0035, 0.0035, 0.0037, 0.0040,
         0.0041, 0.0043, 0.0046, 0.0047, 0.0048, 0.0049, 0.0050, 0.0050,
         0.0048, 0.0046, 0.0044, 0.0042, 0.0040, 0.0038, 0.0037, 0.0036)
# HSP2 utilities.SEASONS: True = 'summer' albedo (Apr..Sep)
SEASONS = (False, False, False, True, True, True, True, True, True, False,
           False, False)


def atemp(gatmp, prec, eldat, lapse, delt):
    """ATEMP eq. 1: AIRTMP = GATMP - LAPS*ELDAT (wet lapse 0.0035 if PREC>k).

    lapse: dry lapse for this interval (scalar or tensor); for daily runs HSP2
    uses the mean of the 24 hourly values (``hoursval(..., lapselike=True)``).
    """
    k = delt * 0.000833
    laps = torch.where(prec > k, torch.full_like(prec, 0.0035),
                       torch.zeros_like(prec) + lapse)
    return gatmp - laps * eldat


class SnowState(NamedTuple):
    PACKF: torch.Tensor   # frozen pack (incl. ice), in
    PACKI: torch.Tensor   # ice in pack, in
    PACKW: torch.Tensor   # liquid water in pack, in
    PDEPTH: torch.Tensor  # pack depth, in
    RDENPF: torch.Tensor  # relative density of frozen pack
    COVINX: torch.Tensor  # pack WE for full areal cover, in
    DULL: torch.Tensor    # dullness index
    NEGHTS: torch.Tensor  # negative heat storage, in of water equivalent
    PAKTMP: torch.Tensor  # pack temperature, degF
    SNOCOV: torch.Tensor  # areal snow cover fraction
    SKYCLR: torch.Tensor  # clear-sky fraction
    XLNMLT: torch.Tensor  # remaining possible ice increment, in
    HR6FG: torch.Tensor   # ICING bookkeeping flag (0/1)
    DEWTMP: torch.Tensor
    SNOTMP: torch.Tensor
    RDNSN: torch.Tensor
    COMPCT: torch.Tensor
    VAP: torch.Tensor
    SNOWEP: torch.Tensor
    MOSTHT: torch.Tensor
    MNEGHS: torch.Tensor
    NEGHT: torch.Tensor
    GMELTR: torch.Tensor
    PACKWC: torch.Tensor
    OLDPREC: torch.Tensor
    ALBEDO: torch.Tensor


class SnowFlags(NamedTuple):
    SNOPFG: int = 0   # 0 energy balance, 1 degree-day (HSP2 option)
    ICEFG: int = 0    # ice formation in pack (ICE-FLAG)
    CLOUDFG: int = 0  # CLOUD time series supplied
    # SMOOTHING (dHSPF option, not HSPF): if > 0, rain/snow partition uses
    # frac_snow = sigmoid((SNOTMP - AIRTMP)/partition_tau) [degF] instead of the
    # step AIRTMP < SNOTMP, so TSNOW receives a gradient. Mass is conserved
    # (snow and rain parts of PREC); rain on the pack is then always routed
    # through PRAIN = RAINF*SNOCOV. partition_tau = 0 -> exact HSP2.
    partition_tau: float = 0.0


def init_snow_state(shape, p0: dict, covind, hr6ind0: bool, dtype=torch.float32,
                    device=None) -> SnowState:
    """Initial state following HSP2 ``_snow_`` (before the main loop).

    p0: initial values (SNOW-INIT1/2): PACKF (snow, excl. ice), PACKI, PACKW,
    PAKTMP, RDENPF, DULL, COVINX, XLNMLT, SKYCLR; TSNOW for SNOTMP.
    covind: COVIND at the first step.
    """
    def full(v):
        return torch.zeros(shape, dtype=dtype, device=device) + v

    packf = full(p0['PACKF']) + p0['PACKI']
    packi, packw = full(p0['PACKI']), full(p0['PACKW'])
    paktmp, covinx = full(p0['PAKTMP']), full(p0['COVINX'])
    rdenpf, dull = full(p0['RDENPF']), full(p0['DULL'])
    covind = full(covind)
    nopack = (packf + packw) <= 1.0e-5
    covinx_p = torch.where(covinx < 1.0e-5, 0.1 * covind, covinx)
    rd_safe = torch.where(nopack, torch.ones_like(rdenpf), rdenpf)
    ci_safe = torch.where(covinx_p > 0, covinx_p, torch.ones_like(covinx_p))
    z = torch.zeros_like(packf)
    st = SnowState(
        PACKF=torch.where(nopack, z, packf),
        PACKI=torch.where(nopack, z, packi),
        PACKW=torch.where(nopack, z, packw),
        PDEPTH=torch.where(nopack, z, packf / rd_safe),
        RDENPF=torch.where(nopack, z, rdenpf),
        COVINX=torch.where(nopack, 0.1 * covind, covinx_p),
        DULL=torch.where(nopack, z, dull),
        NEGHTS=torch.where(nopack, z, (32.0 - paktmp) * 0.00695 * packf),
        PAKTMP=torch.where(nopack, full(32.0), paktmp),
        SNOCOV=torch.where(nopack, z, torch.where(packf < covinx_p, packf / ci_safe,
                                                  torch.ones_like(packf))),
        SKYCLR=full(p0['SKYCLR']), XLNMLT=full(p0['XLNMLT']),
        HR6FG=full(1.0 if hr6ind0 else 0.0),
        DEWTMP=z, SNOTMP=full(p0['TSNOW']), RDNSN=z, COMPCT=z, VAP=z, SNOWEP=z,
        MOSTHT=z, MNEGHS=z, NEGHT=z, GMELTR=z, PACKWC=z, OLDPREC=z, ALBEDO=z,
    )
    return st


# Temperatures (degF) of the SVP table nodes: indx = (T+100)*0.2-1 = i
_SVP_T = tuple(5.0 * (i + 1) - 100.0 for i in range(len(_SVP)))


def _vapor(svp, svp_t, temp):
    """HSP2 ``vapor``: piecewise-linear lookup in the SVP table (mbar).

    lower = floor(indx) is obtained with searchsorted on the node
    temperatures (identical to HSP2 except for rounding exactly at nodes,
    where the interpolant is continuous anyway).
    """
    indx = (temp + 100.0) * 0.2 - 1.0
    kk = torch.searchsorted(svp_t, temp.contiguous(), right=True) - 1
    lo = torch.clamp(kk, min=0, max=len(_SVP) - 2)
    val = svp[lo] + (indx - lo) * (svp[lo + 1] - svp[lo])
    val = torch.where(kk < 0, torch.full_like(val, 1.005), val)
    return torch.where(kk + 1 > len(_SVP) - 1, torch.full_like(val, 64.9), val)


def _safe(cond, x, fill=1.0):
    return torch.where(cond, x, torch.full_like(x, fill))


def snow_step(state: SnowState, airtmp, prec, f: dict, p: dict, delt: float,
              hrfg: bool, hr6ind: bool, summer,
              flags: SnowFlags = SnowFlags()):
    """Advance SNOW one interval.

    f : forcings (tensors): DTMPG (degF), WINMOV (mi/ivl), SOLRAD (ly/ivl),
        CLOUD (tenths, only if CLOUDFG); airtmp degF, prec in/ivl.
    p : parameters: SHADE, SNOWCF, COVIND, RDCSN, TSNOW, SNOEVP, CCFACT, MWATER,
        MGMELT (in/day), MELEV (ft); degree-day: KMELT (in/degF/day), TBASE.
    """
    s = state
    delt60 = delt / 60.0
    dev, dt = prec.device, prec.dtype
    svp = _const_table(_SVP, dt, dev)
    svp_t = _const_table(_SVP_T, dt, dev)
    z = torch.zeros_like(prec)
    one = torch.ones_like(prec)
    tsnow = p['TSNOW']
    mgmelt = p['MGMELT'] * delt / 1440.0
    covind = p['COVIND']
    reltmp = airtmp - 32.0
    snopfg0 = flags.SNOPFG == 0

    # ---------------------------------------------------------------- METEOR
    wet = prec > 0.0
    fprfg = wet & (s.OLDPREC == 0.0)
    dewtmp = s.DEWTMP
    if hrfg:
        dewtmp = torch.where((wet & (airtmp > tsnow)) | (f['DTMPG'] > airtmp),
                             airtmp, f['DTMPG'])
    upd = fprfg | hrfg
    dtsnow = (airtmp - dewtmp) * (0.12 + 0.008 * airtmp)
    snotmp = torch.where(wet & upd, tsnow + torch.clamp(dtsnow, max=1.0), s.SNOTMP)
    skyclr = s.SKYCLR
    if snopfg0:
        skyclr = torch.where(wet, torch.full_like(skyclr, 0.15),
                             torch.where(skyclr < 1.0,
                                         torch.clamp(skyclr + 0.0004 * delt, max=1.0),
                                         skyclr))
    smooth = flags.partition_tau > 0.0
    if smooth:
        frac = torch.sigmoid((snotmp - airtmp) / flags.partition_tau)
        snowing = wet & (frac > 0.5)
        snowf = torch.where(wet, prec * p['SNOWCF'] * frac, z)
        rainf = torch.where(wet, prec * (1.0 - frac), z)
    else:
        snowing = wet & (airtmp < snotmp)
        snowf = torch.where(snowing, prec * p['SNOWCF'], z)
        rainf = torch.where(wet & ~snowing, prec, z)
    rdnsn_new = torch.where(airtmp > 0.0, p['RDCSN'] + (airtmp / 100.0) ** 2,
                            p['RDCSN'] + z)
    # smooth mode: any wet interval carries some snow, so RDNSN must be defined
    rdnsn = torch.where((wet if smooth else snowing) & upd, rdnsn_new, s.RDNSN)
    if snopfg0 and flags.CLOUDFG:
        skyclr = torch.clamp(1.0 - f['CLOUD'] / 10.0, min=0.15)

    # --------------------------------------------- pack exists or it snows
    active = (s.PACKF > 0.0) | (snowf > 0.0)
    packf, packi, packw, pdepth = s.PACKF, s.PACKI, s.PACKW, s.PDEPTH
    rdenpf, covinx, dull, neghts = s.RDENPF, s.COVINX, s.DULL, s.NEGHTS
    snocov, xlnmlt, hr6fg = s.SNOCOV, s.XLNMLT, s.HR6FG
    compct, vap, snowep, mostht = s.COMPCT, s.VAP, s.SNOWEP, s.MOSTHT
    mneghs, neght, gmeltr, packwc, albedo = s.MNEGHS, s.NEGHT, s.GMELTR, s.PACKWC, s.ALBEDO

    newpack = packf == 0.0
    iregfg = newpack | hrfg
    if snopfg0:
        dull = torch.where(newpack, z, dull)

    # EFFPRC
    sf = snowf > 0.0
    packf = packf + snowf
    pdepth = torch.where(sf, pdepth + snowf / _safe(sf, rdnsn), pdepth)
    covinx = torch.where(sf & (packf > covinx),
                         torch.where(packf > covind, covind + z, packf), covinx)
    if snopfg0:
        dummy = 1000.0 * snowf
        dull = torch.where(sf, torch.where(dummy >= dull, z, dull - dummy), dull)
    prain_r = torch.where(rainf > 0.0, rainf * snocov, z)
    prain = prain_r if smooth else torch.where(sf, z, prain_r)
    if snopfg0:
        dull = torch.where(dull < 800, dull + delt60, dull)

    # COMPAC
    pd_ok = pdepth > 0.0
    rdenpf = torch.where(iregfg, packf / _safe(pd_ok, pdepth), rdenpf)
    cmp_new = torch.where(rdenpf < 0.55,
                          1.0 - 0.00002 * delt60 * pdepth * (0.55 - rdenpf), one)
    compct = torch.where(iregfg, cmp_new, compct)
    pdepth = torch.where(compct < 1.0, pdepth * compct, pdepth)

    # SNOWEV
    if snopfg0:
        # vap/snowep are recomputed only where iregfg (HSP2)
        vap_n = _vapor(svp, svp_t, dewtmp)
        satvap = _vapor(svp, svp_t, airtmp)
        dummy = p['SNOEVP'] * 0.0002 * f['WINMOV'] * (satvap - vap_n) * snocov
        snowep_n = torch.where(vap_n >= 6.108, z, dummy)
        vap = torch.where(iregfg, vap_n, vap)
        snowep = torch.where(iregfg, snowep_n, snowep)
        big = snowep >= packf
        snowe = torch.where(big, packf, snowep)
        pdepth = torch.where(big, z, pdepth * (1.0 - snowep / _safe(~big, packf)))
        packi = torch.where(big, z, packi)
        packf = torch.where(big, z, packf - snowep)
        packi = torch.where(~big & (packi > packf), packf, packi)
    else:
        snowe = z

    # HEXCHR / DEGDAY
    if snopfg0:
        factr = p['CCFACT'] * 0.00026 * f['WINMOV']
        condht = torch.where(vap > 6.108, 8.59 * (vap - 6.108) * factr, z)
        convht = torch.where(airtmp > 32.0,
                             reltmp * (1.0 - 0.3 * p['MELEV'] / 10000.0) * factr, z)
        dd = torch.sqrt(torch.clamp(dull, min=0.0) / 24.0)
        alb_s = torch.clamp(0.80 - 0.10 * dd, min=0.45)
        alb_w = torch.clamp(0.85 - 0.07 * dd, min=0.60)
        if isinstance(summer, bool):
            alb_n = alb_s if summer else alb_w
        else:  # tensor broadcastable to [ngrid, nmul] (e.g. per-basin calendar)
            alb_n = torch.where(summer, alb_s, alb_w)
        shade = p['SHADE']
        k = (1.0 - shade) * delt60
        long1 = shade * 0.26 * reltmp + k * (0.20 * reltmp - 6.6)
        long2 = shade * 0.20 * reltmp + k * (0.17 * reltmp - 6.6)
        long_ = torch.where(reltmp > 0.0, long1, long2)
        long_ = torch.where(long_ < 0.0, long_ * skyclr, long_)
        short = f['SOLRAD'] * (1.0 - alb_n) * (1.0 - shade)
        most_n = (short + long_) / 203.2 + convht + condht
        albedo = torch.where(iregfg, alb_n, albedo)
    else:
        most_n = p['KMELT'] * delt / 1440.0 * (airtmp - p['TBASE'])
    mostht = torch.where(iregfg, most_n, mostht)

    rnsht = torch.where(rainf > 0.0, reltmp * rainf / 144.0, z)
    sumht = mostht + rnsht
    sumht = torch.where(snocov < 1.0, sumht * snocov, sumht)
    pf_ok = packf > 0.0
    paktmp = torch.where(neghts <= 0.0, 32.0 + z,
                         32.0 - neghts / (0.00695 * _safe(pf_ok, packf)))

    # COOLER
    mneghs = torch.where(iregfg, torch.where(reltmp > 0.0, z,
                                             -reltmp * 0.00695 * packf / 2.0), mneghs)
    neght = torch.where(iregfg, torch.where(paktmp <= airtmp, z,
                                            0.0007 * (paktmp - airtmp) * delt60), neght)
    neg = sumht < 0.0
    neghts = torch.where(neg & (paktmp > airtmp),
                         torch.minimum(mneghs, neghts + neght), neghts)
    sumht = torch.where(neg, z, sumht)

    # WARMUP
    hn = neghts > 0.0
    s1 = hn & (sumht > 0.0)
    gt = sumht > neghts
    sumht_w = torch.where(s1, torch.where(gt, sumht - neghts, z), sumht)
    neghts = torch.where(s1, torch.where(gt, z, neghts - sumht), neghts)
    sumht = sumht_w
    pr = hn & (prain > 0.0)
    gt2 = prain > neghts
    rnfrz = torch.where(pr, torch.where(gt2, neghts, prain), z)
    packf = packf + rnfrz
    neghts = torch.where(pr, torch.where(gt2, z, neghts - prain), neghts)
    pdepth = torch.where(pr & (packf > pdepth), packf, pdepth)

    # MELTER
    m1 = sumht >= packf
    m2 = ~m1 & (sumht > 0.0)
    melt = torch.where(m1, packf, torch.where(m2, sumht, z))
    pdepth = torch.where(m1, z, torch.where(m2, pdepth * (1.0 - melt / _safe(m2, packf)),
                                            pdepth))
    packi = torch.where(m1, z, packi)
    packf = torch.where(m1, z, packf - torch.where(m2, melt, z))
    packi = torch.where(m2 & (packi > packf), packf, packi)

    # LIQUID
    li = iregfg & (packf > 0.0)
    rdenpf = torch.where(li, packf / _safe(li, pdepth), rdenpf)
    dummyf = 3.0 - 3.33 * rdenpf
    pwc_n = torch.where(rdenpf <= 0.6, p['MWATER'] + z,
                        torch.where(dummyf >= 0.0, p['MWATER'] * dummyf, z))
    packwc = torch.where(li, pwc_n, packwc)
    pwsupy = packw + melt + prain - rnfrz
    mpws = packwc * packf
    y = (pwsupy - mpws) > 0.01 * delt60
    wyield = torch.where(y, pwsupy - mpws, z)
    packw = torch.where(y, mpws, pwsupy)

    # ICING
    if flags.ICEFG:
        if not hr6ind:
            c = hr6fg != 0.0
            xlnem = -reltmp * 0.01
            xlnmlt = torch.where(c & (snocov < 1.0) & (xlnem > xlnmlt), xlnem, xlnmlt)
            hr6fg = torch.where(c, z, hr6fg)
        else:
            hr6fg = one
        fz = (wyield > 0.0) & (xlnmlt > 0.0)
        lt = wyield < xlnmlt
        freeze = torch.where(fz, torch.where(lt, wyield, xlnmlt), z)
        wyield_n = torch.where(fz, torch.where(lt, z, wyield - xlnmlt), wyield)
        xlnmlt = torch.where(fz, torch.where(lt, xlnmlt - wyield, z), xlnmlt)
        wyield = wyield_n
        packf = packf + freeze
        packi = packi + freeze
        pdepth = pdepth + freeze

    # GMELT
    gm_n = torch.where(paktmp >= 32.0, mgmelt + z,
                       torch.where(paktmp > 5.0, mgmelt * (1.0 - 0.03 * (32.0 - paktmp)),
                                   mgmelt * 0.19 + z))
    gmeltr = torch.where(iregfg, gm_n, gmeltr)
    g1 = packf <= gmeltr
    wyield = torch.where(g1, wyield + packf + packw, wyield)
    dfac = 1.0 - gmeltr / _safe(~g1, packf)
    packw = torch.where(g1, z, packw + gmeltr)
    pdepth = torch.where(g1, z, pdepth * dfac)
    neghts = torch.where(g1, z, neghts * dfac)
    packi = torch.where(g1, z, torch.where(packi > gmeltr, packi - gmeltr, z))
    packf = torch.where(g1, z, packf - gmeltr)

    # end of interval: pack or NOPACK
    e = packf > 0.005
    rdenpf = torch.where(e, packf / _safe(e, pdepth), z)
    paktmp = torch.where(e, torch.where(neghts == 0.0, 32.0 + z,
                                        32.0 - neghts / (0.00695 * _safe(e, packf))),
                         32.0 + z)
    ci_ok = covinx > 0.0
    snocov = torch.where(e, torch.where(packf < covinx, packf / _safe(ci_ok, covinx), one), z)
    melt = torch.where(e, melt, melt + packf)
    wyield = torch.where(e, wyield, wyield + packf + packw)
    big_neg = torch.full_like(z, -1.0e30)
    hr6fg = torch.where(e, hr6fg, one)
    packf = torch.where(e, packf, z)
    packi = torch.where(e, packi, z)
    packw = torch.where(e, packw, z)
    pdepth = torch.where(e, pdepth, z)
    covinx = torch.where(e, covinx, 0.1 * covind + z)
    xlnmlt = torch.where(e, xlnmlt, z)
    mneghs = torch.where(e, mneghs, z)
    neghts = torch.where(e, neghts, z)
    dull = torch.where(e, dull, big_neg)
    albedo = torch.where(e, albedo, big_neg)
    snowep = torch.where(e, snowep, big_neg)
    vap = torch.where(e, vap, big_neg)

    # --------------------------------------- merge active / inactive cells
    A = active

    def m(new, old):
        return torch.where(A, new, old)

    new = SnowState(
        PACKF=m(packf, s.PACKF), PACKI=m(packi, s.PACKI), PACKW=m(packw, s.PACKW),
        PDEPTH=m(pdepth, s.PDEPTH), RDENPF=m(rdenpf, s.RDENPF),
        COVINX=m(covinx, s.COVINX), DULL=m(dull, s.DULL), NEGHTS=m(neghts, s.NEGHTS),
        PAKTMP=m(paktmp, s.PAKTMP), SNOCOV=m(snocov, s.SNOCOV), SKYCLR=skyclr,
        XLNMLT=m(xlnmlt, s.XLNMLT), HR6FG=m(hr6fg, s.HR6FG), DEWTMP=dewtmp,
        SNOTMP=snotmp, RDNSN=rdnsn, COMPCT=m(compct, s.COMPCT), VAP=m(vap, s.VAP),
        SNOWEP=m(snowep, s.SNOWEP), MOSTHT=m(mostht, s.MOSTHT),
        MNEGHS=m(mneghs, s.MNEGHS), NEGHT=m(neght, s.NEGHT),
        GMELTR=m(gmeltr, s.GMELTR), PACKWC=m(packwc, s.PACKWC), OLDPREC=prec,
        ALBEDO=m(albedo, s.ALBEDO),
    )
    flux = {
        'SNOWF': snowf, 'RAINF': rainf, 'PRAIN': m(prain, z), 'SNOWE': m(snowe, z),
        'WYIELD': m(wyield, z), 'MELT': m(melt, z), 'SNOCOV': new.SNOCOV,
        'PACKF': new.PACKF, 'PACKI': new.PACKI, 'PACKW': new.PACKW,
        'PACK': new.PACKF + new.PACKW, 'PDEPTH': new.PDEPTH, 'PAKTMP': new.PAKTMP,
        'NEGHTS': new.NEGHTS, 'COVINX': new.COVINX, 'XLNMLT': new.XLNMLT,
        'SKYCLR': skyclr, 'SNOTMP': snotmp, 'DEWTMP': dewtmp, 'RDENPF': new.RDENPF,
        'ALBEDO': new.ALBEDO, 'DULL': new.DULL,
    }
    return new, flux
