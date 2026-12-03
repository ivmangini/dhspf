"""PERLND PWATER -- differentiable PyTorch port (CSNOFG = 0).

Source converted
----------------
HSPsquared ``src/hsp2/hsp2/PWATER.py``: ``_pwater_`` (main loop) and ``proute``
(Copyright RESPEC, LGPL2; itself a port of HSPF ``HPERWAT.FOR``).

Equations
---------
HSPF User Manual, Module Section PWATER (4.2(1).3): SURFAC/DISPOS/DIVISN
(eqs. 1-4), UZINF/UZINF2, PROUTE, INTFLW (eqs. 16-19), UZONE (eq. 20), LZONE,
GWATER, EVAPT (BASET, EVICEP, ETUZON, ETAGW, ETLZON).

Conventions
-----------
* One call = one simulation interval for all basins/components at once.
  Every tensor has shape [ngrid, nmul] (hydrodl2 convention).
* Internal units are HSPF English units: inches and inches/interval
  (INFILT in in/hr is converted with ``delt60`` as in HSP2). Unit conversion
  mm <-> in is done by the caller (``Hspf``), not here.
* Branches of HSP2 (``if``/``min``/``max``) are kept *exact* with
  ``torch.where``/``torch.minimum``; gradients are therefore piecewise
  (sub)gradients. Denominators/powers evaluated in non-selected branches are
  made safe ("double-where") so that no NaN leaks into the backward pass.
  No smoothing is applied in this version (see SMOOTHING NOTES at the end).
* Only functional torch calls are used (no in-place ops, no ``.item()``,
  no NumPy/Numba inside the graph).

Not implemented here (raise or ignore explicitly)
-------------------------------------------------
* CSNOFG = 1 (snow coupling: SUPY = RAINF*(1-SNOCOV)+WYIELD, PET adjustment,
  ICEFG frozen ground) -> next step, together with SNOW.
* IFFCFG = 2 (soil-temperature INFFAC) -> needs PSTEMP.
* Lateral inflows (SURLI, UZLI, IFWLI, LZLI, AGWLI) and irrigation.
* HWTFG = 1 (high water table; also absent in HSP2).
"""

from typing import NamedTuple

import torch

# Upper-zone inflow integral table (HSP2 PWATER.py, UZINF; HSPF HPERWAT).
_UZRA = (0.0, 1.25, 1.50, 1.75, 2.00, 2.10, 2.20, 2.25, 2.5, 4.0)
_INTGRL = (0.0, 1.29, 1.58, 1.92, 2.36, 2.81, 3.41, 3.8, 7.1, 3478.0)

_TABLE_CACHE = {}
_LN_IBAR_MAX = 34.538776394910684   # ln(1e15)


def _const_table(values, dtype, device):
    """Constant lookup table, created once per (table, dtype, device).

    Avoids building a new tensor (a host->GPU copy on CUDA) at every step.
    """
    key = (id(values), dtype, str(device))
    t = _TABLE_CACHE.get(key)
    if t is None:
        t = torch.tensor(values, dtype=dtype, device=device)
        _TABLE_CACHE[key] = t
    return t


PARAM_NAMES = (
    'LZSN', 'INFILT', 'KVARY', 'AGWRC',          # PWAT-PARM2 (+ LSUR, SLSUR)
    'LSUR', 'SLSUR',
    'INFEXP', 'INFILD', 'DEEPFR', 'BASETP', 'AGWETP',  # PWAT-PARM3
    'CEPSC', 'UZSN', 'NSUR', 'INTFW', 'IRC', 'LZETP',  # PWAT-PARM4
)


class PwaterState(NamedTuple):
    """PWATER storages (inches) and auxiliary memory variables.

    RLZRAT/LZFRAC reproduce the LZONE caching of HSP2 (lzfrac is recomputed
    only when |LZRAT - RLZRAT| > 0.02). RPARM is the LZ ET opportunity,
    recomputed only at the start of each day (DAYFG).
    """

    CEPS: torch.Tensor
    SURS: torch.Tensor
    UZS: torch.Tensor
    IFWS: torch.Tensor
    LZS: torch.Tensor
    AGWS: torch.Tensor
    GWVS: torch.Tensor
    RLZRAT: torch.Tensor
    LZFRAC: torch.Tensor
    RPARM: torch.Tensor
    PETADJ: torch.Tensor  # PET adjustment for snow cover (CSNOFG=1), held between HRFG


class PwaterFlags(NamedTuple):
    """Integer options of PWAT-PARM1 (HSPF manual 4.4(1).4.1)."""

    UZFG: int = 0         # 0: UZINF table method, 1: UZINF2 (HSPX/ARM/NPS)
    RTOPFG: int = 0       # 0: Newton overland routing, 1: ARM/NPS/HSPX routing
    IFRDFG: int = 0       # 0: default LZFRAC; 1: alternative (see manual)
    VLEFG: int = 0        # <=1 usual LZ ET; >=2 ET constant over segment
    newton_maxiter: int = 100   # MAXLOOPS in HSP2
    newton_tol: float = 0.01    # TOLERANCE in HSP2
    # convergence test every k Newton iterations. Results are identical for any
    # k >= 1 (converged elements are frozen); k > 1 only avoids a GPU->CPU
    # synchronization per iteration. 0 = automatic (1 on CPU, 4 on CUDA).
    newton_check_every: int = 0
    cache_lzfrac: bool = True   # True = exact HSP2 hysteresis


def init_pwater_state(
    shape, dtype=torch.float32, device=None, ceps=0.0, surs=0.0, uzs=0.001,
    ifws=0.0, lzs=0.001, agws=0.0, gwvs=0.0,
) -> PwaterState:
    """Initial state (inches). Defaults mimic BasePhysicsModel nonzero init."""

    def full(v):
        return torch.full(shape, v, dtype=dtype, device=device)

    return PwaterState(
        full(ceps), full(surs), full(uzs), full(ifws), full(lzs),
        torch.clamp(full(agws), min=0.0),  # HSP2: agws < 0 -> 0
        full(gwvs), full(-1.0e30), full(0.0), full(-1.0e30), full(1.0),
    )


# ----------------------------------------------------------------- helpers
def _zeros(x):
    return torch.zeros_like(x)


def _safe(cond, x, fill=1.0):
    """Return x where cond, else `fill` -- protects the non-selected branch."""
    return torch.where(cond, x, torch.full_like(x, fill))


def _divisn(imin, imax, msupy):
    """HSP2/HSPF DIVISN: moisture above the line from imin to imax.

    Returns `over`; `under = msupy - over` (identical to HSP2 in all 3 cases).
    """
    below = msupy <= imin
    above = msupy > imax
    cross = ~(below | above)
    denom = _safe(cross, imax - imin)
    num = _safe(cross, msupy - imin, 0.0)   # also guard the numerator
    over_cross = num ** 2 * 0.5 / denom
    over_above = msupy - (imin + imax) * 0.5
    return torch.where(below, _zeros(msupy),
                       torch.where(above, over_above, over_cross))


def _interp_table(xtab, ytab, x):
    """Piecewise-linear lookup reproducing HSP2 UZINF (argmax(x < xtab) - 1).

    Out-of-range values (x >= xtab[-1]) extrapolate on the last segment,
    as HSP2 does after setting kk = 8 (ERRMSG1/2).
    """
    n = xtab.shape[0]
    kk = torch.searchsorted(xtab, x.contiguous(), right=True) - 1
    kk = torch.clamp(kk, min=0, max=n - 2)
    x0, x1 = xtab[kk], xtab[kk + 1]
    y0, y1 = ytab[kk], ytab[kk + 1]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _uzinf(uzs, uzsn, pdro, uzra, intgrl):
    """UZFG = 0: table method (manual, subroutine UZINF)."""
    uzraa = uzs / uzsn
    intga = _interp_table(uzra, intgrl, uzraa)
    intgb = pdro / uzsn + intga
    uzrab = _interp_table(intgrl, uzra, intgb)
    uzi = (uzrab - uzraa) * uzsn
    return torch.clamp(uzi, min=0.0)


def _uzinf2(uzs, uzsn, pdro):
    """UZFG = 1: HSPX/ARM/NPS 'fully forward' method (subroutine UZINF2)."""
    uzrat = uzs / uzsn
    low = uzrat < 2.0
    k1 = 3.0 - uzrat
    k1s = _safe(low, k1)  # guard base AND exponent
    frac_low = 1.0 - (uzrat * 0.5) * ((1.0 / (1.0 + k1s)) ** k1s)
    k2 = 2.0 * uzrat - 3.0
    k2s = _safe(~low, k2)
    frac_high = (1.0 / (1.0 + k2s)) ** k2s
    return pdro * torch.where(low, frac_low, frac_high)


def _proute(psur, surs, dec, src, delt60, flags: PwaterFlags):
    """HSP2 ``proute``: surface outflow SURO and detention SURS."""
    route = psur > 0.0002
    psur_r = _safe(route, psur)
    eps = 1.0e-12

    if flags.RTOPFG != 1:
        ssupr = (psur_r - surs) / delt60
        pos = ssupr > 0.0
        surse = torch.where(pos, dec * _safe(pos, ssupr) ** 0.6, _zeros(psur))
        surse_s = _safe(pos, surse)
        sursnw = psur_r
        suro = _zeros(psur)
        done = ~route
        k_check = flags.newton_check_every or (4 if psur.is_cuda else 1)
        n_iter = 0 if bool(done.all()) else flags.newton_maxiter  # dry step
        for it in range(n_iter):
            sw = torch.clamp(sursnw, min=eps)
            ratio = torch.where(pos, sw / surse_s, torch.full_like(sw, 1.0e30))
            le1 = ratio <= 1.0
            r_s = _safe(le1, ratio, 0.0)
            fact = torch.where(le1, 1.0 + 0.6 * r_s ** 3,
                               torch.full_like(sw, 1.6))
            ffact = (delt60 * src * fact ** 1.667) * (sw ** 1.667)
            fsuro = ffact - suro
            dfact = -1.667 * ffact
            dfsuro = dfact / sw - 1.0
            dterm = dfact / (fact * surse_s) * 1.8 * r_s ** 2
            dfsuro = torch.where(le1, dfsuro + dterm, dfsuro)
            dsuro = fsuro / dfsuro
            suro_new = suro - dsuro
            suro_new = torch.where(suro_new <= 1.0e-10, _zeros(suro_new),
                                   suro_new)
            nz = torch.abs(suro_new) > 0.0
            change = torch.where(
                nz, torch.abs(dsuro / _safe(nz, suro_new)), _zeros(suro_new))
            # freeze elements that already converged (HSP2 'break')
            suro = torch.where(done, suro, suro_new)
            sursnw = torch.where(done, sursnw, psur_r - suro_new)
            done = done | (change < flags.newton_tol)
            # control flow only (not part of the graph); see newton_check_every
            if (it + 1) % k_check == 0 and bool(done.all()):
                break
        suro_r, surs_r = suro, sursnw
    else:
        ssupr = psur_r - surs
        sursm = (surs + psur_r) * 0.5
        pos = ssupr > 0.0
        dummy0 = dec * _safe(pos, ssupr) ** 0.6
        inc = pos & (dummy0 > sursm)
        surse = _safe(inc, dummy0)
        dummy = torch.where(
            inc, sursm * (1.0 + 0.6 * (sursm / surse) ** 3), sursm * 1.6)
        tsuro = delt60 * src * torch.clamp(dummy, min=0.0) ** 1.667
        over = tsuro > psur_r
        suro_r = torch.where(over, psur_r, tsuro)
        surs_r = torch.where(over, _zeros(psur), psur_r - suro_r)

    suro = torch.where(route, suro_r, psur)
    surs = torch.where(route, surs_r, _zeros(psur))
    suro = torch.where(suro <= 1.0e-10, _zeros(suro), suro)
    return suro, surs


def pwater_supply(state, prec, petinp, p, snow=None, hrfg=True, icefg=0):
    """HSP2 PWATRX: moisture supply SUPY, PET and INFFAC.

    snow=None -> CSNOFG = 0: SUPY = PREC, PET = PETINP, INFFAC = 1.
    snow=dict(RAINF, SNOCOV, WYIELD, AIRTMP, PACKI) -> CSNOFG = 1:
      SUPY = RAINF*(1-SNOCOV) + WYIELD; PETADJ (updated when HRFG) from
      FOREST, PETMAX, PETMIN (degF); if ICEFG: INFFAC = max(FZGL, 1-FZG*PACKI).
    Returns (supy, pet, inffac, petadj).
    """
    if snow is None:
        return prec, petinp, 1.0, state.PETADJ
    snocov = snow['SNOCOV']
    supy = snow['RAINF'] * (1.0 - snocov) + snow['WYIELD']
    petadj = state.PETADJ
    if hrfg:
        forest = p['FOREST']
        pa = (1.0 - forest) * (1.0 - snocov) + forest
        pa = torch.where((snow['AIRTMP'] < p['PETMAX']) & (pa > 0.5),
                         torch.full_like(pa, 0.5), pa)
        petadj = torch.where(snow['AIRTMP'] < p['PETMIN'], torch.zeros_like(pa), pa)
    pet = petinp * petadj
    inffac = 1.0
    if icefg:
        inffac = torch.maximum(p['FZGL'] + torch.zeros_like(supy),
                               1.0 - p['FZG'] * snow['PACKI'])
    return supy, pet, inffac, petadj


# --------------------------------------------------------------- main step
def pwater_step(
    state: PwaterState,
    supy: torch.Tensor,
    pet: torch.Tensor,
    p: dict,
    delt60: float,
    dayfg: bool = True,
    flags: PwaterFlags = PwaterFlags(),
    inffac=1.0,
    petadj=None,
    inf_hours=None,
):
    """Advance PWATER one interval.

    Parameters
    ----------
    state
        PwaterState at the start of the interval.
    supy, pet
        Moisture supply and potential ET (in/interval); with CSNOFG = 0,
        SUPY = PREC and PET = PETINP (HSP2 PWATRX).
    p
        Parameters (tensors broadcastable to [ngrid, nmul]) in HSPF English
        units; INFILT in in/hr, AGWRC and IRC per day (see PARAM_NAMES).
    delt60
        Interval length in hours (24.0 for a daily run).
    dayfg
        True at the first interval of each day (always True for daily runs).
    inf_hours
        dHSPF option (deviation from HSPF, default None = HSPF): hours over
        which the interval's moisture supply is assumed to arrive, used ONLY
        to convert INFILT (in/hr) into the infiltration capacity of the
        interval (eq. 1). None or inf_hours = delt60 reproduces HSP2.
        Motivation: with a daily step the HSPF infiltration (intensity based)
        sees the 24-h mean intensity and almost never produces surface
        excess (diagnosis 2026-11-11). Percolation (UZ -> LZ) keeps delt60.

    Returns
    -------
    (PwaterState, dict of fluxes in in/interval, plus PERS in inches)
    """
    ceps, surs, uzs, ifws, lzs, agws, gwvs, rlzrat, lzfrac, rparm, petadj0 = state
    petadj = petadj0 if petadj is None else petadj
    dev, dt = supy.device, supy.dtype
    uzra = _const_table(_UZRA, dt, dev)
    intgrl = _const_table(_INTGRL, dt, dev)

    lzsn, uzsn = p['LZSN'], p['UZSN']
    infilt = p['INFILT'] * delt60            # in/hr -> in/interval
    # inffac: 1.0, or frozen-ground factor from pwater_supply (ICEFG)
    kvary = p['KVARY']
    kgw = 1.0 - p['AGWRC'] ** (delt60 / 24.0)

    # ICEPT -----------------------------------------------------------------
    ceps = ceps + supy
    cepo = torch.clamp(ceps - p['CEPSC'], min=0.0)
    ceps = ceps - cepo

    # SURFAC / DISPOS -------------------------------------------------------
    suri = cepo
    msupy = suri + surs
    lzrat = lzs / lzsn
    has_supply = msupy > 0.0

    # eq. 1: IBAR = INFILT / LZRAT**INFEXP, computed in log space with a cap. Without the cap,
    # LZRAT**INFEXP underflows to 0 in float32 for a near-empty lower zone and a
    # large INFEXP (e.g. LZS = 0.001 in, LZSN = 100 in, INFEXP ~ 10), giving
    # IBAR = inf, IMIN = inf - inf = NaN and NaN gradients (found in
    # test_snow_forward_backward[1], 2026-11-10). The cap only acts where HSP2's
    # infiltration capacity exceeds 5e34*INFILT, i.e. where all supply
    # infiltrates either way.
    # 2nd revision (2026-11-10): IBAR itself is capped at 1e15 in/interval
    # (computed in log space), so that IMAX*RATIO and squares in DIVISN stay
    # finite in float32 (case: LZSN = 0.031 in, INFILT = 19.6 in/hr). No moisture
    # supply approaches 1e15 in, so results are unchanged except for O(1e-15)
    # in the INFILD = 2 corner (IMIN = 0).
    ln_lzrat = torch.log(torch.clamp(lzrat, min=1.0e-30))
    infilt_cap = infilt if inf_hours is None else p['INFILT'] * inf_hours
    ibar = torch.exp(torch.clamp(torch.log(infilt_cap) - p['INFEXP'] * ln_lzrat,
                                 max=_LN_IBAR_MAX))
    if not isinstance(inffac, float):
        ibar = torch.where(inffac < 1.0, ibar * inffac, ibar)
    imax = ibar * p['INFILD']
    imin = ibar - (imax - ibar)

    dummy = p['NSUR'] * p['LSUR']
    dec = 0.00982 * (dummy / torch.sqrt(p['SLSUR'])) ** 0.6
    src = 1020.0 * (torch.sqrt(p['SLSUR']) / dummy)
    # eq. 4: RATIO = INTFW*2**LZRAT. LZRAT is capped at 60 inside the power
    # (2**60 ~ 1.2e18): with a tiny LZSN, LZRAT > 128 made 2**LZRAT = inf in
    # float32 and NaN gradients (2026-11-10, LZSN = 0.031 in). Above the cap,
    # line II is already so high that no surface runoff is produced (as in HSP2).
    ratio = torch.clamp(p['INTFW'] * 2.0 ** torch.clamp(lzrat, max=60.0), min=1.0001)

    over = _divisn(imin, imax, msupy)
    under = msupy - over
    infil = torch.where(has_supply, under, _zeros(msupy))
    has_over = has_supply & (over > 0.0)
    pdro = _safe(has_over, over)

    if flags.UZFG:
        uzi = _uzinf2(uzs, uzsn, pdro)
    else:
        uzi = _uzinf(uzs, uzsn, pdro, uzra, intgrl)
    uzi = torch.minimum(uzi, pdro)
    uzfrac = uzi / pdro

    over2 = _divisn(imin * ratio, imax * ratio, msupy)
    psur = over2
    ifwi = (pdro - psur) * (1.0 - uzfrac)
    has_psur = has_over & (psur > 0.0)
    psur_adj = psur * (1.0 - uzfrac)
    suro_r, surs_r = _proute(_safe(has_psur, psur_adj, 0.0), surs, dec, src,
                             delt60, flags)

    z = _zeros(msupy)
    uzi = torch.where(has_over, uzi, z)
    ifwi = torch.where(has_over, ifwi, z)
    suro = torch.where(has_psur, suro_r, z)
    surs = torch.where(has_psur, surs_r, z)

    # INTFLW (eqs. 16-19) ---------------------------------------------------
    kifw = -torch.log(p['IRC']) / (24.0 / delt60)
    ifwk2 = 1.0 - torch.exp(-kifw)
    ifwk1 = 1.0 - ifwk2 / kifw
    inflo = ifwi
    value = inflo + ifws
    routed = value > 0.00002
    ifwo = torch.where(routed, ifwk1 * inflo + ifwk2 * ifws, z)
    ifws = torch.where(routed, value - ifwo, z)
    uzs = torch.where(routed, uzs, uzs + value)   # dump back to UZS

    # UZONE (eq. 20) --------------------------------------------------------
    uzrat = uzs / uzsn
    uzs = uzs + uzi
    d = uzrat - lzrat
    do_perc = d > 0.01
    perc = 0.1 * infilt * inffac * uzsn * _safe(do_perc, d, 0.0) ** 3
    perc = torch.where(do_perc, torch.minimum(perc, uzs), z)
    uzs = uzs - perc

    # LZONE -----------------------------------------------------------------
    iperc = perc + infil
    lperc = iperc
    if flags.IFRDFG:
        frac_le1 = torch.ones_like(lzrat)
        frac_gt1 = torch.exp(-(lzrat - 1.0))
    else:
        indx1 = 2.5 - 1.5 * lzrat
        le1 = lzrat <= 1.0
        indx1s = _safe(le1, indx1)  # guard base AND exponent (2**238 overflow)
        frac_le1 = 1.0 - lzrat * (1.0 / (1.0 + indx1s)) ** indx1s
        indx2 = _safe(~le1, 1.5 * lzrat - 0.5)
        frac_gt1 = (1.0 / (1.0 + indx2)) ** indx2
    lzfrac_new = torch.where(lzrat <= 1.0, frac_le1, frac_gt1)
    has_lperc = lperc > 0.0
    if flags.cache_lzfrac and not flags.IFRDFG:
        recompute = has_lperc & (torch.abs(lzrat - rlzrat) > 0.02)
    else:  # IFRDFG forces recalculation; cache off = always recompute
        recompute = torch.ones_like(has_lperc)
    lzfrac = torch.where(recompute, lzfrac_new, lzfrac)
    rlzrat = torch.where(recompute, lzrat, rlzrat)
    lzi = torch.where(has_lperc, lzfrac * lperc, z)
    lzs = lzs + lzi

    # GWATER ----------------------------------------------------------------
    gwi = iperc - lzi
    pos_gwi = gwi > 0.0
    igwi = torch.where(pos_gwi, p['DEEPFR'] * gwi, z)
    agwi = torch.where(pos_gwi, gwi - igwi, z)
    ainflo = agwi
    kv_on = kvary > 0.0
    gwvs_kv = gwvs + ainflo
    if dayfg:
        gwvs_kv = torch.where(gwvs_kv > 0.0001, gwvs_kv * 0.97, z)
    gwvs = torch.where(kv_on, gwvs_kv, gwvs)
    has_gw = agws > 1.0e-20
    agwo_kv = torch.minimum(kgw * (1.0 + kvary * gwvs) * agws, ainflo + agws)
    agwo = torch.where(has_gw, torch.where(kv_on, agwo_kv, kgw * agws), z)
    agwo = torch.where(agwo < 1.0e-12, z, agwo)
    agws = torch.clamp(agws + (ainflo - agwo), min=0.0)  # ERRMSG8 reset

    # EVAPT -----------------------------------------------------------------
    rempet = pet
    # BASET
    c = (rempet > 0.0) & (p['BASETP'] > 0.0)
    baset = torch.where(c, torch.minimum(p['BASETP'] * rempet, agwo), z)
    agwo = agwo - baset
    rempet = rempet - baset
    # EVICEP
    c = (rempet > 0.0) & (ceps > 0.0)
    cepe = torch.where(c, torch.minimum(rempet, ceps), z)
    ceps = ceps - cepe
    rempet = rempet - cepe
    # ETUZON
    c = (rempet > 0.0) & (uzs > 0.001)
    uzrat = uzs / uzsn
    uzpet = torch.where(uzrat > 2.0, rempet, 0.5 * uzrat * rempet)
    uzet = torch.where(c, torch.minimum(uzpet, uzs), z)
    uzs = uzs - uzet
    rempet = rempet - uzet
    # ETAGW
    c = (rempet > 0.0) & (p['AGWETP'] > 0.0)
    agwet = torch.where(c, torch.minimum(rempet * p['AGWETP'], agws), z)
    agws = agws - agwet
    gwvs = torch.where(torch.abs(kvary) > 0.0, gwvs - agwet, gwvs)
    rempet = rempet - agwet
    # ETLZON
    lzetp = p['LZETP']
    full_seg = lzetp >= 0.99999
    if dayfg:
        lzrat = lzs / lzsn
        rparm_new = (0.25 / torch.clamp(1.0 - lzetp, min=1.0e-5) * lzrat
                     * delt60 / 24.0)
        rparm = torch.where(lzetp <= 0.99999, rparm_new,
                            torch.full_like(rparm_new, 1.0e10))
    c = (rempet > 0.0) & (lzs > 0.02)
    if flags.VLEFG <= 1:
        rp = _safe(rparm > 0.0, rparm)
        lzpet_u = torch.where(rempet > rparm, 0.5 * rparm,
                              rempet * (1.0 - rempet / (2.0 * rp)))
        lzpet_u = torch.where(lzetp < 0.5, lzpet_u * 2.0 * lzetp, lzpet_u)
    else:
        lzpet_u = torch.where(lzrat < 1.0, lzetp * lzrat * rempet,
                              lzetp * rempet)
    lzpet = torch.where(full_seg, rempet * lzetp, lzpet_u)
    lzet = torch.where(c, torch.minimum(lzpet, lzs - 0.02), z)
    lzs = lzs - lzet
    rempet = rempet - lzet

    taet = baset + cepe + uzet + agwet + lzet
    pero = suro + ifwo + agwo
    pers = ceps + surs + ifws + uzs + lzs + agws

    new_state = PwaterState(ceps, surs, uzs, ifws, lzs, agws, gwvs,
                            rlzrat, lzfrac, rparm, petadj)
    fluxes = {
        'SUPY': supy, 'PET': pet, 'SURI': suri, 'INFIL': infil, 'UZI': uzi,
        'IFWI': ifwi, 'SURO': suro, 'IFWO': ifwo, 'PERC': perc, 'LZI': lzi,
        'AGWI': agwi, 'IGWI': igwi, 'AGWO': agwo, 'PERO': pero,
        'BASET': baset, 'CEPE': cepe, 'UZET': uzet, 'AGWET': agwet,
        'LZET': lzet, 'TAET': taet, 'PERS': pers, 'INFFAC': inffac + z,
    }
    return new_state, fluxes


def simulate_pwater(state, supy, pet, params, delt60, dayfg=None,
                    flags: PwaterFlags = PwaterFlags(), snow=None, hrfg=None,
                    icefg=0, inf_hours=None):
    """Loop ``pwater_step`` over time.

    supy, pet : [nsteps, ngrid, nmul] (in/interval): PREC and PETINP.
    snow : optional dict of [nsteps, ...] SNOW outputs (RAINF, SNOCOV, WYIELD,
        AIRTMP, PACKI) -> CSNOFG = 1.
    params : dict; each value is either [ngrid, nmul] (static) or
        [nsteps, ngrid, nmul] (dynamic).
    dayfg : sequence of bools (default: all True, i.e. daily run).
    Returns (final_state, dict of [nsteps, ngrid, nmul] fluxes, list of states).
    """
    nsteps = supy.shape[0]
    if dayfg is None:
        dayfg = [True] * nsteps
    out, states = {}, []
    for t in range(nsteps):
        p_t = {k: (v[t] if v.ndim == 3 else v) for k, v in params.items()}
        sn_t = None if snow is None else {k: v[t] for k, v in snow.items()}
        hr = True if hrfg is None else bool(hrfg[t])
        sup, pe, inffac, petadj = pwater_supply(state, supy[t], pet[t], p_t,
                                                sn_t, hr, icefg)
        state, flux = pwater_step(state, sup, pe, p_t, delt60,
                                  bool(dayfg[t]), flags, inffac, petadj, inf_hours)
        for k, v in flux.items():
            out.setdefault(k, []).append(v)
        states.append(state)
    out = {k: torch.stack(v, 0) for k, v in out.items()}
    return state, out, states


# SMOOTHING NOTES (not applied yet; candidates, to be decided with tests):
# 1. DIVISN/IMIN-IMAX: piecewise quadratic, already C1 in msupy -> no change.
# 2. Thresholds that zero gradients over whole regions: perc (d > 0.01),
#    lzs > 0.02 (LZET), uzs > 0.001 (UZET), value > 2e-5 (interflow dump),
#    psur > 0.0002 (routing). Candidates for sigmoid/softplus if gradient
#    tests show dead parameters.
# 3. LZFRAC caching (cache_lzfrac=True) makes LZFRAC a stale value; for
#    training use cache_lzfrac=False (documented deviation from HSP2).
# 4. Newton loop in PROUTE: unrolled; implicit-function gradient is an
#    alternative if memory/time is an issue.
