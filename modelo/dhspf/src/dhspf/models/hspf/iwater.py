"""IMPLND IWATER -- differentiable PyTorch port.

Source converted
----------------
HSPsquared ``src/hsp2/hsp2/IWATER.py``: ``_iwater_`` (RETN, IROUTE, EVRETN;
RESPEC, LGPL2; port of HSPF HIMPWAT.FOR).

Equations
---------
HSPF User Manual, Module Section IWATER (4.2(2).3) and IMPLND input
IWAT-PARM1..3 (p. 465-468).

Conventions as in pwater.py: tensors [ngrid, nmul], English units (inches,
in/interval), exact branches with torch.where, guarded non-selected branches.

Differences from PWATER/PROUTE that are reproduced on purpose (HSP2 code):
* Newton routing uses SSUPR = SURI/DELT60 (not (PSUR-SURS)/DELT60), stops on
  |dsuro/suro| without a zero guard, and has no "SURO <= 1e-10 -> 0" rounding.
* RTOPFG = 1 uses SURI**0.6 and exponent 1.67 (PWATER uses 1.667).
* EVRETN does not test PET > 0: with negative PETINP, IMPEV < 0 and RETS grows.
  Option ``neg_pet_zero=True`` sets negative PET to 0 (deviation from HSP2).
* PETADJ (CSNOFG = 1) = 1 - SNOCOV (no FOREST term), then the PETMAX/PETMIN
  rules as in HSP2 (order: PETMIN first, then the 0.5 cap).
Not implemented: lateral inflow SURLI (RTLIFG), monthly RETSC/NSUR.
"""

from typing import NamedTuple

import torch

from dhspf.models.hspf.pwater import _safe, _zeros

IWATER_PARAMS = ('RETSC', 'NSUR', 'LSUR', 'SLSUR')


class IwaterState(NamedTuple):
    RETS: torch.Tensor     # retention storage, in
    SURS: torch.Tensor     # surface detention storage, in
    PETADJ: torch.Tensor   # PET adjustment held between HRFG (CSNOFG = 1)


class IwaterFlags(NamedTuple):
    RTOPFG: int = 0
    newton_maxiter: int = 100
    newton_tol: float = 0.01
    newton_check_every: int = 0     # as in PwaterFlags
    neg_pet_zero: bool = False      # dHSPF option; False = exact HSP2


def init_iwater_state(shape, dtype=torch.float32, device=None, rets=0.0, surs=0.0):
    def full(v):
        return torch.full(shape, v, dtype=dtype, device=device)
    return IwaterState(full(rets), full(surs), full(1.0))


def iwater_supply(state, prec, petinp, p, snow=None, hrfg=True):
    """SUPY and PET for IMPLND (HSP2 ``_iwater_`` head of the loop)."""
    if snow is None:
        return prec, petinp, state.PETADJ
    snocov = snow['SNOCOV']
    supy = snow['RAINF'] * (1.0 - snocov) + snow['WYIELD']
    petadj = state.PETADJ
    if hrfg:
        pa = 1.0 - snocov
        at = snow['AIRTMP']
        cold = torch.where(at < p['PETMIN'], torch.zeros_like(pa), pa)
        cold = torch.where(cold > 0.5, torch.full_like(cold, 0.5), cold)
        petadj = torch.where(at < p['PETMAX'], cold, pa)
    return supy, petinp * petadj, petadj


def _iroute(msupy, suri, surs, dec, src, delt60, flags: IwaterFlags):
    """HSP2 IWATER IROUTE (both RTOPFG options)."""
    route = msupy > 0.0002
    m_r = _safe(route, msupy)
    z = _zeros(msupy)
    eps = 1.0e-12
    if flags.RTOPFG:
        sursm = (surs + m_r) * 0.5
        pos = suri > 0.0
        d = dec * _safe(pos, suri) ** 0.6
        inc = pos & (d > sursm)
        surse = _safe(inc, d)
        dummy = torch.where(inc, sursm * (1.0 + 0.6 * (sursm / surse) ** 3), sursm * 1.6)
        tsuro = delt60 * src * torch.clamp(dummy, min=0.0) ** 1.67
        over = tsuro > m_r
        suro_r = torch.where(over, m_r, tsuro)
        surs_r = torch.where(over, z, m_r - suro_r)
    else:
        ssupr = suri / delt60
        pos = ssupr > 0.0
        surse = torch.where(pos, dec * _safe(pos, ssupr) ** 0.6, z)
        surse_s = _safe(pos, surse)
        sursnw = m_r
        suro = z
        done = ~route
        k_check = flags.newton_check_every or (4 if getattr(msupy, 'is_cuda', False) else 1)
        n_iter = 0 if bool(done.all()) else flags.newton_maxiter
        for it in range(n_iter):
            sw = torch.clamp(sursnw, min=eps)
            ratio = torch.where(pos, sw / surse_s, torch.full_like(sw, 1.0e30))
            le1 = ratio <= 1.0
            r_s = _safe(le1, ratio, 0.0)
            fact = torch.where(le1, 1.0 + 0.6 * r_s ** 3, torch.full_like(sw, 1.6))
            ffact = (delt60 * src * fact ** 1.667) * (sw ** 1.667)
            fsuro = ffact - suro
            dfact = -1.667 * ffact
            dfsuro = dfact / sw - 1.0
            dterm = dfact / (fact * surse_s) * 1.8 * r_s ** 2
            dfsuro = torch.where(le1, dfsuro + dterm, dfsuro)
            dsuro = fsuro / dfsuro
            suro_new = suro - dsuro
            nz = suro_new != 0.0
            # numba semantics: x/0 -> inf (not converged)
            change = torch.where(nz, torch.abs(dsuro / _safe(nz, suro_new)),
                                 torch.full_like(suro_new, float('inf')))
            suro = torch.where(done, suro, suro_new)
            sursnw = torch.where(done, sursnw, m_r - suro_new)
            done = done | (change < flags.newton_tol)
            if (it + 1) % k_check == 0 and bool(done.all()):
                break
        suro_r, surs_r = suro, sursnw
    suro = torch.where(route, suro_r, msupy)
    surs = torch.where(route, surs_r, z)
    return suro, surs


def iwater_step(state: IwaterState, supy, pet, p: dict, delt60: float,
                flags: IwaterFlags = IwaterFlags(), petadj=None):
    """Advance IWATER one interval. Returns (IwaterState, fluxes in/interval).

    p: RETSC (in), NSUR, LSUR (ft), SLSUR. SURLI = 0 (RTLIFG irrelevant).
    """
    rets, surs, petadj0 = state
    petadj = petadj0 if petadj is None else petadj
    z = _zeros(supy)
    # RETN
    rets = rets + supy
    reto = torch.clamp(rets - p['RETSC'], min=0.0)
    rets = rets - reto
    suri = reto
    # IROUTE
    msupy = suri + surs
    dummy = p['NSUR'] * p['LSUR']
    dec = 0.00982 * (dummy / torch.sqrt(p['SLSUR'])) ** 0.6
    src = 1020.0 * torch.sqrt(p['SLSUR']) / dummy
    suro, surs = _iroute(msupy, suri, surs, dec, src, delt60, flags)
    # EVRETN (no PET > 0 test in HSP2)
    pe = torch.clamp(pet, min=0.0) if flags.neg_pet_zero else pet
    has = rets > 0.0
    impev = torch.where(has, torch.minimum(pe, rets), z)
    rets = rets - impev
    new = IwaterState(rets, surs, petadj)
    flux = {'SUPY': supy, 'PET': pet, 'SURI': suri, 'SURO': suro, 'IMPEV': impev,
            'RETS': rets, 'SURS': surs, 'IMPS': rets + surs}
    return new, flux


def simulate_iwater(state, supy, pet, params, delt60, flags=IwaterFlags(),
                    snow=None, hrfg=None):
    """Loop iwater_step over time; supy = PREC when snow is None."""
    nsteps = supy.shape[0]
    out = {}
    for t in range(nsteps):
        p_t = {k: (v[t] if v.ndim == 3 else v) for k, v in params.items()}
        sn = None if snow is None else {k: v[t] for k, v in snow.items()}
        hr = True if hrfg is None else bool(hrfg[t])
        sup, pe, pa = iwater_supply(state, supy[t], pet[t], p_t, sn, hr)
        state, fx = iwater_step(state, sup, pe, p_t, delt60, flags, pa)
        for k, v in fx.items():
            out.setdefault(k, []).append(v)
    return state, {k: torch.stack(v, 0) for k, v in out.items()}
