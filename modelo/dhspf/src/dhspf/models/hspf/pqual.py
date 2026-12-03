"""PERLND PQUAL -- differentiable PyTorch port (one constituent, e.g. NO3-N).

Source converted
----------------
HSPsquared ``src/hsp2/hsp2/PQUAL.py``: ``_pqual_`` (subroutines QUALOF,
QUALIF, QUALGW; RESPEC, LGPL2; port of HSPF HPERQUA.FOR).

Equations
---------
HSPF User Manual, Module Section PQUAL 4.2(1).7 (p. 87-89): eq. (3) deposition
SQO = SQO + ADFX + PREC*ADCN; eq. (4) washoff SOQO = SQO*(1 - exp(-SURO*WSFAC));
eq. (5) daily SQO = ACQOP + SQOS*(1 - REMQOP); eq. (6) REMQOP = ACQOP/SQOLIM;
eq. (7) WSFAC = 2.30/WSQOP. QUALIF/QUALGW: fixed concentrations IOQC/AOQC.
Inputs: Table-type QUAL-INPUT (p. 369-370).

Scope (dHSPF, decision A1 of 2026-11-11)
-----------------------------------------
* QUALOF (QSOFG = 1 or 2), QUALIF (QIFWFG), QUALGW (QAGWFG). QUALSD
  (sediment-associated, QSDFG) is not ported (no SEDMNT in dHSPF).
* qty = lb (English units); IOQC/AOQC given in mg/L, as HSP2 with
  VIQCFG/VAQCFG = 3 (factor 3630 * 6.238e-5 to lb/ac-in).
* Lateral inflow (SLIQO, ILIQC, ALIQC; *LIFAC) not used: HSP2 itself marks
  SLIQSP/SLIQO as "undefined name"; with the HSP2 defaults (zeros, LIFAC = 0)
  they have no effect, which is what this port reproduces.
* Branches exact (torch.where with guarded non-selected values).
Tensors [ngrid, nmul]; fluxes lb/ac per interval; water in in/interval.
"""

from typing import NamedTuple

import torch

from dhspf.models.hspf.pwater import _safe, _zeros

MGL_TO_LB_PER_ACIN = 3630.0 * 6.238e-5   # HSP2 PQUAL (VIQCFG = 3): mg/L -> lb/ac-in
PQUAL_PARAMS = ('ACQOP', 'SQOLIM', 'WSQOP', 'IOQC', 'AOQC')


class PqualState(NamedTuple):
    SQO: torch.Tensor          # storage of QUALOF on the surface, lb/ac


class PqualFlags(NamedTuple):
    QSOFG: int = 1
    QIFWFG: int = 1
    QAGWFG: int = 1


def init_pqual_state(shape, dtype=torch.float32, device=None, sqo=0.0):
    return PqualState(torch.full(shape, sqo, dtype=dtype, device=device))


def pqual_step(state: PqualState, suro, ifwo, agwo, prec, p: dict, delt60: float,
               dayfg: bool = True, flags: PqualFlags = PqualFlags(), adfx=None, adcn=None):
    """Advance PQUAL one interval.

    suro, ifwo, agwo : PWATER outflows (in/interval); prec (in/interval).
    p : ACQOP (lb/ac/day), SQOLIM (lb/ac), WSQOP (in/hr), IOQC, AOQC (mg/L).
    adfx : dry/total deposition flux (lb/ac/interval) -- dHSPF uses it for the
           gTREND N load reaching the surface store (decision A1);
    adcn : wet deposition concentration (lb/ft3), HSP2 PQADCN.
    Returns (PqualState, fluxes lb/ac/interval).
    """
    sqo = state.SQO
    z = _zeros(suro)
    soqo = z
    if flags.QSOFG:
        acqop, sqolim = p['ACQOP'], p['SQOLIM']
        # REMQOP = ACQOP/SQOLIM (eq. 6). HSP2 does not check it; REMQOP > 1
        # (SQOLIM < ACQOP) makes eq. 5 oscillate and blow up (found in the float32
        # test, 2026-11-11). Capped at 1 here: identical to HSP2 for all valid
        # inputs (SQOLIM >= ACQOP).
        remqop = torch.clamp(acqop / sqolim, max=1.0)
        if flags.QSOFG == 1 and dayfg:
            sqo = acqop + sqo * (1.0 - remqop)
        adfxfx = z if adfx is None else adfx
        adcnfx = z if adcn is None else adcn * prec * 3630.0
        intot = adfxfx + adcnfx
        if flags.QSOFG == 2:
            pos = remqop > 0.0
            dummy = torch.clamp(remqop + intot / _safe(pos, acqop / _safe(pos, remqop)), max=1.0)
            sqo = acqop * (delt60 / 24.0) + sqo * torch.clamp(1.0 - dummy, min=0.0) ** (delt60 / 24.0)
        sqo = sqo + intot
        wsfac = 2.30 / p['WSQOP']
        x = suro * wsfac
        wash = (suro > 0.0) & (sqo > 0.0) & (x >= 1.0e-5)
        soqo = torch.where(wash, sqo * (1.0 - torch.exp(-_safe(wash, x, 0.0))), z)
        sqo = sqo - soqo
    else:
        # HSP2: sqo = 0 when the constituent is not a QUALOF (and deposition
        # is an error there; it is ignored here)
        sqo = z
        adfxfx = adcnfx = z
    ioqual = z
    aoqual = z
    if flags.QIFWFG:
        ioqual = torch.where(ifwo > 0.0, p['IOQC'] * MGL_TO_LB_PER_ACIN * ifwo, z)
    if flags.QAGWFG:
        aoqual = torch.where(agwo > 0.0, p['AOQC'] * MGL_TO_LB_PER_ACIN * agwo, z)
    poqual = soqo + ioqual + aoqual
    fx = {'SOQO': soqo, 'SOQUAL': soqo, 'IOQUAL': ioqual, 'AOQUAL': aoqual,
          'POQUAL': poqual, 'SQO': sqo, 'PQADDR': adfxfx, 'PQADWT': adcnfx,
          'PQADEP': adfxfx + adcnfx}
    return PqualState(sqo), fx


def conc_mgl(load_lb_ac, water_in):
    """Concentration (mg/L) of a load (lb/ac) in a water depth (in); NaN where no water."""
    pos = water_in > 0.0
    return torch.where(pos, load_lb_ac / (_safe(pos, water_in) * MGL_TO_LB_PER_ACIN),
                       torch.full_like(water_in, float('nan')))


def simulate_pqual(state, suro, ifwo, agwo, prec, params, delt60, flags=PqualFlags(),
                   adfx=None, adcn=None, dayfg=None):
    nsteps = suro.shape[0]
    out = {}
    for t in range(nsteps):
        p_t = {k: (v[t] if v.ndim == 3 else v) for k, v in params.items()}
        state, fx = pqual_step(state, suro[t], ifwo[t], agwo[t], prec[t], p_t, delt60,
                               True if dayfg is None else bool(dayfg[t]), flags,
                               None if adfx is None else adfx[t],
                               None if adcn is None else adcn[t])
        for k, v in fx.items():
            out.setdefault(k, []).append(v)
    return state, {k: torch.stack(v, 0) for k, v in out.items()}
