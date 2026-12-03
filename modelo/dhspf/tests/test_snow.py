"""SNOW/ATEMP: equivalence with HSP2, mass balance, gradients (sections 6.1-6.3)."""
import itertools
import os

import numpy as np
import pytest
import torch

from dhspf.models.hspf.pwater import PwaterFlags, init_pwater_state, simulate_pwater
from dhspf.models.hspf.snow import (LAPSE, _SVP, SnowFlags, atemp, init_snow_state,
                                    snow_step)
from tests._common import INIT, random_params
from tests._snow_common import SNOW_INIT, SNOW_PARAMS, hourly_met, to_daily

HSP2_SRC = os.environ.get('HSP2_SRC')
needs_hsp2 = pytest.mark.skipif(not HSP2_SRC, reason='HSP2_SRC not set')
ATOL = 1e-9
OUT = ['SNOWF', 'RAINF', 'PRAIN', 'SNOWE', 'WYIELD', 'MELT', 'SNOCOV', 'PACKF',
       'PACKI', 'PACKW', 'PDEPTH', 'PAKTMP', 'NEGHTS', 'COVINX', 'XLNMLT', 'SKYCLR',
       'SNOTMP', 'DEWTMP', 'RDENPF']
NG = 3
D = torch.float64


def _met(daily, ndays=240, seed=1):
    met, cal = hourly_met(ndays, seed=seed)
    if daily:
        met, cal = to_daily(met, cal)
    return met, cal, (1440.0 if daily else 60.0)


def _psets(seed=5):
    rng = np.random.default_rng(seed); u = rng.uniform
    return [dict(SNOW_PARAMS, SHADE=u(0, .6), SNOWCF=u(1, 1.5), COVIND=u(.5, 4),
                 RDCSN=u(.1, .25), TSNOW=u(31, 34), SNOEVP=u(0, .5), CCFACT=u(.5, 1.5),
                 MWATER=u(.01, .1), MGMELT=u(0, .05), KMELT=u(.02, .12), TBASE=u(30, 34))
            for _ in range(NG)]


def run_torch_snow(met, cal, delt, params, init, flags, dtype=D):
    T = len(met['PREC'])
    P = {k: torch.tensor([[q[k]] for q in params], dtype=dtype) for k in params[0]}
    st = init_snow_state((NG, 1), dict(init, TSNOW=P['TSNOW']), P['COVIND'],
                         bool(cal['HR6IND'][0]), dtype=dtype)
    X = {k: torch.tensor(v, dtype=dtype)[:, None, None].expand(T, NG, 1) for k, v in met.items()}
    out = {k: [] for k in OUT}
    for t in range(T):
        f = {k: X[k][t] for k in ('DTMPG', 'WINMOV', 'SOLRAD', 'CLOUD')}
        st, fx = snow_step(st, X['AIRTMP'][t], X['PREC'][t], f, P, delt,
                           bool(cal['HRFG'][t]), bool(cal['HR6IND'][t]),
                           bool(cal['SEASONS'][t]), flags)
        for k in OUT:
            out[k].append(fx[k])
    return {k: torch.stack(v) for k, v in out.items()}, X


@needs_hsp2
def test_atemp_equivalence():
    from tests.reference.hsp2_snow_ref import load_hsp2_atemp
    m = load_hsp2_atemp(HSP2_SRC)
    met, cal = hourly_met(30, seed=2)
    T = len(met['PREC'])
    lap = np.tile(LAPSE, T // 24)
    ts = dict(PREC=met['PREC'], GATMP=met['AIRTMP'], LAPSE=lap)
    m._atemp_({'k': 60 * 0.000833, 'ELDAT': 500.0, 'steps': float(T), 'errlen': 0.0}, ts)
    sim = atemp(torch.tensor(met['AIRTMP']), torch.tensor(met['PREC']), 500.0,
                torch.tensor(lap), 60.0)
    assert np.abs(sim.numpy() - ts['AIRTMP']).max() <= ATOL


@needs_hsp2
@pytest.mark.parametrize('daily,snopfg,icefg,cloudfg',
                         list(itertools.product([False, True], [0, 1], [0, 1], [0, 1])))
def test_snow_and_coupled_pwater_equivalence(daily, snopfg, icefg, cloudfg):
    from tests.reference.hsp2_pwater_ref import load_hsp2_pwater, run_reference
    from tests.reference.hsp2_snow_ref import load_hsp2_snow, run_snow_reference
    msnow, mpw = load_hsp2_snow(HSP2_SRC), load_hsp2_pwater(HSP2_SRC)
    met, cal, delt = _met(daily)
    fl = dict(SNOPFG=snopfg, ICEFG=icefg, CLOUDFG=cloudfg)
    ps = _psets()
    init = dict(SNOW_INIT, XLNMLT=0.2 if icefg else 0.0)
    refs = [run_snow_reference(msnow, _SVP, met, q, init, fl, delt, cal['HRFG'],
                               cal['HR6IND'], cal['SEASONS'])[0] for q in ps]
    out, X = run_torch_snow(met, cal, delt, ps, init, SnowFlags(**fl))
    for k in OUT:
        ref = np.nan_to_num(np.stack([r[k] for r in refs], 1), nan=0.0)
        err = np.abs(out[k][:, :, 0].numpy() - ref).max()
        assert err <= ATOL, f'SNOW {k}: {err:.3e}'

    # PWATER with CSNOFG = 1, driven by the SNOW outputs
    pw = random_params(NG, seed=3)
    for q in pw:
        q.update(FOREST=0.2, PETMAX=40.0, PETMIN=35.0, FZG=1.0, FZGL=0.1)
    pr = [run_reference(mpw, met['PREC'], cal['PETINP'], q, INIT, {}, delt, cal['DAYFG'],
                        snow=dict(AIRTMP=met['AIRTMP'],
                                  **{k: refs[i][k] for k in ('PACKI', 'RAINF', 'SNOCOV', 'WYIELD')}),
                        hrfg=cal['HRFG'], icefg=icefg)[0] for i, q in enumerate(pw)]
    T = len(met['PREC'])
    PP = {k: torch.tensor([[q[k]] for q in pw], dtype=D) for k in pw[0]}
    s0 = init_pwater_state((NG, 1), dtype=D, **{k.lower(): v for k, v in INIT.items()})
    sn = {k: out[k] for k in ('RAINF', 'SNOCOV', 'WYIELD', 'PACKI')}
    sn['AIRTMP'] = X['AIRTMP']
    pet = torch.tensor(cal['PETINP'], dtype=D)[:, None, None].expand(T, NG, 1)
    _, po, _ = simulate_pwater(s0, X['PREC'], pet, PP, delt / 60.0, cal['DAYFG'],
                               PwaterFlags(), snow=sn, hrfg=cal['HRFG'], icefg=icefg)
    for k in ('PERO', 'TAET', 'SUPY', 'PET', 'PERS', 'INFIL', 'SURO', 'IFWO', 'AGWO'):
        ref = np.stack([r[k] for r in pr], 1)
        err = np.abs(po[k][:, :, 0].numpy() - ref).max()
        assert err <= ATOL, f'PWATER {k}: {err:.3e}'


@pytest.mark.parametrize('snopfg', [0, 1])
@pytest.mark.parametrize('tau', [0.0, 1.0])
def test_snow_mass_balance(snopfg, tau):
    met, cal, delt = _met(True, ndays=365)
    out, _ = run_torch_snow(met, cal, delt, _psets(), SNOW_INIT,
                            SnowFlags(SNOPFG=snopfg, partition_tau=tau))
    pack = torch.cat([torch.zeros(1, NG, 1, dtype=D), out['PACKF'] + out['PACKW']])
    resid = torch.diff(pack, dim=0) - (out['SNOWF'] + out['PRAIN'] - out['SNOWE'] - out['WYIELD'])
    assert resid.abs().max() <= 1e-10
    for k in ('PACKF', 'PACKW', 'PACKI', 'PDEPTH', 'WYIELD'):
        assert (out[k] >= -1e-12).all(), k


def _snow_total(theta, names, met, cal, flags):
    T = len(met['PREC'])
    P = {k: torch.tensor([[v]], dtype=D) for k, v in SNOW_PARAMS.items()}
    for i, k in enumerate(names):
        P[k] = theta[i].reshape(1, 1)
    st = init_snow_state((1, 1), dict(SNOW_INIT, TSNOW=P['TSNOW']), P['COVIND'], True, dtype=D)
    wy = []
    for t in range(T):
        f = {k: torch.tensor([[met[k][t]]], dtype=D) for k in ('DTMPG', 'WINMOV', 'SOLRAD', 'CLOUD')}
        st, fx = snow_step(st, torch.tensor([[met['AIRTMP'][t]]], dtype=D),
                           torch.tensor([[met['PREC'][t]]], dtype=D), f, P, 1440.0,
                           True, True, bool(cal['SEASONS'][t]), flags)
        wy.append(fx['WYIELD'])
    return torch.cumsum(torch.cat(wy), 0).sum()  # timing-sensitive functional


@pytest.mark.parametrize('snopfg,names', [
    (0, ['SNOWCF', 'SHADE', 'SNOEVP', 'CCFACT', 'MWATER', 'MGMELT']),
    (1, ['SNOWCF', 'MWATER', 'MGMELT', 'KMELT', 'TBASE', 'COVIND']),
])
def test_snow_gradients_finite_nonzero(snopfg, names):
    met, cal, _ = _met(True, ndays=300)
    theta = torch.tensor([SNOW_PARAMS[k] for k in names], dtype=D, requires_grad=True)
    _snow_total(theta, names, met, cal, SnowFlags(SNOPFG=snopfg)).backward()
    assert torch.isfinite(theta.grad).all()
    zero = [k for k, g in zip(names, theta.grad.tolist()) if g == 0.0]
    assert not zero, f'zero gradient: {zero}'


def test_tsnow_gradient_needs_smoothing():
    """Exact partition: TSNOW only enters a comparison (step function), so the
    output is not even connected to TSNOW in the autograd graph (no grad_fn).
    Smoothed partition (partition_tau > 0): finite, non-zero gradient."""
    met, cal, _ = _met(True, ndays=300)
    theta = torch.tensor([SNOW_PARAMS['TSNOW']], dtype=D, requires_grad=True)
    out = _snow_total(theta, ['TSNOW'], met, cal, SnowFlags(partition_tau=0.0))
    assert not out.requires_grad          # no path from TSNOW to the output
    theta = torch.tensor([SNOW_PARAMS['TSNOW']], dtype=D, requires_grad=True)
    _snow_total(theta, ['TSNOW'], met, cal, SnowFlags(partition_tau=1.0)).backward()
    assert torch.isfinite(theta.grad).all() and theta.grad.item() != 0.0


def test_snow_gradcheck_small():
    """MGMELT is excluded: at this test point the functional has a kink in
    MGMELT (GMELT threshold PACKF <= GMELTR; central differences with
    h = 1e-7 and 1e-5 disagree), which would make gradcheck fail spuriously."""
    met, cal, _ = _met(True, ndays=240)
    names = ['SNOWCF', 'KMELT', 'TBASE']
    theta = torch.tensor([SNOW_PARAMS[k] for k in names], dtype=D, requires_grad=True)
    f = lambda th: _snow_total(th, names, met, cal, SnowFlags(SNOPFG=1))  # noqa: E731
    assert torch.autograd.gradcheck(f, (theta,), eps=1e-7, atol=1e-5, rtol=1e-3)
