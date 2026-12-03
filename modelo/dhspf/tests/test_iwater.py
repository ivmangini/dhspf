"""Tests for IMPLND IWATER (project section 6, items 1-3).

Equivalence: torch port vs HSP2 ``_iwater_`` (float64, |dev| <= 1e-9 in);
requires env var HSP2_SRC (skipped otherwise).
"""
import itertools
import os

import numpy as np
import pytest
import torch

from dhspf.models.hspf.iwater import IwaterFlags, init_iwater_state, simulate_iwater
from tests._common import daily_forcing, expand_series, hourly_from_daily

HSP2_SRC = os.environ.get('HSP2_SRC')
ATOL = 1e-9
OUT = ['SUPY', 'PET', 'SURI', 'SURO', 'IMPEV', 'RETS', 'SURS']
NG = 4
BASE = dict(RETSC=0.1, NSUR=0.1, LSUR=400.0, SLSUR=0.01, PETMAX=40.0, PETMIN=35.0)


def _params(rng, n):
    return [dict(RETSC=rng.uniform(0, 0.3), NSUR=10 ** rng.uniform(-3, 0),
                 LSUR=rng.uniform(50, 800), SLSUR=10 ** rng.uniform(-4, -0.5),
                 PETMAX=40.0, PETMIN=35.0) for _ in range(n)]


def _tp(plist, dtype=torch.float64):
    return {k: torch.tensor([[q[k]] for q in plist], dtype=dtype) for k in plist[0]}


def _forcing(hourly, seed):
    p, pet = daily_forcing(200, seed=seed)
    if hourly:
        p, pet, _ = hourly_from_daily(p, pet)
    return p, pet


def _snow(rng, prec):
    T = len(prec)
    return dict(AIRTMP=rng.uniform(25, 50, T), RAINF=prec * rng.uniform(0, 1, T),
                SNOCOV=np.clip(rng.uniform(-0.5, 1.2, T), 0, 1),
                WYIELD=np.where(rng.random(T) < 0.2, rng.uniform(0, 0.3, T), 0.0))


@pytest.mark.skipif(not HSP2_SRC, reason='HSP2_SRC not set')
@pytest.mark.parametrize('hourly,rtopfg,csnofg',
                         list(itertools.product([False, True], [0, 1], [0, 1])))
def test_equivalence_hsp2(hourly, rtopfg, csnofg):
    from tests.reference.hsp2_iwater_ref import load_hsp2_iwater, run_iwater_reference
    mod = load_hsp2_iwater(HSP2_SRC)
    rng = np.random.default_rng(10 * hourly + 2 * rtopfg + csnofg)
    prec, pet = _forcing(hourly, seed=3)
    T = len(prec)
    delt = 60.0 if hourly else 1440.0
    hr1 = np.zeros(T); hr1[0] = 1
    if hourly:
        hr1[::24] = 1
    hrfg = (rng.random(T) < 0.5).astype(float); hrfg[0] = 1
    snow = _snow(rng, prec) if csnofg else None
    ps = _params(rng, NG)
    init = dict(RETS=0.05, SURS=0.01)
    refs = []
    for q in ps:
        ts, err = run_iwater_reference(mod, prec, pet, q, init, rtopfg, delt, snow,
                                       hrfg if csnofg else None, hr1)
        assert err.sum() == 0
        refs.append(ts)
    st = init_iwater_state((NG, 1), torch.float64, rets=0.05, surs=0.01)
    sn = None if snow is None else {k: expand_series(v, NG) for k, v in snow.items()}
    _, out = simulate_iwater(st, expand_series(prec, NG), expand_series(pet, NG), _tp(ps),
                             delt / 60.0, IwaterFlags(RTOPFG=rtopfg), sn,
                             hrfg if csnofg else None)
    for k in OUT:
        ref = np.stack([r[k] for r in refs], 1)
        dev = np.abs(out[k][:, :, 0].numpy() - ref).max()
        assert dev <= ATOL, f'{k}: {dev:.2e}'
    assert out['SURO'].sum() > 0


@pytest.mark.parametrize('rtopfg', [0, 1])
def test_mass_balance(rtopfg):
    """d(RETS+SURS) = SUPY - SURO - IMPEV at every step."""
    rng = np.random.default_rng(1)
    prec, pet = _forcing(False, seed=2)
    st = init_iwater_state((NG, 1), torch.float64, rets=0.05, surs=0.01)
    _, out = simulate_iwater(st, expand_series(prec, NG), expand_series(pet, NG),
                             _tp(_params(rng, NG)), 24.0, IwaterFlags(RTOPFG=rtopfg))
    imps = torch.cat([torch.full((1, NG, 1), 0.06, dtype=torch.float64), out['IMPS']])
    err = (imps[1:] - imps[:-1]) - (out['SUPY'] - out['SURO'] - out['IMPEV'])
    assert err.abs().max() < 1e-12


def _run_theta(theta, names, P, PET, rtopfg, dtype=torch.float64):
    p = {k: torch.full((1, 1), v, dtype=dtype) for k, v in BASE.items()}
    for i, k in enumerate(names):
        p[k] = theta[i].reshape(1, 1)
    st = init_iwater_state((1, 1), dtype)
    _, out = simulate_iwater(st, P, PET, p, 24.0, IwaterFlags(RTOPFG=rtopfg))
    return out


@pytest.mark.parametrize('rtopfg', [0, 1])
def test_gradcheck_small(rtopfg):
    p, pet = daily_forcing(10, seed=4)
    p[2], p[6] = 1.5, 2.5
    P, PET = expand_series(p, 1), expand_series(pet, 1)
    names = ['RETSC', 'NSUR']
    theta = torch.tensor([0.13, 0.1], dtype=torch.float64, requires_grad=True)

    def f(th):
        out = _run_theta(th, names, P, PET, rtopfg)
        return torch.stack([out['SURO'].sum(), out['IMPEV'].sum(), out['SURS'][-1].sum()])

    assert torch.autograd.gradcheck(f, (theta,), eps=1e-7, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize('rtopfg', [0, 1])
def test_gradients_finite_nonzero(rtopfg):
    p, pet = daily_forcing(365, seed=1)
    P, PET = expand_series(p, 1), expand_series(pet, 1)
    names = ['RETSC', 'NSUR']
    theta = torch.tensor([0.1, 0.1], dtype=torch.float64, requires_grad=True)
    out = _run_theta(theta, names, P, PET, rtopfg)
    # SURO with a time weight so that NSUR (timing only) has a gradient
    w = torch.linspace(0, 1, P.shape[0], dtype=torch.float64)[:, None, None]
    ((out['SURO'] * w).sum() + out['IMPEV'].sum()).backward()
    g = theta.grad
    assert torch.isfinite(g).all()
    assert (g != 0).all(), dict(zip(names, g.tolist()))


@pytest.mark.parametrize('rtopfg', [0, 1])
def test_float32_robustness_random_parameters(rtopfg):
    """Random parameters over the bounds (RETSC [0,10], NSUR [0.001,1] log),
    float32, 500 basins x 365 days: finite outputs and gradients."""
    torch.manual_seed(0)
    n = 500
    raw = torch.randn(2, n, 1) * 1.5
    raw.requires_grad_(True)
    u = torch.sigmoid(raw)
    p = {'RETSC': 10.0 * u[0], 'NSUR': 10.0 ** (-3.0 + 3.0 * u[1]),
         'LSUR': torch.full((n, 1), 400.0), 'SLSUR': torch.full((n, 1), 0.001)}
    pr, pet = daily_forcing(365, seed=7)
    pr[::50] *= 6
    P = expand_series(pr, n, torch.float32)
    PET = expand_series(pet, n, torch.float32)
    st = init_iwater_state((n, 1), torch.float32)
    _, out = simulate_iwater(st, P, PET, p, 24.0, IwaterFlags(RTOPFG=rtopfg))
    assert torch.isfinite(out['SURO']).all()
    out['SURO'].sum().backward()
    assert torch.isfinite(raw.grad).all()
