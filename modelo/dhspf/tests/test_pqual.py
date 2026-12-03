"""Tests for PERLND PQUAL (project section 6, items 1-3) and its Hspf coupling.

Equivalence: torch port vs HSP2 ``_pqual_`` (float64, |dev| <= 1e-10 lb/ac);
requires env var HSP2_SRC (skipped otherwise).
"""
import itertools
import os

import numpy as np
import pytest
import torch

from dhspf.models.hspf.hspf import Hspf
from dhspf.models.hspf.pqual import (MGL_TO_LB_PER_ACIN, PqualFlags, init_pqual_state,
                                     pqual_step, simulate_pqual)

HSP2_SRC = os.environ.get('HSP2_SRC')
NG, T = 5, 400
OUT = ('SOQO', 'IOQUAL', 'AOQUAL', 'POQUAL', 'SQO')


def _flows(rng, hourly=False):
    s = 1 / 24 if hourly else 1
    suro = np.where(rng.random(T) < 0.3, rng.gamma(0.5, 0.2 * s, T), 0.0)
    ifwo = np.where(rng.random(T) < 0.7, rng.gamma(0.8, 0.05 * s, T), 0.0)
    agwo = rng.uniform(0, 0.04 * s, T)
    agwo[rng.integers(0, T, 20)] = 0
    prec = np.where(rng.random(T) < 0.3, rng.gamma(0.7, 0.4 * s, T), 0.0)
    return suro, ifwo, agwo, prec


def _params(rng, n=NG):
    return [dict(ACQOP=rng.uniform(0.01, 0.5), SQOLIM=rng.uniform(0.5, 5),
                 WSQOP=10 ** rng.uniform(-1, 0.5), IOQC=rng.uniform(0, 10),
                 AOQC=rng.uniform(0, 10)) for _ in range(n)]


def _X(a, dtype=torch.float64):
    return torch.tensor(np.asarray(a), dtype=dtype)[:, None, None].expand(-1, NG, 1).contiguous()


def _P(ps, dtype=torch.float64):
    return {k: torch.tensor([[q[k]] for q in ps], dtype=dtype) for k in ps[0]}


CASES = [c for c in itertools.product([0, 1, 2], [False, True], [False, True])
         if not (c[0] == 0 and c[2])]   # HSP2: deposition requires QUALOF


@pytest.mark.skipif(not HSP2_SRC, reason='HSP2_SRC not set')
@pytest.mark.parametrize('qsofg,hourly,dep', CASES)
def test_equivalence_hsp2(qsofg, hourly, dep):
    from tests.reference.hsp2_pqual_ref import load_hsp2_pqual, run_pqual_reference
    mod = load_hsp2_pqual(HSP2_SRC)
    rng = np.random.default_rng(100 * qsofg + 10 * hourly + dep)
    suro, ifwo, agwo, prec = _flows(rng, hourly)
    s = 1 / 24 if hourly else 1
    adfx = rng.uniform(0, 0.05 * s, T) if dep else None
    adcn = rng.uniform(0, 1e-5, T) if dep else None
    dayfg = np.zeros(T)
    dayfg[::24 if hourly else 1] = 1
    delt = 60.0 if hourly else 1440.0
    ps = _params(rng)
    refs = []
    for q in ps:
        ts, err = run_pqual_reference(mod, suro, ifwo, agwo, prec, q, qsofg, 1, 1, 0.3, delt,
                                      adfx, adcn, dayfg)
        assert err.sum() == 0
        refs.append(ts)
    st = init_pqual_state((NG, 1), torch.float64, sqo=0.3)
    _, out = simulate_pqual(st, _X(suro), _X(ifwo), _X(agwo), _X(prec), _P(ps), delt / 60.0,
                            PqualFlags(qsofg, 1, 1), None if adfx is None else _X(adfx),
                            None if adcn is None else _X(adcn), dayfg)
    for k in OUT:
        ref = np.stack([r['PQUAL1_' + k] for r in refs], 1)
        dev = np.abs(out[k][:, :, 0].numpy() - ref).max()
        assert dev <= 1e-10, f'{k}: {dev:.2e}'


@pytest.mark.parametrize('qsofg', [1, 2])
def test_surface_store_mass_balance(qsofg):
    """QSOFG=1: SQO_t = ACQOP + SQO_{t-1}(1-REMQOP) + ADFX - SOQO (daily step)."""
    rng = np.random.default_rng(3)
    suro, ifwo, agwo, prec = _flows(rng)
    adfx = rng.uniform(0, 0.05, T)
    ps = _params(rng)
    P = _P(ps)
    st = init_pqual_state((NG, 1), torch.float64, sqo=0.3)
    _, out = simulate_pqual(st, _X(suro), _X(ifwo), _X(agwo), _X(prec), P, 24.0,
                            PqualFlags(qsofg, 1, 1), _X(adfx))
    sqo = torch.cat([torch.full((1, NG, 1), 0.3, dtype=torch.float64), out['SQO']])
    if qsofg == 1:
        rem = P['ACQOP'] / P['SQOLIM']
        pred = P['ACQOP'] + sqo[:-1] * (1 - rem) + _X(adfx) - out['SOQO']
        assert (pred - sqo[1:]).abs().max() < 1e-12
    assert (out['SQO'] >= 0).all() and (out['SOQO'] >= 0).all()
    assert torch.allclose(out['POQUAL'], out['SOQO'] + out['IOQUAL'] + out['AOQUAL'])


def test_fixed_concentration_units():
    """QUALIF/QUALGW: load / flow returns the given concentration (mg/L)."""
    p = {'IOQC': torch.tensor([[2.5]]), 'AOQC': torch.tensor([[7.0]])}
    st = init_pqual_state((1, 1), torch.float64)
    one = torch.ones(1, 1, dtype=torch.float64)
    _, fx = pqual_step(st, 0 * one, 0.3 * one, 0.1 * one, 0 * one, p, 24.0,
                       flags=PqualFlags(0, 1, 1))
    c = fx['POQUAL'] / ((0.3 + 0.1) * MGL_TO_LB_PER_ACIN)
    assert torch.allclose(c, torch.tensor([[(2.5 * 0.3 + 7.0 * 0.1) / 0.4]], dtype=torch.float64))


def test_gradcheck_small():
    rng = np.random.default_rng(5)
    suro, ifwo, agwo, prec = (a[:30] for a in _flows(rng))
    suro[[3, 10, 20]] = [0.5, 0.8, 0.3]
    adfx = rng.uniform(0, 0.05, 30)
    X = lambda a: torch.tensor(a, dtype=torch.float64)[:, None, None]  # noqa: E731

    def f(th):
        p = {'ACQOP': th[0].reshape(1, 1), 'SQOLIM': th[1].reshape(1, 1),
             'WSQOP': th[2].reshape(1, 1), 'IOQC': th[3].reshape(1, 1),
             'AOQC': th[4].reshape(1, 1)}
        st = init_pqual_state((1, 1), torch.float64, sqo=0.2)
        _, out = simulate_pqual(st, X(suro), X(ifwo), X(agwo), X(prec), p, 24.0,
                                PqualFlags(1, 1, 1), X(adfx))
        return torch.stack([out['POQUAL'].sum(), out['SQO'][-1].sum()])

    th = torch.tensor([0.1, 2.0, 0.8, 3.0, 4.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (th,), eps=1e-7, atol=1e-6, rtol=1e-4)


# ------------------------------------------------------------- Hspf coupling
def _cfg(qsofg=1, routing=True):
    return {'warmup': 30, 'warmup_states': True, 'dy_drop': 0.0,
            'dynamic_params': {'Hspf': []}, 'variables': ['prcp', 'pet', 'NLOAD'],
            'routing': routing, 'nearzero': 1e-5, 'nmul': 1, 'cache_states': False,
            'hspf': {'pqual': {'QSOFG': qsofg, 'QIFWFG': 1, 'QAGWFG': 1}}}


def _x(nt=200, ng=6, seed=0):
    torch.manual_seed(seed)
    prcp = torch.rand(nt, ng) * 30.0 * (torch.rand(nt, ng) < 0.4)
    pet = torch.rand(nt, ng) * 3.0 + 1.0
    nload = torch.rand(nt, ng) * 0.3
    return {'x_phy': torch.stack([prcp, pet, nload], -1)}


@pytest.mark.parametrize('qsofg', [0, 1])
def test_hspf_pqual_forward_backward(qsofg):
    with pytest.warns(UserWarning, match='provisional'):
        m = Hspf(_cfg(qsofg), device=torch.device('cpu'))
    names = list(m.parameter_bounds)
    assert {'IOQC', 'AOQC'} <= set(names)
    assert ('NLOADF' in names) == bool(qsofg)
    assert len(m._init_states(6)) == len(m.state_names)
    x = _x()
    params = torch.randn(200, 6, m.learnable_param_count)
    params[..., names.index('INFILT')] = -3.0     # low infiltration: surface runoff occurs
    params.requires_grad_(True)
    out = m(x, params)
    assert out['srflow'].sum() > 0
    for k in ('no3_load', 'no3_surface', 'no3_interflow', 'no3_groundwater', 'no3_sqo'):
        assert torch.isfinite(out[k]).all() and (out[k] >= 0).all(), k
    c = out['no3_conc']
    ok = torch.isfinite(c)
    # NaN only where the routed flow is 0 (first days of the routed window)
    assert (torch.isfinite(c) == (out['streamflow'] > 0)).all()
    assert ok.any()
    loss = torch.where(ok, torch.log(torch.where(ok, c, torch.ones_like(c)) + 0.01),
                       torch.zeros_like(c)).sum() + out['streamflow'].sum()
    loss.backward()
    g = params.grad
    assert torch.isfinite(g).all()
    # A concentration parameter only acts through its own pathway: with random
    # parameters a basin may have no interflow or groundwater outflow in the
    # window, and then a zero gradient is correct. Check basins where the
    # pathway flows; for those the gradient must be non-zero.
    pathway = {'IOQC': 'ssflow', 'AOQC': 'gwflow', 'NLOADF': 'srflow'}
    checked = 0
    for k in ('IOQC', 'AOQC') + (('NLOADF',) if qsofg else ()):
        flows = (out[pathway[k]].sum(0)[:, 0] > 0)
        gk = g[-1, :, names.index(k)].abs()
        assert (gk[~flows] == 0).all(), k        # no pathway -> no influence
        if flows.any():
            assert (gk[flows] > 0).all(), k
            checked += 1
    assert checked >= 1


def test_hspf_pqual_concentration_without_surface():
    """QSOFG = 0, no routing: outlet conc = (IOQC*IFWO + AOQC*AGWO)/PERO, so it lies
    between IOQC and AOQC where there is no surface runoff."""
    with pytest.warns(UserWarning, match='provisional'):
        m = Hspf(_cfg(0, routing=False), device=torch.device('cpu'))
    x = _x()
    params = torch.randn(200, 6, m.learnable_param_count)
    out = m(x, params)
    phy, _ = m._unpack_parameters(params)
    eff = m._descale_phy_parameters(phy, [])
    lo = torch.minimum(eff['IOQC'], eff['AOQC'])[0, :, 0]
    hi = torch.maximum(eff['IOQC'], eff['AOQC'])[0, :, 0]
    c = out['no3_conc'][:, :, 0]
    nosur = (out['srflow'][:, :, 0] == 0) & torch.isfinite(c)
    assert nosur.any()
    cc = torch.where(nosur, c, (lo + hi).expand_as(c) / 2)
    assert (cc >= lo - 1e-4).all() and (cc <= hi + 1e-4).all()


def test_remqop_cap_keeps_store_bounded():
    """SQOLIM < ACQOP (REMQOP > 1) would make eq. 5 oscillate; the cap keeps it finite."""
    p = {'ACQOP': torch.tensor([[1.0]]), 'SQOLIM': torch.tensor([[1.0e-3]]),
         'WSQOP': torch.tensor([[1.0]]), 'IOQC': torch.tensor([[1.0]]), 'AOQC': torch.tensor([[1.0]])}
    st = init_pqual_state((1, 1), torch.float32, sqo=1.0)
    z = torch.zeros(400, 1, 1)
    _, out = simulate_pqual(st, z, z, z, z, p, 24.0, PqualFlags(1, 1, 1))
    assert torch.isfinite(out['SQO']).all() and out['SQO'].max() <= 1.0 + 1e-6


def test_hspf_pqual_needs_nload():
    cfg = _cfg(1)
    cfg['variables'] = ['prcp', 'pet']
    with pytest.raises(ValueError, match='NLOAD'):
        Hspf(cfg, device=torch.device('cpu'))


def test_float32_robustness_random_parameters():
    with pytest.warns(UserWarning):
        m = Hspf(_cfg(1), device=torch.device('cpu'))
    torch.manual_seed(1)
    x = _x(nt=365, ng=500, seed=2)
    params = (torch.randn(365, 500, m.learnable_param_count) * 1.5).requires_grad_(True)
    out = m(x, params)
    for k in ('no3_load', 'no3_sqo', 'no3_surface'):
        assert torch.isfinite(out[k]).all(), k
    c = out['no3_conc']
    ok = torch.isfinite(c)
    torch.where(ok, c, torch.zeros_like(c)).sum().backward()
    assert torch.isfinite(params.grad).all()
