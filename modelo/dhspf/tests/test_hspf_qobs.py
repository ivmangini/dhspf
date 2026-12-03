"""Tests for HspfQobs (PQUAL on observed quick/base flow; decision D33).

Section 6 of the project instructions:
  equivalence  -> model output == direct sequence of pqual_step (the HSP2 port, itself
                  verified against HSP2 to 1.8e-15 lb/ac in test_pqual.py)
  mass balance -> surface N store closes every step; outlet load = sum of pathways
  gradients    -> gradcheck (float64, small) + finite, non-zero gradient per parameter
  constraints  -> concentration bounds, NaN only where Q_total = 0, two-end-member case
  structure    -> warm-up trimming, missing forcing, dynamic parameter path
"""

import math

import numpy as np
import pytest
import torch

from dhspf.models.hspf.hspf_qobs import (LBAC_PER_KGHA, MM_PER_IN, MODE_PARAMS,
                                         HspfQobs)
from dhspf.models.hspf.pqual import MGL_TO_LB_PER_ACIN, PqualFlags, PqualState, pqual_step

VARS = ['Q_RAP_LH', 'Q_BAS_LH', 'PREC', 'NLOAD']
P_FIX = {'ACQOP': 0.05, 'REMQOP': 0.1, 'WSQOP': 0.5, 'NLOADF': 0.3,
         'IOQC': 3.0, 'AOQC': 1.2, 'FQS': 0.4}


def _x(nt=120, ng=5, seed=0, dtype=torch.float64, zero_days=()):
    rng = np.random.default_rng(seed)
    qb = 0.2 + rng.gamma(2.0, 0.3, (nt, ng))
    qq = rng.gamma(0.6, 1.5, (nt, ng)) * (rng.random((nt, ng)) < 0.4)
    prec = rng.gamma(0.5, 6.0, (nt, ng))
    nload = np.full((nt, ng), 30.0 / 365.0)          # kg-N/ha/day
    for d in zero_days:
        qb[d, 0] = 0.0
        qq[d, 0] = 0.0
    x = np.stack([qq, qb, prec, nload], -1)
    return torch.tensor(x, dtype=dtype)


def _model(mode='M3', fixed=None, warmup=0, nmul=1, dyn=None):
    cfg = {'variables': VARS, 'warmup': warmup, 'nmul': nmul,
           'hspf_qobs': {'mode': mode, 'fixed_params': fixed or {}}}
    if dyn:
        cfg['dynamic_params'] = {'HspfQobs': dyn}
    return HspfQobs(cfg, device=torch.device('cpu'))


def _run_fixed(x, mode='M3', fixed=P_FIX, **kw):
    fx = {k: v for k, v in fixed.items() if k in MODE_PARAMS[mode]}
    m = _model(mode, fx, **kw)
    assert m.learnable_param_count == 0
    par = torch.zeros(x.shape[0], x.shape[1], 0, dtype=x.dtype)
    return m(dict(x_phy=x), par)


def _reference(x, p=P_FIX):
    """Direct use of pqual_step with the D33-M3 mapping (lb/ac/day)."""
    qq, qb, pr, nl = (x[..., i] / MM_PER_IN if i < 3 else x[..., i] * LBAC_PER_KGHA
                      for i in range(4))
    pt = {k: torch.full_like(qq[0], v) for k, v in p.items()}
    pt['SQOLIM'] = pt['ACQOP'] / pt['REMQOP']
    st = PqualState(torch.zeros_like(qq[0]))
    loads, sqo = [], []
    for t in range(x.shape[0]):
        st, fx = pqual_step(st, pt['FQS'] * qq[t], (1 - pt['FQS']) * qq[t], qb[t], pr[t],
                            pt, 24.0, True, PqualFlags(), pt['NLOADF'] * nl[t])
        loads.append(fx['POQUAL'])
        sqo.append(fx['SQO'])
    return torch.stack(loads), torch.stack(sqo), qq + qb


def test_equivalence_with_pqual_step():
    x = _x()
    out = _run_fixed(x)
    load_ref, sqo_ref, qtot = _reference(x)
    conc_ref = load_ref / (qtot * MGL_TO_LB_PER_ACIN)
    torch.testing.assert_close(out['no3_load'][..., 0], load_ref / LBAC_PER_KGHA,
                               rtol=0, atol=1e-12)
    torch.testing.assert_close(out['no3_conc'][..., 0], conc_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(out['no3_sqo'][..., 0], sqo_ref / LBAC_PER_KGHA,
                               rtol=0, atol=1e-12)


def test_surface_store_mass_balance_and_pathway_sum():
    x = _x(nt=200)
    out = _run_fixed(x)
    p = P_FIX
    sqo = out['no3_sqo'][..., 0] * LBAC_PER_KGHA                     # lb/ac
    soqo = out['no3_surface'][..., 0] * LBAC_PER_KGHA
    adfx = p['NLOADF'] * x[..., 3] * LBAC_PER_KGHA
    prev = torch.cat([torch.zeros_like(sqo[:1]), sqo[:-1]])
    # daily QSOFG=1 (manual eq. 5 + eq. 3 + eq. 4): S_t = ACQOP + S_{t-1}(1-REMQOP) + ADFX - SOQO
    resid = sqo - (p['ACQOP'] + prev * (1 - p['REMQOP']) + adfx - soqo)
    assert float(resid.abs().max()) < 1e-12
    tot = out['no3_surface'] + out['no3_interflow'] + out['no3_groundwater']
    torch.testing.assert_close(tot, out['no3_load'], rtol=0, atol=1e-14)


def test_two_end_members_M1():
    x = _x()
    out = _run_fixed(x, mode='M1')
    qq, qb = x[..., 0], x[..., 1]
    exp = (P_FIX['IOQC'] * qq + P_FIX['AOQC'] * qb) / (qq + qb)
    torch.testing.assert_close(out['no3_conc'][..., 0], exp, rtol=1e-12, atol=1e-12)


def test_concentration_bounds_without_surface():
    x = _x()
    out = _run_fixed(x, fixed={**P_FIX, 'FQS': 0.0})
    c = out['no3_conc'][..., 0]
    lo, hi = min(P_FIX['IOQC'], P_FIX['AOQC']), max(P_FIX['IOQC'], P_FIX['AOQC'])
    assert float(c.min()) >= lo - 1e-12 and float(c.max()) <= hi + 1e-12
    assert float(out['no3_surface'].abs().max()) == 0.0


def test_nan_only_where_no_flow():
    x = _x(zero_days=(10, 11, 50))
    out = _run_fixed(x)
    c = out['no3_conc'][..., 0]
    nan = torch.isnan(c)
    assert nan.sum().item() == 3 and bool(nan[[10, 11, 50], 0].all())
    for k in ('no3_load', 'no3_sqo', 'streamflow'):
        assert bool(torch.isfinite(out[k]).all())


def test_warmup_trimmed():
    x = _x(nt=150)
    out = _run_fixed(x, warmup=30)
    assert out['no3_conc'].shape == (120, x.shape[1], 1)
    assert out['streamflow'].shape == (120, x.shape[1], 1)
    torch.testing.assert_close(out['streamflow'][..., 0], (x[30:, :, 0] + x[30:, :, 1]))


def test_missing_nload_raises_in_M3_but_not_M1():
    with pytest.raises(ValueError):
        HspfQobs({'variables': ['Q_RAP_LH', 'Q_BAS_LH', 'PREC'],
                  'hspf_qobs': {'mode': 'M3'}}, device=torch.device('cpu'))
    HspfQobs({'variables': ['Q_RAP_LH', 'Q_BAS_LH', 'PREC'],
              'hspf_qobs': {'mode': 'M1'}}, device=torch.device('cpu'))


@pytest.mark.parametrize('mode', ['M3', 'M1'])
def test_gradients_finite_nonzero_each_parameter(mode):
    torch.manual_seed(0)
    x = _x(nt=90, ng=4, dtype=torch.float32)
    m = _model(mode, nmul=2)
    n = len(m.parameter_bounds)
    raw = torch.randn(x.shape[0], x.shape[1], m.learnable_param_count, requires_grad=True)
    out = m(dict(x_phy=x), raw)
    c = out['no3_conc']
    loss = (c[torch.isfinite(c)] ** 2).mean()
    loss.backward()
    g = raw.grad[-1].view(x.shape[1], n, 2)       # static params = last time step
    assert bool(torch.isfinite(raw.grad).all())
    for i, name in enumerate(m.parameter_bounds):
        assert float(g[:, i, :].abs().sum()) > 0.0, f'zero gradient for {name}'


def test_gradcheck_small():
    x = _x(nt=12, ng=2)
    m = _model('M3')
    n = m.learnable_param_count

    def f(th):
        raw = th.view(1, x.shape[1], n).expand(x.shape[0], -1, -1)
        return m(dict(x_phy=x), raw)['no3_conc'].sum()

    th = (0.3 * torch.randn(x.shape[1] * n, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(f, (th,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_dynamic_parameter_path():
    x = _x(nt=60, ng=3, dtype=torch.float32)
    m = _model('M3', dyn=['AOQC'])
    raw = torch.randn(x.shape[0], x.shape[1], m.learnable_param_count, requires_grad=True)
    out = m(dict(x_phy=x), raw)
    out['no3_conc'].nansum().backward()
    g = raw.grad.view(x.shape[0], x.shape[1], len(m.parameter_bounds), 1)
    i = list(m.parameter_bounds).index('AOQC')
    # dynamic: gradient reaches earlier time steps; static (e.g. IOQC): only the last
    assert float(g[:-1, :, i].abs().sum()) > 0.0
    j = list(m.parameter_bounds).index('IOQC')
    assert float(g[:-1, :, j].abs().sum()) == 0.0


def test_float32_random_parameters_stay_finite():
    torch.manual_seed(1)
    x = _x(nt=365, ng=50, dtype=torch.float32)
    m = _model('M3', nmul=4)
    for _ in range(5):
        raw = 3.0 * torch.randn(x.shape[0], x.shape[1], m.learnable_param_count)
        out = m(dict(x_phy=x), raw)
        assert bool(torch.isfinite(out['no3_conc']).all())
        assert bool((out['no3_sqo'] >= 0).all())


def test_conc_no_flow_fill_value_for_dmg():
    """dMG Metrics refuses NaN predictions: conc_no_flow = 0.0 fills days with Q_total = 0."""
    x = _x(nt=60, ng=3, zero_days=(10, 11), dtype=torch.float32)
    m = HspfQobs({'variables': VARS, 'hspf_qobs': {'mode': 'M3', 'conc_no_flow': 0.0}},
                 device=torch.device('cpu'))
    raw = torch.randn(x.shape[0], x.shape[1], m.learnable_param_count, requires_grad=True)
    c = m(dict(x_phy=x), raw)['no3_conc'][..., 0]
    assert bool(torch.isfinite(c).all())
    assert float(c[[10, 11], 0].abs().max()) == 0.0
    c[c > 0].mean().backward()
    assert bool(torch.isfinite(raw.grad).all())
