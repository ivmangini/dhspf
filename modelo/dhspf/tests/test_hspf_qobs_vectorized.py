"""Tests for the vectorised-in-time path of HspfQobs (``hspf_qobs.vectorized: true``).

The vectorised path must reproduce the day-by-day loop over ``pqual_step`` (the HSP2 PQUAL
port, verified against HSP2 in test_pqual.py). Section 6 of the project instructions:
  equivalence  -> loop vs vectorised, float64, fixed and random (static + dynamic) parameters,
                  several block lengths, warm-up, nmul > 1, edge cases (REMQOP = 1, strong
                  washoff, zero-flow days), modes M3 and M1
  mass balance -> surface store closes every step; outlet load = sum of pathways
  gradients    -> same gradients as the loop (float64); gradcheck; finite in float32
  performance  -> forward + backward time, loop vs vectorised (printed, not asserted)
"""

import time

import pytest
import torch

from dhspf.models.hspf.hspf_qobs import LBAC_PER_KGHA, HspfQobs

from .test_hspf_qobs import P_FIX, VARS, _reference, _x

FLUXES = ['no3_conc', 'no3_load', 'no3_surface', 'no3_interflow', 'no3_groundwater',
          'no3_sqo', 'streamflow', 'quickflow', 'baseflow']


def _m(vectorized, mode='M3', fixed=None, warmup=0, nmul=1, dyn=None, block=32,
       conc_no_flow=float('nan')):
    cfg = {'variables': VARS, 'warmup': warmup, 'nmul': nmul,
           'hspf_qobs': {'mode': mode, 'fixed_params': fixed or {}, 'vectorized': vectorized,
                         'scan_block': block, 'conc_no_flow': conc_no_flow}}
    if dyn:
        cfg['dynamic_params'] = {'HspfQobs': dyn}
    return HspfQobs(cfg, device=torch.device('cpu'))


def _pair(x, raw, **kw):
    out_l = _m(False, **kw)(dict(x_phy=x), raw)
    out_v = _m(True, **kw)(dict(x_phy=x), raw)
    return out_l, out_v


def _assert_same(out_l, out_v, rtol=1e-10, atol=1e-12):
    for k in FLUXES:
        torch.testing.assert_close(out_v[k], out_l[k], rtol=rtol, atol=atol, equal_nan=True,
                                   msg=lambda s, k=k: f'{k}: {s}')


def test_vectorized_matches_reference_fixed_params():
    x = _x()
    fx = dict(P_FIX)
    m = _m(True, fixed=fx)
    out = m(dict(x_phy=x), torch.zeros(x.shape[0], x.shape[1], 0, dtype=x.dtype))
    load_ref, sqo_ref, _ = _reference(x)
    torch.testing.assert_close(out['no3_load'][..., 0], load_ref / LBAC_PER_KGHA,
                               rtol=0, atol=1e-12)
    torch.testing.assert_close(out['no3_sqo'][..., 0], sqo_ref / LBAC_PER_KGHA,
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize('block', [1, 7, 32, 1000])
@pytest.mark.parametrize('dyn', [None, ['IOQC', 'AOQC'],
                                 ['ACQOP', 'REMQOP', 'WSQOP', 'NLOADF', 'IOQC', 'AOQC',
                                  'FQS']])
def test_vectorized_equals_loop_random_params(block, dyn):
    torch.manual_seed(3)
    x = _x(nt=200, ng=6, zero_days=(15, 16, 90))
    m = _m(False, dyn=dyn, nmul=2)
    raw = 2.0 * torch.randn(x.shape[0], x.shape[1], m.learnable_param_count,
                            dtype=torch.float64)
    out_l, out_v = _pair(x, raw, dyn=dyn, nmul=2, block=block, warmup=40)
    _assert_same(out_l, out_v)


@pytest.mark.parametrize('fix', [{'REMQOP': 1.0}, {'WSQOP': 0.01}, {'REMQOP': 1.0, 'WSQOP': 0.01},
                                 {'FQS': 0.0}, {'FQS': 1.0}, {'NLOADF': 0.0}])
def test_vectorized_equals_loop_edge_cases(fix):
    x = _x(nt=150, ng=4, zero_days=(3, 4))
    p = {**P_FIX, **fix}
    out_l, out_v = _pair(x, torch.zeros(x.shape[0], x.shape[1], 0, dtype=x.dtype), fixed=p)
    _assert_same(out_l, out_v)


def test_vectorized_equals_loop_mode_M1():
    torch.manual_seed(4)
    x = _x(nt=100, ng=3)
    m = _m(False, mode='M1', nmul=3)
    raw = torch.randn(x.shape[0], x.shape[1], m.learnable_param_count, dtype=torch.float64)
    out_l, out_v = _pair(x, raw, mode='M1', nmul=3)
    _assert_same(out_l, out_v)


def test_vectorized_mass_balance_and_pathway_sum():
    x = _x(nt=200)
    out = _m(True, fixed=dict(P_FIX))(dict(x_phy=x), torch.zeros(x.shape[0], x.shape[1], 0,
                                                                  dtype=x.dtype))
    p = P_FIX
    sqo = out['no3_sqo'][..., 0] * LBAC_PER_KGHA
    soqo = out['no3_surface'][..., 0] * LBAC_PER_KGHA
    adfx = p['NLOADF'] * x[..., 3] * LBAC_PER_KGHA
    prev = torch.cat([torch.zeros_like(sqo[:1]), sqo[:-1]])
    resid = sqo - (p['ACQOP'] + prev * (1 - p['REMQOP']) + adfx - soqo)
    assert float(resid.abs().max()) < 1e-12
    tot = out['no3_surface'] + out['no3_interflow'] + out['no3_groundwater']
    torch.testing.assert_close(tot, out['no3_load'], rtol=0, atol=1e-14)
    assert bool((out['no3_sqo'] >= 0).all())


@pytest.mark.parametrize('dyn', [None, ['IOQC', 'AOQC']])
def test_vectorized_same_gradients_as_loop(dyn):
    torch.manual_seed(5)
    x = _x(nt=120, ng=4, zero_days=(7,))
    grads = []
    for vec in (False, True):
        m = _m(vec, dyn=dyn, nmul=2, warmup=20, conc_no_flow=0.0)
        g = torch.Generator().manual_seed(9)
        raw = torch.randn(x.shape[0], x.shape[1], m.learnable_param_count,
                          dtype=torch.float64, generator=g).requires_grad_(True)
        out = m(dict(x_phy=x), raw)
        loss = (out['no3_conc'] ** 2).mean() + out['no3_sqo'].mean()
        loss.backward()
        grads.append(raw.grad.clone())
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-8, atol=1e-12)
    assert float(grads[1].abs().sum()) > 0.0


def test_vectorized_gradcheck_small():
    x = _x(nt=12, ng=2)
    m = _m(True, block=5)
    n = m.learnable_param_count

    def f(th):
        raw = th.view(1, x.shape[1], n).expand(x.shape[0], -1, -1)
        return m(dict(x_phy=x), raw)['no3_conc'].sum()

    th = (0.3 * torch.randn(x.shape[1] * n, dtype=torch.float64)).requires_grad_(True)
    assert torch.autograd.gradcheck(f, (th,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_vectorized_float32_error_not_larger_than_loop_float32():
    """float32 rounding: the vectorised path must not be less accurate than the float32 loop
    (both compared with the float64 loop). Measured 2026-12-01: rel. error ~2e-4 in both,
    dominated by the float32 parameter scaling, not by the time integration."""
    torch.manual_seed(6)
    x64 = _x(nt=730, ng=40)
    kw = dict(nmul=4, dyn=['IOQC', 'AOQC'], warmup=365)
    m64 = _m(False, **kw)
    raw64 = 3.0 * torch.randn(x64.shape[0], x64.shape[1], m64.learnable_param_count,
                              dtype=torch.float64)
    ref = m64(dict(x_phy=x64), raw64)
    o_loop = _m(False, **kw)(dict(x_phy=x64.float()), raw64.float())
    o_vec = _m(True, **kw)(dict(x_phy=x64.float()), raw64.float())
    for k in ('no3_conc', 'no3_load', 'no3_sqo'):
        assert bool(torch.isfinite(o_vec[k]).all())
        e_loop = float((o_loop[k].double() - ref[k]).abs().max())
        e_vec = float((o_vec[k].double() - ref[k]).abs().max())
        assert e_vec <= 2.0 * e_loop + 1e-6, f'{k}: vec {e_vec:.2e} > 2 x loop {e_loop:.2e}'
    assert bool((o_vec['no3_sqo'] >= 0).all())


def test_performance_loop_vs_vectorized(capsys):
    """Section 6.4: forward + backward time on CPU (GPU timing is done on the PC/CENAPAD)."""
    torch.manual_seed(7)
    x = _x(nt=730, ng=200, dtype=torch.float32)
    times = {}
    for vec in (False, True):
        m = _m(vec, nmul=4, dyn=['IOQC', 'AOQC'], warmup=365, conc_no_flow=0.0)
        raw = torch.randn(x.shape[0], x.shape[1], m.learnable_param_count, requires_grad=True)
        t0 = time.perf_counter()
        m(dict(x_phy=x), raw)['no3_conc'].mean().backward()
        times[vec] = time.perf_counter() - t0
    with capsys.disabled():
        print(f"\n[HspfQobs CPU, 730 d x 200 basins x nmul 4] loop {times[False]:.3f} s | "
              f"vectorised {times[True]:.3f} s | speed-up {times[False] / times[True]:.1f}x")
