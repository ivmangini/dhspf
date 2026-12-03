"""Gradient tests for PWATER (project section 6, item 3)."""
import pytest
import torch

from dhspf.models.hspf.pwater import PwaterFlags, init_pwater_state, simulate_pwater
from tests._common import BASE_PARAMS, daily_forcing, expand_series

LEARNED = [k for k in BASE_PARAMS if k != 'KVARY']
FLAGS = PwaterFlags(cache_lzfrac=False)


def _run(theta, names, p, pet, ngrid=1, dtype=torch.float64):
    params = {k: torch.full((ngrid, 1), v, dtype=dtype) for k, v in BASE_PARAMS.items()}
    for i, k in enumerate(names):
        params[k] = theta[i].expand(ngrid, 1)
    s0 = init_pwater_state((ngrid, 1), dtype=dtype, uzs=0.5, lzs=5.0, agws=0.5)
    _, out, _ = simulate_pwater(s0, p, pet, params, 24.0, None, FLAGS)
    return out


def test_gradcheck_small():
    """torch.autograd.gradcheck on 10 daily steps, float64.

    Inputs chosen away from branch thresholds; gradcheck uses central
    differences, so a kink inside eps would fail -- that would indicate a
    threshold at the test point, not necessarily a bug.
    """
    p, pet = daily_forcing(10, seed=4)
    p[2], p[6] = 1.5, 2.5  # ensure surface runoff
    P, PET = expand_series(p, 1), expand_series(pet, 1)
    names = ['LZSN', 'INFILT', 'UZSN', 'INTFW', 'IRC', 'LZETP', 'AGWRC', 'CEPSC']
    theta = torch.tensor([BASE_PARAMS[k] for k in names], dtype=torch.float64,
                         requires_grad=True)

    def f(th):
        out = _run(th, names, P, PET)
        return torch.stack([out['PERO'].sum(), out['TAET'].sum(), out['SURO'].sum()])

    assert torch.autograd.gradcheck(f, (theta,), eps=1e-7, atol=1e-5, rtol=1e-3)


def test_gradients_finite_and_nonzero_each_param():
    p, pet = daily_forcing(365, seed=1)
    P, PET = expand_series(p, 1), expand_series(pet, 1)
    theta = torch.tensor([BASE_PARAMS[k] for k in LEARNED], dtype=torch.float64,
                         requires_grad=True)
    out = _run(theta, LEARNED, P, PET)
    (out['PERO'].sum() + out['SURO'].sum()).backward()
    g = theta.grad
    assert torch.isfinite(g).all(), dict(zip(LEARNED, g.tolist()))
    zero = [k for k, gi in zip(LEARNED, g.tolist()) if gi == 0.0]
    assert not zero, f'zero gradient for {zero}'


@pytest.mark.parametrize('infilt', [0.15, 1.0])
def test_dead_zone_documented(infilt):
    """At a daily step with high INFILT no surface runoff/interflow is produced
    and the overland/interflow parameters receive exactly zero gradient.
    This is HSPF behaviour (not a port bug); the test documents it."""
    p, pet = daily_forcing(365, seed=1)
    P, PET = expand_series(p, 1), expand_series(pet, 1)
    names = ['INFILT', 'NSUR', 'INTFW']
    base = dict(BASE_PARAMS, INFILT=infilt)
    theta = torch.tensor([base[k] for k in names], dtype=torch.float64, requires_grad=True)
    out = _run(theta, names, P, PET)
    out['PERO'].sum().backward()
    assert out['SURO'].sum() == 0.0
    assert theta.grad[1] == 0.0            # NSUR: no overland flow
    if out['IFWO'].sum() == 0.0:           # INFILT = 1.0: no interflow either
        assert theta.grad[2] == 0.0        # INTFW


def test_no_nan_gradient_near_empty_lower_zone_float32():
    """Regression (2026-11-10): LZRAT**INFEXP underflowed to 0 in float32
    (LZS = 0.001 in, LZSN = 100 in, INFEXP = 10, no moisture supply), which
    gave IBAR = inf, IMIN = NaN and NaN gradients for LZSN and INFEXP."""
    from dhspf.models.hspf.pwater import pwater_step
    d = torch.float32
    params = {k: torch.full((1, 1), v, dtype=d) for k, v in BASE_PARAMS.items()}
    lzsn = torch.full((1, 1), 100.0, dtype=d, requires_grad=True)
    infexp = torch.full((1, 1), 10.0, dtype=d, requires_grad=True)
    params['LZSN'], params['INFEXP'] = lzsn, infexp
    state = init_pwater_state((1, 1), dtype=d, uzs=0.001, lzs=0.001, agws=0.001)
    total = 0.0
    for supy in (0.0, 0.5, 0.0, 2.0):          # dry and wet days
        state, fx = pwater_step(state, torch.full((1, 1), supy, dtype=d),
                                torch.full((1, 1), 0.1, dtype=d), params, 24.0,
                                True, FLAGS)
        total = total + fx['PERO'].sum() + fx['TAET'].sum()
    total.backward()
    assert torch.isfinite(lzsn.grad).all() and torch.isfinite(infexp.grad).all()


def test_no_nan_gradient_huge_lzrat_float32():
    """Regression (2026-11-10, bacia 199 do desempenho.py): LZSN = 0.031 in and
    INFILT = 19.6 in/hr let LZRAT reach 161; 2**LZRAT overflowed to inf in
    float32 (eq. 4, RATIO), giving NaN gradients through DIVISN (line II).
    Here LZRAT starts at ~160 (LZS = 5 in)."""
    from dhspf.models.hspf.pwater import pwater_step
    d = torch.float32
    b199 = dict(LZSN=0.03114, INFILT=19.56, AGWRC=0.9184, INFEXP=4.802, INFILD=1.717,
                DEEPFR=0.2064, BASETP=0.4695, AGWETP=0.291, CEPSC=4.114, UZSN=6.195,
                NSUR=0.006113, INTFW=6.738, IRC=0.4878, LZETP=0.4686, KVARY=0.0,
                LSUR=400.0, SLSUR=0.001)
    leaves = {k: torch.full((1, 1), v, dtype=d, requires_grad=True)
              for k, v in b199.items() if k not in ('KVARY', 'LSUR', 'SLSUR')}
    params = {k: torch.full((1, 1), v, dtype=d) for k, v in b199.items()}
    params.update(leaves)
    state = init_pwater_state((1, 1), dtype=d, uzs=0.5, lzs=5.0, agws=0.5)
    total = 0.0
    for supy in (0.0, 0.3, 0.0, 1.5, 0.0, 4.0):
        state, fx = pwater_step(state, torch.full((1, 1), supy, dtype=d),
                                torch.full((1, 1), 0.1, dtype=d), params, 24.0,
                                True, FLAGS)
        total = total + fx['PERO'].sum() + fx['TAET'].sum()
    total.backward()
    # grad is None when a parameter has no path to the output in this scenario
    # (e.g. NSUR: no surface runoff on any step, the routing is skipped).
    sem_caminho = sorted(k for k, v in leaves.items() if v.grad is None)
    bad = [k for k, v in leaves.items()
           if v.grad is not None and not torch.isfinite(v.grad).all()]
    assert not bad, f'non-finite gradient: {bad}'
    assert set(sem_caminho) <= {'NSUR'}, f'unexpected parameters without gradient: {sem_caminho}'
