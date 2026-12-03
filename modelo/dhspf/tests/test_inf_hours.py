"""dHSPF option inf_hours (deviation from HSPF, 2026-11-11): infiltration
capacity of a daily interval computed with INFILT * inf_hours instead of
INFILT * 24. Tests: equivalence at 24 h, more surface runoff at 6 h, mass
balance, finite gradients, Hspf config."""
import pytest
import torch

from dhspf.models.hspf.pwater import PwaterFlags, init_pwater_state, simulate_pwater
from tests._common import (INIT, daily_forcing, expand_series, random_params,
                           to_tensor_params)

NG = 8


def _run(inf_hours, dtype=torch.float64, params=None):
    p, pet = daily_forcing(730, seed=11)
    p = p * 2.0                                    # wetter series: more excess
    s0 = init_pwater_state((NG, 1), dtype=dtype, **{k.lower(): v for k, v in INIT.items()})
    par = params or to_tensor_params(random_params(NG, seed=5), dtype)
    _, out, _ = simulate_pwater(s0, expand_series(p, NG, dtype), expand_series(pet, NG, dtype),
                                par, 24.0, None, PwaterFlags(cache_lzfrac=False),
                                inf_hours=inf_hours)
    return out


def test_24h_equals_hspf():
    a, b = _run(None), _run(24.0)
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_fewer_hours_more_surface_runoff():
    a, b = _run(None), _run(6.0)
    assert b['SURO'].sum() > a['SURO'].sum()
    assert b['INFIL'].sum() < a['INFIL'].sum()


@pytest.mark.parametrize('h', [3.0, 6.0, 12.0])
def test_mass_balance(h):
    out = _run(h)
    pers0 = sum(INIT[k] for k in ('CEPS', 'SURS', 'UZS', 'IFWS', 'LZS', 'AGWS'))
    pers = torch.cat([torch.full((1, NG, 1), pers0, dtype=torch.float64), out['PERS']])
    resid = torch.diff(pers, dim=0) - (out['SUPY'] - out['PERO'] - out['IGWI'] - out['TAET'])
    assert resid.abs().max() <= 1e-9


def test_gradient_finite():
    par = to_tensor_params(random_params(NG, seed=5), torch.float64)
    inf = par['INFILT'].clone().requires_grad_(True)
    par = {**par, 'INFILT': inf}
    out = _run(6.0, params=par)
    out['PERO'].sum().backward()
    assert torch.isfinite(inf.grad).all() and (inf.grad != 0).any()


def test_hspf_config_validation():
    from tests.test_hspf_model import _config
    from dhspf.models.hspf.hspf import Hspf
    with pytest.raises(ValueError, match='inf_hours'):
        Hspf(_config(hspf={'inf_hours': 30}), device=torch.device('cpu'))
    with pytest.warns(UserWarning):
        m = Hspf(_config(hspf={'inf_hours': 6}), device=torch.device('cpu'))
    assert m.inf_hours == 6
