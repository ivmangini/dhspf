"""Water balance closes per interval: dPERS = SUPY - PERO - IGWI - TAET."""
import pytest
import torch

from dhspf.models.hspf.pwater import PwaterFlags, init_pwater_state, simulate_pwater
from tests._common import (INIT, daily_forcing, expand_series, random_params,
                           to_tensor_params)


@pytest.mark.parametrize('dtype,tol', [(torch.float64, 1e-9), (torch.float32, 2e-4)])
@pytest.mark.parametrize('cache', [True, False])
def test_mass_balance(dtype, tol, cache):
    NG = 8
    p, pet = daily_forcing(730, seed=11)
    s0 = init_pwater_state((NG, 1), dtype=dtype, **{k.lower(): v for k, v in INIT.items()})
    pers0 = sum(INIT[k] for k in ('CEPS', 'SURS', 'UZS', 'IFWS', 'LZS', 'AGWS'))
    _, out, _ = simulate_pwater(
        s0, expand_series(p, NG, dtype), expand_series(pet, NG, dtype),
        to_tensor_params(random_params(NG, seed=5), dtype), 24.0, None,
        PwaterFlags(cache_lzfrac=cache))
    pers = torch.cat([torch.full((1, NG, 1), pers0, dtype=dtype), out['PERS']])
    resid = torch.diff(pers, dim=0) - (out['SUPY'] - out['PERO'] - out['IGWI'] - out['TAET'])
    assert resid.abs().max() <= tol


def test_storages_non_negative():
    NG = 8
    p, pet = daily_forcing(730, seed=2)
    s0 = init_pwater_state((NG, 1), dtype=torch.float64)
    _, _, states = simulate_pwater(
        s0, expand_series(p, NG), expand_series(pet, NG),
        to_tensor_params(random_params(NG, seed=9)), 24.0)
    for s in states:
        for name in ('CEPS', 'SURS', 'UZS', 'IFWS', 'LZS', 'AGWS'):
            assert (getattr(s, name) >= -1e-12).all(), name
