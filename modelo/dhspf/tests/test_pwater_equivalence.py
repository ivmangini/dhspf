"""Equivalence of the torch PWATER with HSP2 ``_pwater_`` (float64).

Requires env var HSP2_SRC=<path>/HSPsquared/src (skipped otherwise).
Tolerance: |torch - HSP2| <= 1e-9 in (absolute) for every flux and storage.
"""
import itertools
import os

import numpy as np
import pytest
import torch

from dhspf.models.hspf.pwater import PwaterFlags, init_pwater_state, simulate_pwater
from tests._common import (INIT, STATES, daily_forcing, expand_series,
                           hourly_from_daily, random_params, to_tensor_params)

HSP2_SRC = os.environ.get('HSP2_SRC')
pytestmark = pytest.mark.skipif(not HSP2_SRC, reason='HSP2_SRC not set')
ATOL = 1e-9
FLUX = ['SURO', 'IFWO', 'AGWO', 'PERO', 'IGWI', 'TAET', 'CEPE', 'UZET', 'LZET',
        'AGWET', 'BASET', 'INFIL', 'PERC', 'UZI', 'IFWI', 'LZI', 'AGWI', 'PERS']
NG = 4


@pytest.fixture(scope='module')
def hsp2():
    from tests.reference.hsp2_pwater_ref import load_hsp2_pwater
    return load_hsp2_pwater(HSP2_SRC)


CASES = list(itertools.product([False, True], [0, 1], [0, 1], [0, 2], [False, True], [0, 1]))


@pytest.mark.parametrize('hourly,uzfg,rtopfg,vlefg,kvary,ifrdfg', CASES)
def test_equivalence(hsp2, hourly, uzfg, rtopfg, vlefg, kvary, ifrdfg):
    from tests.reference.hsp2_pwater_ref import run_reference
    p, pet = daily_forcing(60 if hourly else 400, seed=3)
    dayfg, delt60, delt = None, 24.0, 1440.0
    if hourly:
        p, pet, dayfg = hourly_from_daily(p, pet); delt60, delt = 1.0, 60.0
    plist = random_params(NG, seed=7, kvary=kvary)
    fl = dict(UZFG=uzfg, RTOPFG=rtopfg, VLEFG=vlefg, IFRDFG=ifrdfg)
    refs = [run_reference(hsp2, p, pet, q, INIT, fl, delt, dayfg)[0] for q in plist]

    s0 = init_pwater_state((NG, 1), dtype=torch.float64, **{k.lower(): v for k, v in INIT.items()})
    _, out, states = simulate_pwater(
        s0, expand_series(p, NG), expand_series(pet, NG), to_tensor_params(plist),
        delt60, dayfg, PwaterFlags(**fl))  # cache_lzfrac=True -> exact HSP2
    for k in STATES:
        out[k] = torch.stack([getattr(s, k) for s in states])
    for k in FLUX + list(STATES):
        ref = np.stack([r[k] for r in refs], 1)
        err = np.abs(out[k][:, :, 0].numpy() - ref).max()
        assert err <= ATOL, f'{k}: max abs dev {err:.3e}'
