"""Hspf class: hydrodl2 BasePhysicsModel contract (mirrors hydrodl2/tests)."""
import pytest
import torch

pytest.importorskip('hydrodl2')
from hydrodl2.models.base import BasePhysicsModel  # noqa: E402

from dhspf.models.hspf.hspf import Hspf  # noqa: E402

SEED, NSTEPS, NGRID = 111111, 40, 5


def _config(**kw):
    cfg = {'warmup': 0, 'warmup_states': True, 'dy_drop': 0.0,
           'dynamic_params': {'Hspf': ['LZETP']}, 'variables': ['prcp', 'pet'],
           'routing': True, 'nearzero': 1e-5, 'nmul': 1, 'cache_states': False}
    cfg.update(kw)
    return cfg


def _inputs(model, nsteps=NSTEPS, ngrid=NGRID):
    torch.manual_seed(SEED)
    prcp = torch.rand(nsteps, ngrid) * 30.0 * (torch.rand(nsteps, ngrid) < 0.4)
    pet = torch.rand(nsteps, ngrid) * 3.0 + 1.0
    x = torch.stack([prcp, pet], -1)
    params = torch.randn(nsteps, ngrid, model.learnable_param_count)
    return {'x_phy': x}, params


@pytest.fixture
def model():
    with pytest.warns(UserWarning, match='provisional'):
        return Hspf(_config(), device=torch.device('cpu'))


def test_structure(model):
    assert isinstance(model, BasePhysicsModel)
    assert model.learnable_param_count == len(model.parameter_bounds) * model.nmul + 2
    assert len(model._init_states(NGRID)) == len(model.state_names)


def test_nmul_changes_param_count():
    with pytest.warns(UserWarning):
        m = Hspf(_config(nmul=4), device=torch.device('cpu'))
    assert m.learnable_param_count == len(m.parameter_bounds) * 4 + 2


def test_forward_shapes_and_constraints(model):
    x, params = _inputs(model)
    out = model(x, params)
    assert set(model.flux_names) <= set(out)
    assert out['streamflow'].shape == (NSTEPS, NGRID, 1)
    for k in ('streamflow', 'srflow', 'ssflow', 'gwflow', 'AET_hydro'):
        assert torch.isfinite(out[k]).all() and (out[k] >= -1e-6).all(), k
    assert (out['AET_hydro'] <= out['PET_hydro'] + 1e-5).all()


def test_descaled_params_within_bounds(model):
    _, params = _inputs(model)
    phy, _ = model._unpack_parameters(params)
    pd = model._descale_phy_parameters(phy, model.dynamic_params)
    for k, (lo, hi) in model.parameter_bounds.items():
        assert (pd[k] >= lo * (1 - 1e-5)).all() and (pd[k] <= hi * (1 + 1e-5)).all(), k


def test_backward_finite_nonzero(model):
    x, params = _inputs(model)
    params.requires_grad_(True)
    model(x, params)['streamflow'].sum().backward()
    assert torch.isfinite(params.grad).all()
    assert params.grad.abs().max() > 0


def test_gradient_wrt_forcing(model):
    x, params = _inputs(model)
    x['x_phy'].requires_grad_(True)
    model(x, params)['streamflow'].sum().backward()
    assert torch.isfinite(x['x_phy'].grad).all()


def test_states_cache_and_load():
    with pytest.warns(UserWarning):
        m = Hspf(_config(cache_states=True), device=torch.device('cpu'))
    assert m.get_states() is None
    x, params = _inputs(m)
    m(x, params)
    st = m.get_states()
    assert len(st) == len(m.state_names) and st[0].shape == (NGRID, 1)
    m.load_states(st)
    with pytest.raises(ValueError):
        m.load_states(st[:-1])


@pytest.mark.parametrize('warmup_states', [True, False])
def test_warmup_trimmed(warmup_states):
    with pytest.warns(UserWarning):
        m = Hspf(_config(warmup=10, warmup_states=warmup_states), device=torch.device('cpu'))
    x, params = _inputs(m)
    assert m(x, params)['streamflow'].shape[0] == NSTEPS - 10


# ------------------------------------------------------------------ snow on
def _snow_config(snopfg):
    variables = ['prcp', 'pet', 'tmean'] + (['dewpoint', 'wind', 'srad'] if snopfg == 0 else [])
    return _config(variables=variables, hspf={'snow': {'SNOPFG': snopfg}})


def _snow_inputs(model, nsteps=120, ngrid=NGRID):
    torch.manual_seed(SEED)
    t = torch.arange(nsteps, dtype=torch.float32)
    tmean = (-8.0 + 18.0 * t / nsteps).unsqueeze(1) + torch.randn(nsteps, ngrid) * 3
    prcp = torch.rand(nsteps, ngrid) * 15.0 * (torch.rand(nsteps, ngrid) < 0.4)
    pet = torch.clamp(0.2 * (tmean + 5), min=0.0)
    cols = {'prcp': prcp, 'pet': pet, 'tmean': tmean, 'dewpoint': tmean - 3.0,
            'wind': torch.full_like(tmean, 3.0), 'srad': torch.full_like(tmean, 150.0)}
    x = torch.stack([cols[v] for v in model.variables], -1)
    params = torch.randn(nsteps, ngrid, model.learnable_param_count)
    xd = {'x_phy': x, 'summer': torch.zeros(nsteps, dtype=torch.bool)}
    return xd, params


@pytest.mark.parametrize('snopfg', [0, 1])
def test_snow_forward_backward(snopfg):
    with pytest.warns(UserWarning, match='provisional'):
        m = Hspf(_snow_config(snopfg), device=torch.device('cpu'))
    assert any(n.startswith('SNOW_') for n in m.state_names)
    assert len(m._init_states(NGRID)) == len(m.state_names)
    x, params = _snow_inputs(m)
    params.requires_grad_(True)
    out = m(x, params)
    assert (out['SWE'] >= 0).all() and out['SWE'].max() > 0     # snow accumulates
    for k in ('streamflow', 'SWE', 'snowmelt_yield'):
        assert torch.isfinite(out[k]).all(), k
    out['streamflow'].sum().backward()
    assert torch.isfinite(params.grad).all() and params.grad.abs().max() > 0


def test_snow_missing_variable_raises():
    with pytest.raises(ValueError, match='missing forcing'):
        Hspf(_config(variables=['prcp', 'pet'], hspf={'snow': {'SNOPFG': 1}}),
             device=torch.device('cpu'))


def test_energy_balance_needs_summer():
    with pytest.warns(UserWarning):
        m = Hspf(_snow_config(0), device=torch.device('cpu'))
    x, params = _snow_inputs(m)
    x.pop('summer')
    with pytest.raises(ValueError, match='summer'):
        m(x, params)


@pytest.mark.parametrize('snopfg', [None, 1, 0])
def test_float32_robustness_random_parameters(snopfg):
    """2000 basins x 365 days, float32, parameters = sigmoid(randn*1.5) over the
    full bounds (what an untrained network produces). Gradients must be finite.
    Guards against float32 overflow found on 2026-11-10 (LZRAT**INFEXP,
    2**LZRAT, 0.5**(2.5-1.5*LZRAT), (MSUPY-IMIN)**2 in non-selected branches)."""
    if snopfg is None:
        cfg = _config()
    else:
        cfg = _snow_config(snopfg)
    with pytest.warns(UserWarning):
        m = Hspf(cfg, device=torch.device('cpu'))
    ngrid, nsteps = 2000, 365
    torch.manual_seed(7)
    t = torch.arange(nsteps, dtype=torch.float32)
    tmean = (8 - 14 * torch.cos(2 * torch.pi * t / 365)).unsqueeze(1) + torch.randn(nsteps, ngrid) * 4
    scale = torch.tensor([5.0, 20.0, 80.0])[torch.randint(0, 3, (ngrid,))]
    prcp = torch.rand(nsteps, ngrid) * scale * (torch.rand(nsteps, ngrid) < 0.35)
    cols = {'prcp': prcp, 'pet': torch.clamp(0.25 * (tmean + 5), min=0.0), 'tmean': tmean,
            'dewpoint': tmean - 5.0, 'wind': torch.full_like(tmean, 3.0),
            'srad': torch.full_like(tmean, 150.0)}
    x = {'x_phy': torch.stack([cols[v] for v in m.variables], -1),
         'summer': (t % 365 > 90) & (t % 365 < 273)}
    params = (torch.randn(nsteps, ngrid, m.learnable_param_count) * 1.5).requires_grad_(True)
    out = m(x, params)
    assert torch.isfinite(out['streamflow']).all()
    out['streamflow'].mean().backward()
    nbad = int((~torch.isfinite(params.grad)).sum())
    assert nbad == 0, f'{nbad} non-finite gradients'


# ------------------------------------------------------------ IMPLND IWATER
def _imp_model(**kw):
    with pytest.warns(UserWarning, match='provisional'):
        return Hspf(_config(hspf={'impervious': {'RTOPFG': 0}}, **kw),
                    device=torch.device('cpu'))


def test_impervious_structure_and_missing_fraction():
    m = _imp_model()
    assert {'RETSC', 'NSUR_IMP'} <= set(m.parameter_bounds)
    assert len(m._init_states(NGRID)) == len(m.state_names)
    x, params = _inputs(m)
    with pytest.raises(ValueError, match='frac_imp'):
        m(x, params)


def test_impervious_zero_fraction_equals_pervious_only(model):
    """frac_imp = 0 must reproduce the PERLND-only model exactly."""
    m = _imp_model()
    x, pb = _inputs(model)
    nb = len(model.parameter_bounds)
    extra = torch.randn(NSTEPS, NGRID, 2)
    pi = torch.cat([pb[..., :nb], extra, pb[..., nb:]], -1)
    assert pi.shape[-1] == m.learnable_param_count
    ref = model(x, pb)
    out = m({**x, 'frac_imp': torch.zeros(NGRID)}, pi)
    for k in ('streamflow', 'srflow', 'AET_hydro', 'gwflow'):
        assert torch.allclose(out[k], ref[k], atol=1e-6, rtol=0), k
    assert out['impervious_runoff'].abs().max() == 0


def test_impervious_full_fraction_and_gradients():
    m = _imp_model(routing=False)
    x, params = _inputs(m)
    params.requires_grad_(True)
    out = m({**x, 'frac_imp': torch.ones(NGRID)}, params)
    assert torch.allclose(out['streamflow'], out['impervious_runoff'], atol=1e-6)
    assert out['gwflow'].abs().max() == 0
    m(x | {'frac_imp': torch.full((NGRID,), 0.3)}, params)['streamflow'].sum().backward()
    g = params.grad
    nb = list(m.parameter_bounds)
    for name in ('RETSC', 'NSUR_IMP'):
        assert torch.isfinite(g[..., nb.index(name)]).all()
    assert g[..., nb.index('RETSC')].abs().sum() > 0


@pytest.mark.parametrize('snopfg', [None, 1])
def test_impervious_with_snow_runs(snopfg):
    hcfg = {'impervious': {'RTOPFG': 1}}
    var = ['prcp', 'pet']
    if snopfg is not None:
        hcfg['snow'] = {'SNOPFG': snopfg}
        var = ['prcp', 'pet', 'tmean']
    with pytest.warns(UserWarning):
        m = Hspf(_config(hspf=hcfg, variables=var), device=torch.device('cpu'))
    torch.manual_seed(3)
    prcp = torch.rand(NSTEPS, NGRID) * 30.0 * (torch.rand(NSTEPS, NGRID) < 0.4)
    cols = [prcp, torch.rand(NSTEPS, NGRID) * 3 + 1]
    if snopfg is not None:
        cols.append(torch.randn(NSTEPS, NGRID) * 6.0)
    params = torch.randn(NSTEPS, NGRID, m.learnable_param_count, requires_grad=True)
    out = m({'x_phy': torch.stack(cols, -1), 'frac_imp': torch.rand(NGRID) * 0.5}, params)
    assert torch.isfinite(out['streamflow']).all()
    out['streamflow'].sum().backward()
    assert torch.isfinite(params.grad).all()


# ------------------------------------------------------------ E2 forcing names
E2_VARS = ['PREC', 'GATMP', 'DTMPG', 'WINMOV', 'SOLRAD', 'PETINP']  # e2_03_metadados.json


def test_e2_names_and_units_equal_generic():
    """E2 file units (WINMOV km/day, SOLRAD Ly/day) give the same result as the
    generic names (wind m/s, srad W/m2) after the unit change."""
    with pytest.warns(UserWarning):
        mg = Hspf(_snow_config(0), device=torch.device('cpu'))
    with pytest.warns(UserWarning):
        me = Hspf(_config(variables=E2_VARS, hspf={'snow': {'SNOPFG': 0}}),
                  device=torch.device('cpu'))
    xg, params = _snow_inputs(mg)
    g = {v: xg['x_phy'][..., i] for i, v in enumerate(mg.variables)}
    e2 = {'PREC': g['prcp'], 'GATMP': g['tmean'], 'DTMPG': g['dewpoint'],
          'WINMOV': g['wind'] * 86.4, 'SOLRAD': g['srad'] * 86400.0 / 41840.0,
          'PETINP': g['pet']}
    xe = {'x_phy': torch.stack([e2[v] for v in E2_VARS], -1), 'summer': xg['summer']}
    og, oe = mg(xg, params), me(xe, params)
    for k in ('streamflow', 'SWE', 'AET_hydro'):
        assert torch.allclose(og[k], oe[k], rtol=1e-5, atol=1e-5), k
    assert og['SWE'].max() > 0


def test_missing_or_duplicate_forcing_raises():
    with pytest.raises(ValueError, match='prec'):
        Hspf(_config(variables=['pet', 'tmean']), device=torch.device('cpu'))
    with pytest.raises(ValueError, match='two forcing'):
        Hspf(_config(variables=['prcp', 'PREC', 'pet']), device=torch.device('cpu'))


def test_basin_params_per_basin_fixed_values():
    """basin_params with a constant value equals fixed_params; unknown names raise."""
    with pytest.warns(UserWarning):
        m1 = Hspf(_config(hspf={'fixed_params': {'SLSUR': 0.05}}), device=torch.device('cpu'))
    with pytest.warns(UserWarning):
        m2 = Hspf(_config(), device=torch.device('cpu'))
    x, params = _inputs(m1)
    o1 = m1(x, params)
    o2 = m2({**x, 'basin_params': {'SLSUR': torch.full((NGRID,), 0.05)}}, params)
    assert torch.allclose(o1['streamflow'], o2['streamflow'], atol=1e-6)
    with pytest.raises(ValueError, match='basin_params'):
        m2({**x, 'basin_params': {'LZSN': torch.ones(NGRID)}}, params)
