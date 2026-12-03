"""Hspf -- differentiable HSPF (dHSPF), hydrodl2 ``BasePhysicsModel`` contract.

Content: PERLND SNOW (optional; energy balance or degree-day) + PWATER, optional
IMPLND IWATER (impervious fraction of the basin), daily step, lumped basin with ``nmul`` parallel PERLND components, gamma
unit-hydrograph routing (hydrodl2 ``uh_gamma``/``uh_conv``, as in Hbv) as a
provisional stand-in for RCHRES (project roadmap, Fase 4).

Patterns followed: hydrodl2 ``models/hbv/hbv.py`` (Hbv): config keys,
``_unpack_parameters`` (sigmoid on raw NN output), ``_descale_phy_parameters``
(static = last time step, dynamic via ``dynamic_params``), warm-up under
``torch.no_grad()``, ``trim_warmup``, state caching.

Forcing variables (``config['variables']``, order = x_phy last dim). Two
accepted spellings per role (see FORCING_SPEC); the HSPF names are those of
the E2 files (``e2_03_forcantes_hspf.npy``, order in ``e2_03_metadados.json``):
  role      generic name [unit]        HSPF/E2 name [unit]     needed
  prec      prcp [mm/day]              PREC [mm/day]           always
  pet       pet [mm/day]               PETINP [mm/day]         always
  airtmp    tmean [deg C]              GATMP [deg C]           snow on
  dewtmp    dewpoint [deg C]           DTMPG [deg C]           SNOPFG = 0
  wind      wind [m/s]                 WINMOV [km/day]         SNOPFG = 0
  solrad    srad [W/m2, daily mean]    SOLRAD [Ly/day]         SNOPFG = 0
  cloud     cloud [tenths]             CLOUD [tenths]          CLOUDFG = 1
SNOPFG = 0 also needs ``x_dict['summer']`` (bool [nsteps] or [nsteps, ngrid]):
True for Apr-Sep (HSP2 SEASONS), selects the albedo curve.
IMPLND (``config['hspf']['impervious'] = {RTOPFG: ...}``) needs
``x_dict['frac_imp']`` [ngrid], impervious fraction 0-1 (e.g. from an NLCD
impervious attribute). Basin fluxes = (1-f)*PERLND + f*IMPLND. The IMPLND part
uses the PERLND SNOW outputs (one snow pack per basin; HSPF has a separate SNOW
per IMPLND -- simplification, identical only with equal snow parameters).
Fixed (non-learned) parameters may be given per basin in
``x_dict['basin_params'] = {name: tensor [ngrid]}`` (HSPF English units), e.g.
MELEV (ft) or SLSUR from basin attributes; names must be in ``fixed_params``.
Parameters are in HSPF English units; output fluxes in mm/day.
"""

import warnings
from typing import Any, Optional

import torch

from hydrodl2.core.calc import change_param_range, trim_warmup, uh_conv, uh_gamma
from hydrodl2.models.base import BasePhysicsModel

# Absolute imports: hydrodl2.load_model loads model files standalone
# (importlib spec_from_file_location), so relative imports would fail.
from dhspf.models.hspf.pwater import (PwaterFlags, PwaterState, pwater_step,
                                      pwater_supply)
from dhspf.models.hspf.snow import SnowFlags, SnowState, snow_step
from dhspf.models.hspf.iwater import IwaterFlags, IwaterState, iwater_step, iwater_supply
from dhspf.models.hspf.pqual import (MGL_TO_LB_PER_ACIN, PqualFlags, PqualState,
                                     pqual_step)

MM_PER_IN = 25.4
LY_DAY_PER_WM2 = 86400.0 / 41840.0     # 1 langley = 41 840 J/m2
MI_DAY_PER_MS = 86400.0 / 1609.344     # m/s -> miles/day
MI_PER_KM = 1.0 / 1.609344
LBAC_PER_KGHA = 0.892179            # kg/ha -> lb/ac


def _c2f(v):
    return v * 9.0 / 5.0 + 32.0


# variable name -> (role, conversion to HSPF English units)
FORCING_SPEC = {
    'prcp': ('prec', lambda v: v / MM_PER_IN), 'PREC': ('prec', lambda v: v / MM_PER_IN),
    'pet': ('pet', lambda v: v / MM_PER_IN), 'PETINP': ('pet', lambda v: v / MM_PER_IN),
    'tmean': ('airtmp', _c2f), 'GATMP': ('airtmp', _c2f),
    'dewpoint': ('dewtmp', _c2f), 'DTMPG': ('dewtmp', _c2f),
    'wind': ('wind', lambda v: v * MI_DAY_PER_MS),
    'WINMOV': ('wind', lambda v: v * MI_PER_KM),
    'srad': ('solrad', lambda v: v * LY_DAY_PER_WM2), 'SOLRAD': ('solrad', lambda v: v),
    'cloud': ('cloud', lambda v: v), 'CLOUD': ('cloud', lambda v: v),
    # PQUAL (decision A1): N load reaching the surface store, kg-N/ha/day -> lb/ac/day
    'NLOAD': ('nload', lambda v: v * LBAC_PER_KGHA),
}

# Bounds = HSPF User Manual Min/Max (Engl units), section 4.4(1):
#   PWAT-PARM2 (p. 322), PWAT-PARM3 (p. 323), PWAT-PARM4 (p. 325),
#   SNOW-PARM1 (p. 312), SNOW-PARM2 (p. 314).
# PROVISIONAL = manual gives no Max, or Max is not usable for a sigmoid
# mapping, or the parameter is absent from the manual held in the project.
# Replace with evidence-based ranges (e.g. BASINS Technical Note 6).
PWATER_BOUNDS = {
    'LZSN': [0.01, 100.0],      # in            PWAT-PARM2
    'INFILT': [0.0001, 100.0],  # in/hr         PWAT-PARM2
    'AGWRC': [0.001, 0.999],    # 1/day         PWAT-PARM2
    'INFEXP': [0.0, 10.0],      # -             PWAT-PARM3
    'INFILD': [1.0, 2.0],       # -             PWAT-PARM3
    'DEEPFR': [0.0, 1.0],       # -             PWAT-PARM3
    'BASETP': [0.0, 1.0],       # -             PWAT-PARM3
    'AGWETP': [0.0, 1.0],       # -             PWAT-PARM3
    'CEPSC': [0.0, 10.0],       # in            PWAT-PARM4
    'UZSN': [0.01, 10.0],       # in            PWAT-PARM4
    'NSUR': [0.001, 1.0],       # -             PWAT-PARM4
    'INTFW': [0.0, 10.0],       # -  PROVISIONAL max (manual: Max = none)
    'IRC': [1.0e-30, 0.999],    # 1/day         PWAT-PARM4
    'LZETP': [0.0, 0.999],      # -             PWAT-PARM4
}
SNOW_BOUNDS_COMMON = {
    'SNOWCF': [1.0, 1.5],       # -  PROVISIONAL (manual: 1.0-100.0)
    'COVIND': [0.01, 10.0],     # in PROVISIONAL max (manual: Max = none)
    'MWATER': [0.0, 1.0],       # -             SNOW-PARM2
    'MGMELT': [0.0, 1.0],       # in/day        SNOW-PARM2
    'TSNOW': [30.0, 40.0],      # degF          SNOW-PARM2 (grad only if smoothed)
    'FOREST': [0.0, 1.0],       # -             PWAT-PARM2 (used when CSNOFG=1)
}
SNOW_BOUNDS_ENERGY = {
    'SHADE': [0.0, 1.0],        # -             SNOW-PARM1
    'RDCSN': [0.01, 1.0],       # -             SNOW-PARM2
    'SNOEVP': [0.0, 1.0],       # -             SNOW-PARM2
    'CCFACT': [0.0, 2.0],       # -             SNOW-PARM2
}
SNOW_BOUNDS_DEGDAY = {
    'KMELT': [0.0, 0.2],        # in/degF/day PROVISIONAL (not in project manual)
    'TBASE': [30.0, 40.0],      # degF        PROVISIONAL (not in project manual)
}
PROVISIONAL_BOUNDS = {'INTFW', 'SNOWCF', 'COVIND', 'KMELT', 'TBASE',
                      'ACQOP', 'REMQOP', 'WSQOP', 'IOQC', 'AOQC'}
# Ranges spanning >= 3 orders of magnitude are mapped in log space
# (design choice, not from the manual).
LOG_SCALE = {'NSUR_IMP', 'LZSN', 'INFILT', 'UZSN', 'NSUR', 'COVIND'}

# Not learned by default. KVARY: manual default 0.0. LSUR/SLSUR: values of
# the manual PWAT-PARM2 example (p. 321) -- PLACEHOLDERS (use basin
# attributes). PETMAX/PETMIN: PWAT-PARM3 defaults (degF). FZG/FZGL:
# PWAT-PARM5 defaults. MELEV: placeholder (use basin mean elevation, ft).
# RDCSN fixed at its default when SNOPFG = 1 (no effect on water there).
FIXED_DEFAULTS = {'KVARY': 0.0, 'LSUR': 400.0, 'SLSUR': 0.001}
# IMPLND: HSPF User Manual IWAT-PARM2 (p. 467). RETSC: Min 0, Max 10 in
# (manual); very wide for a sigmoid mapping, typical values are far below.
# NSUR_IMP = IMPLND NSUR (renamed: PERLND also has NSUR), Min 0.001, Max 1.
IWATER_BOUNDS = {
    'RETSC': [0.0, 10.0],       # in            IWAT-PARM2
    'NSUR_IMP': [0.001, 1.0],   # -             IWAT-PARM2
}
# IMP_LSUR/IMP_SLSUR: placeholders = the PERLND placeholders.
# PQUAL (one constituent, NO3-N; qty = lb). HSPF User Manual QUAL-INPUT (p. 370):
# ACQOP Min 0, SQOLIM Min 1e-6, WSQOP Min 0.01 (Def 1.64), IOQC/AOQC Min 0; no
# Max given -> all upper bounds PROVISIONAL (assistant's choice, 2026-11-11;
# IOQC/AOQC upper bound from observed NO3, E4: p99 15 mg-N/L, max 72).
# NLOADF: dHSPF factor (not HSPF): fraction of the gTREND N load (x 'NLOAD')
# that enters the surface store as ADFX (manual eq. 3).
# Reparameterisation: the network learns REMQOP (unit removal rate, eq. 6) in
# (0, 1] instead of SQOLIM; SQOLIM = ACQOP/REMQOP. Guarantees SQOLIM >= ACQOP
# (eq. 5 is unstable otherwise).
PQUAL_BOUNDS = {
    'ACQOP': [1.0e-4, 1.0],     # lb/ac/day   PROVISIONAL
    'REMQOP': [1.0e-3, 1.0],    # 1/day       dHSPF reparam. of SQOLIM
    'WSQOP': [0.01, 10.0],      # in/hr       PROVISIONAL max
    'IOQC': [1.0e-3, 50.0],     # mg/L        PROVISIONAL
    'AOQC': [1.0e-3, 50.0],     # mg/L        PROVISIONAL
    'NLOADF': [0.0, 1.0],       # -           dHSPF
}
PQUAL_LOG_SCALE = {'ACQOP', 'REMQOP', 'WSQOP', 'IOQC', 'AOQC'}
FIXED_IMP_DEFAULTS = {'IMP_LSUR': 400.0, 'IMP_SLSUR': 0.001}
FIXED_SNOW_DEFAULTS = {'PETMAX': 40.0, 'PETMIN': 35.0, 'FZG': 1.0, 'FZGL': 0.1,
                       'MELEV': 0.0, 'RDCSN': 0.15, 'SHADE': 0.0,
                       'SNOEVP': 0.1, 'CCFACT': 1.0}


class Hspf(BasePhysicsModel):
    """dHSPF: PERLND (SNOW +) PWATER + gamma UH routing."""

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.name = 'HSPF (SNOW+PWATER)'
        self.config = config
        self.initialize = False
        self.warmup = 0
        self.warmup_states = True
        self.dynamic_params = []
        self.dy_drop = 0.0
        self.variables = ['prcp', 'pet']
        self.routing = True
        self.nearzero = 1e-5
        self.nmul = 1
        self.cache_states = False
        self.device = device
        self.routing_len = 15
        self.delt = 1440.0  # minutes; daily step (IWAND / dMG HydroLoader)
        self.flags = PwaterFlags(cache_lzfrac=False)  # see pwater.py notes
        self.inf_hours = None   # dHSPF option, see pwater_step (None = HSPF)
        self.snow_on = False
        self.snow_flags = SnowFlags()
        self.imp_on = False
        self.pq_on = False
        self.pqflags = PqualFlags()
        self.iflags = IwaterFlags()
        self.fimp = None
        self.fixed_params = dict(FIXED_DEFAULTS)
        self.states, self._state_cache = None, None
        provisional = set(PROVISIONAL_BOUNDS)
        hcfg = {}

        if not device:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if config is not None:
            self.warmup = config.get('warmup', self.warmup)
            self.warmup_states = config.get('warmup_states', self.warmup_states)
            self.dy_drop = config.get('dy_drop', self.dy_drop)
            self.dynamic_params = config.get('dynamic_params', {}).get(
                self.__class__.__name__, self.dynamic_params)
            self.variables = config.get('variables', self.variables)
            self.routing = config.get('routing', self.routing)
            self.nearzero = config.get('nearzero', self.nearzero)
            self.nmul = config.get('nmul', self.nmul)
            self.cache_states = config.get('cache_states', False)
            hcfg = config.get('hspf', {})
            self.flags = PwaterFlags(**{**self.flags._asdict(),
                                        **hcfg.get('flags', {})})
            self.inf_hours = hcfg.get('inf_hours', None)
            if self.inf_hours is not None and not (0 < float(self.inf_hours) <= 24):
                raise ValueError('hspf.inf_hours must be in (0, 24]')
            scfg = hcfg.get('snow')
            if scfg is not None:
                self.snow_on = True
                self.snow_flags = SnowFlags(**scfg)
            qcfg = hcfg.get('pqual')
            if qcfg is not None:
                self.pq_on = True
                self.pqflags = PqualFlags(**qcfg)
                self.name = self.name.replace(')', '+PQUAL)')
            icfg = hcfg.get('impervious')
            if icfg is not None:
                self.imp_on = True
                self.iflags = IwaterFlags(**icfg)
                self.name = self.name.replace(')', '+IWATER)')

        self._roles = {}
        for i, v in enumerate(self.variables):
            if v in FORCING_SPEC:
                role = FORCING_SPEC[v][0]
                if role in self._roles:
                    raise ValueError(f'Hspf: two forcing variables for role {role!r}')
                self._roles[role] = (i, FORCING_SPEC[v][1])
        for role in ('prec', 'pet'):
            if role not in self._roles:
                raise ValueError(f'Hspf: missing forcing variable for {role!r} '
                                 f'(accepted names: {sorted(k for k, r in FORCING_SPEC.items() if r[0] == role)})')
        self.parameter_bounds = {k: list(v) for k, v in PWATER_BOUNDS.items()}
        if self.snow_on:
            self.parameter_bounds.update({k: list(v) for k, v in SNOW_BOUNDS_COMMON.items()})
            extra = SNOW_BOUNDS_ENERGY if self.snow_flags.SNOPFG == 0 else SNOW_BOUNDS_DEGDAY
            self.parameter_bounds.update({k: list(v) for k, v in extra.items()})
            for k, v in FIXED_SNOW_DEFAULTS.items():
                if k not in self.parameter_bounds:
                    self.fixed_params[k] = v
            need = ['airtmp'] + (['dewtmp', 'wind', 'solrad'] if self.snow_flags.SNOPFG == 0 else [])
            if self.snow_flags.CLOUDFG:
                need.append('cloud')
            missing = [v for v in need if v not in self._roles]
            if missing:
                raise ValueError(f'Hspf snow: missing forcing variables for roles {missing}')
        if self.imp_on:
            self.parameter_bounds.update({k: list(v) for k, v in IWATER_BOUNDS.items()})
            self.fixed_params.update(FIXED_IMP_DEFAULTS)
        if self.pq_on:
            pqb = dict(PQUAL_BOUNDS)
            if not self.pqflags.QSOFG:
                for k in ('ACQOP', 'REMQOP', 'WSQOP', 'NLOADF'):
                    pqb.pop(k)
            if not self.pqflags.QIFWFG:
                pqb.pop('IOQC')
            if not self.pqflags.QAGWFG:
                pqb.pop('AOQC')
            self.parameter_bounds.update({k: list(v) for k, v in pqb.items()})
            if self.pqflags.QSOFG and 'nload' not in self._roles:
                raise ValueError("Hspf pqual with QSOFG: needs forcing variable 'NLOAD'")
        for k, v in hcfg.get('parameter_bounds', {}).items():
            self.parameter_bounds[k] = list(v)
            provisional.discard(k)
        for k, v in hcfg.get('fixed_params', {}).items():  # learned -> fixed
            self.fixed_params[k] = v
            self.parameter_bounds.pop(k, None)
        user_fixed = set(hcfg.get('fixed_params', {}))
        for k in list(self.fixed_params):  # a learned parameter is never fixed
            if k in self.parameter_bounds and k not in user_fixed:
                del self.fixed_params[k]
        self.log_scale = set(LOG_SCALE) | (PQUAL_LOG_SCALE if self.pq_on else set())
        self.routing_parameter_bounds = {'route_a': [0, 2.9], 'route_b': [0, 6.5]}

        self.n_pw = len(PwaterState._fields)
        self.state_names = list(PwaterState._fields)
        if self.snow_on:
            self.state_names += ['SNOW_' + f for f in SnowState._fields]
        self.n_sn = len(SnowState._fields) if self.snow_on else 0
        self.n_imp = len(IwaterState._fields) if self.imp_on else 0
        if self.imp_on:
            self.state_names += ['IMP_' + f for f in IwaterState._fields]
        if self.pq_on:
            self.state_names += ['PQ_' + f for f in PqualState._fields]
        self.flux_names = [
            'streamflow', 'srflow', 'ssflow', 'gwflow',
            'AET_hydro', 'PET_hydro',
            'streamflow_no_rout', 'srflow_no_rout', 'ssflow_no_rout',
            'gwflow_no_rout', 'infiltration', 'percolation', 'deep_loss',
            'LZS', 'UZS', 'AGWS', 'BFI',
        ] + (['SWE', 'snowmelt_yield', 'snowfall'] if self.snow_on else []) + (
            ['impervious_runoff', 'impervious_evap'] if self.imp_on else []) + (
            ['no3_load', 'no3_conc', 'no3_surface', 'no3_interflow', 'no3_groundwater',
             'no3_sqo', 'no3_load_no_rout'] if self.pq_on else [])

        prov = provisional & set(self.parameter_bounds)
        if prov:
            warnings.warn(f'Hspf: provisional parameter bounds in use: {sorted(prov)}')
        self._set_parameters()

    # ------------------------------------------------------------ params
    def _set_parameters(self) -> None:
        self.phy_param_names = self.parameter_bounds.keys()
        self.routing_param_names = (
            self.routing_parameter_bounds.keys() if self.routing else [])
        self.learnable_param_count = (
            len(self.phy_param_names) * self.nmul + len(self.routing_param_names))

    def _unpack_parameters(self, parameters: torch.Tensor):
        n = len(self.parameter_bounds)
        phy = torch.sigmoid(parameters[:, :, : n * self.nmul]).view(
            parameters.shape[0], parameters.shape[1], n, self.nmul)
        rout = None
        if self.routing:
            rout = torch.sigmoid(parameters[-1, :, n * self.nmul:])
        return phy, rout

    def _scale(self, name: str, s: torch.Tensor) -> torch.Tensor:
        lo, hi = self.parameter_bounds[name]
        if name in self.log_scale:
            llo = torch.log(torch.tensor(lo, dtype=s.dtype, device=s.device))
            lhi = torch.log(torch.tensor(hi, dtype=s.dtype, device=s.device))
            return torch.exp(llo + s * (lhi - llo))
        return change_param_range(param=s, bounds=[lo, hi])

    def _descale_phy_parameters(self, phy_params, dy_list):
        nsteps, ngrid = phy_params.shape[0], phy_params.shape[1]
        pmat = torch.ones([1, ngrid, 1]) * self.dy_drop
        out = {}
        for i, name in enumerate(self.parameter_bounds.keys()):
            sta = phy_params[-1, :, i, :].unsqueeze(0).expand(nsteps, -1, -1)
            if name in dy_list:
                dyn = phy_params[:, :, i, :]
                drmask = torch.bernoulli(pmat).detach_().to(phy_params.device)
                out[name] = self._scale(name, dyn * (1 - drmask) + sta * drmask)
            else:
                out[name] = self._scale(name, sta)
        return out

    # ------------------------------------------------------------ states
    def _init_states(self, ngrid: int) -> tuple[torch.Tensor, ...]:
        def f(v):
            return torch.full((ngrid, self.nmul), v, dtype=torch.float32,
                              device=self.device)
        v0 = self.initial_state_value
        pw = PwaterState(f(v0), f(0.0), f(v0), f(0.0), f(v0), f(v0), f(0.0),
                         f(-1.0e30), f(0.0), f(-1.0e30), f(1.0))
        imp = tuple(IwaterState(f(0.0), f(0.0), f(1.0))) if self.imp_on else ()
        imp = imp + ((f(0.0),) if self.pq_on else ())
        if not self.snow_on:
            return tuple(pw) + imp
        # no initial pack (HSP2 NOPACK branch). COVINX = 0 is replaced by
        # 0.1*COVIND at the first step (see _PBM); SNOTMP is overwritten on
        # every wet day at a daily step (HRFG always on).
        z = f(0.0)
        sn = SnowState(
            PACKF=z, PACKI=z, PACKW=z, PDEPTH=z, RDENPF=z, COVINX=z, DULL=z,
            NEGHTS=z, PAKTMP=f(32.0), SNOCOV=z, SKYCLR=f(1.0), XLNMLT=z,
            HR6FG=f(1.0), DEWTMP=z, SNOTMP=f(32.0), RDNSN=z, COMPCT=z, VAP=z,
            SNOWEP=z, MOSTHT=z, MNEGHS=z, NEGHT=z, GMELTR=z, PACKWC=z,
            OLDPREC=z, ALBEDO=z)
        return tuple(pw) + tuple(sn) + imp

    # ------------------------------------------------------------ forward
    def forward(self, x_dict: dict[str, torch.Tensor], parameters: torch.Tensor):
        x = x_dict['x_phy']
        self.muwts = x_dict.get('muwts', None)
        self.summer = x_dict.get('summer', None)
        self.basin_params = x_dict.get('basin_params', {}) or {}
        bad = [k for k in self.basin_params if k not in self.fixed_params]
        if bad:
            raise ValueError(f'Hspf basin_params not in fixed_params: {bad}')
        if self.snow_on and self.snow_flags.SNOPFG == 0 and self.summer is None:
            raise ValueError("Hspf energy-balance snow needs x_dict['summer']")
        if self.imp_on:
            fi = x_dict.get('frac_imp', None)
            if fi is None:
                raise ValueError("Hspf impervious on: needs x_dict['frac_imp'] [ngrid]")
            self.fimp = fi.reshape(-1, 1).to(dtype=x.dtype, device=x.device)
            if bool((self.fimp < 0).any()) or bool((self.fimp > 1).any()):
                raise ValueError('frac_imp must be within [0, 1]')
        ngrid = x.shape[1]
        phy_params, routing_params = self._unpack_parameters(parameters)
        if self.routing:
            self.routing_param_dict = self._descale_route_parameters(routing_params)

        if self.warmup_states:
            warmup, pred_cutoff = self.warmup, 0
        else:
            warmup, pred_cutoff = 0, self.warmup

        if (not self.states) or (not self.cache_states):
            states = self._init_states(ngrid)
        else:
            states = self.states

        if warmup > 0:
            with torch.no_grad():
                pw = self._descale_phy_parameters(phy_params[:warmup], dy_list=[])
                init_flag, route_flag = self.initialize, self.routing
                self.initialize, self.routing = True, False
                states = self._PBM(x[:warmup], states, pw, t0=0)
                self.initialize, self.routing = init_flag, route_flag

        pdict = self._descale_phy_parameters(phy_params[warmup:],
                                             dy_list=self.dynamic_params)
        fluxes, states = self._PBM(x[warmup:], states, pdict, t0=warmup)
        fluxes = trim_warmup(fluxes, pred_cutoff, x.shape[0] - warmup)

        self._state_cache = tuple(s.detach() for s in states)
        if self.cache_states:
            self.states = self._state_cache
        return fluxes

    def _var(self, forcing, role):
        """Forcing of a role, converted to HSPF English units, [t, grid, nmul]."""
        i, conv = self._roles[role]
        return conv(forcing[:, :, i]).unsqueeze(2).expand(-1, -1, self.nmul)

    def _PBM(self, forcing, states, full_param_dict, t0=0):
        state = PwaterState(*states[: self.n_pw])
        nsteps, ngrid = forcing.shape[0], forcing.shape[1]
        Pm = self._var(forcing, 'prec')
        PETm = self._var(forcing, 'pet')
        fixed = {k: torch.full_like(Pm[0], v) for k, v in self.fixed_params.items()}
        for k, v in getattr(self, 'basin_params', {}).items():
            fixed[k] = v.reshape(-1, 1).to(Pm).expand_as(Pm[0])

        if self.snow_on:
            sstate = SnowState(*states[self.n_pw:self.n_pw + self.n_sn])
            TF = self._var(forcing, 'airtmp')
            met = {}
            if self.snow_flags.SNOPFG == 0:
                met['DTMPG'] = self._var(forcing, 'dewtmp')
                met['WINMOV'] = self._var(forcing, 'wind')
                met['SOLRAD'] = self._var(forcing, 'solrad')
            else:
                met['DTMPG'] = TF
                met['WINMOV'] = met['SOLRAD'] = torch.zeros_like(TF)
            if self.snow_flags.CLOUDFG:
                met['CLOUD'] = self._var(forcing, 'cloud')
            snow_series = {'SWE': [], 'WYIELD': [], 'SNOWF': []}

        if self.imp_on:
            istate = IwaterState(*states[self.n_pw + self.n_sn:
                                         self.n_pw + self.n_sn + self.n_imp])
            iseries = {'SURO': [], 'IMPEV': [], 'PET': []}
        if self.pq_on:
            qstate = PqualState(*states[self.n_pw + self.n_sn + self.n_imp:])
            NL = self._var(forcing, 'nload') if self.pqflags.QSOFG else None
            qseries = {'SOQO': [], 'IOQUAL': [], 'AOQUAL': [], 'POQUAL': [], 'SQO': []}
        keep = ('SURO', 'IFWO', 'AGWO', 'PERO', 'TAET', 'INFIL', 'PERC', 'IGWI', 'PET')
        series = {k: [] for k in keep}
        lzs_s, uzs_s, agws_s = [], [], []
        for t in range(nsteps):
            p_t = {k: v[t] for k, v in full_param_dict.items()}
            p_t.update(fixed)
            snow_in = None
            if self.snow_on:
                if t == 0:  # HSP2 NOPACK init: COVINX = 0.1*COVIND
                    sstate = sstate._replace(COVINX=torch.where(
                        (sstate.PACKF == 0.0) & (sstate.COVINX == 0.0),
                        0.1 * p_t['COVIND'], sstate.COVINX))
                summer = True
                if self.summer is not None:
                    sm = self.summer[t0 + t]
                    summer = sm.reshape(-1, 1) if sm.dim() > 0 else sm
                f_t = {k: v[t] for k, v in met.items()}
                sstate, sfx = snow_step(sstate, TF[t], Pm[t], f_t, p_t, self.delt,
                                        True, True, summer, self.snow_flags)
                snow_in = {'RAINF': sfx['RAINF'], 'SNOCOV': sfx['SNOCOV'],
                           'WYIELD': sfx['WYIELD'], 'AIRTMP': TF[t],
                           'PACKI': sfx['PACKI']}
                snow_series['SWE'].append(sfx['PACK'])
                snow_series['WYIELD'].append(sfx['WYIELD'])
                snow_series['SNOWF'].append(sfx['SNOWF'])
            sup, pe, inffac, petadj = pwater_supply(
                state, Pm[t], PETm[t], p_t, snow_in, True, self.snow_flags.ICEFG)
            state, flux = pwater_step(state, sup, pe, p_t, self.delt / 60.0, True,
                                      self.flags, inffac, petadj, self.inf_hours)
            for k in keep:
                series[k].append(flux[k])
            if self.imp_on:
                pi = {'RETSC': p_t['RETSC'], 'NSUR': p_t['NSUR_IMP'],
                      'LSUR': p_t['IMP_LSUR'], 'SLSUR': p_t['IMP_SLSUR']}
                if self.snow_on:
                    pi['PETMAX'], pi['PETMIN'] = p_t['PETMAX'], p_t['PETMIN']
                isup, ipe, ipa = iwater_supply(istate, Pm[t], PETm[t], pi, snow_in, True)
                istate, ifx = iwater_step(istate, isup, ipe, pi, self.delt / 60.0,
                                          self.iflags, ipa)
                for k in iseries:
                    iseries[k].append(ifx[k])
            if self.pq_on:
                adfx = None
                if self.pqflags.QSOFG:
                    adfx = p_t['NLOADF'] * NL[t] * (self.delt / 1440.0)
                    p_t = {**p_t, 'SQOLIM': p_t['ACQOP'] / p_t['REMQOP']}
                qstate, qfx = pqual_step(qstate, flux['SURO'], flux['IFWO'], flux['AGWO'],
                                         Pm[t], p_t, self.delt / 60.0, True, self.pqflags, adfx)
                for k in qseries:
                    qseries[k].append(qfx[k])
            lzs_s.append(state.LZS); uzs_s.append(state.UZS); agws_s.append(state.AGWS)

        all_states = (tuple(state) + (tuple(sstate) if self.snow_on else ())
                      + (tuple(istate) if self.imp_on else ())
                      + (tuple(qstate) if self.pq_on else ()))
        if self.initialize:
            return all_states

        S = {k: torch.stack(v, 0) * MM_PER_IN for k, v in series.items()}

        def avg(v):
            if self.muwts is None:
                return v.mean(-1)
            return (v * self.muwts).sum(-1)

        if self.imp_on:
            # area weighting: pervious fluxes per basin area = (1-f)*flux
            I = {k: torch.stack(v, 0) * MM_PER_IN for k, v in iseries.items()}
            fi, fp = self.fimp, 1.0 - self.fimp
            S_imp = {'SURO': fi * I['SURO'], 'IMPEV': fi * I['IMPEV']}
            S = {k: fp * v for k, v in S.items()}
            S['TAET'] = S['TAET'] + S_imp['IMPEV']
            S['PET'] = S['PET'] + fi * I['PET']
            S['SURO'] = S['SURO'] + S_imp['SURO']
            S['PERO'] = S['PERO'] + S_imp['SURO']
        Qsim, Q0, Q1, Q2 = avg(S['PERO']), avg(S['SURO']), avg(S['IFWO']), avg(S['AGWO'])

        if self.routing:
            UH = uh_gamma(
                self.routing_param_dict['route_a'].repeat(nsteps, 1).unsqueeze(-1),
                self.routing_param_dict['route_b'].repeat(nsteps, 1).unsqueeze(-1),
                lenF=self.routing_len,
            ).permute([1, 2, 0])

            def route(q):
                rf = torch.unsqueeze(q, -1).permute([1, 2, 0])
                return uh_conv(rf, UH).permute([2, 0, 1])

            Qs, Q0r, Q1r, Q2r = route(Qsim), route(Q0), route(Q1), route(Q2)
        else:
            def route(q):
                return q.unsqueeze(-1)
            Qs, Q0r, Q1r, Q2r = (q.unsqueeze(-1) for q in (Qsim, Q0, Q1, Q2))

        bfi = 100 * (Q2r.sum(0) / (Qs.sum(0) + self.nearzero))[:, 0]
        k = lambda v: avg(v).unsqueeze(-1)  # noqa: E731
        flux_dict = {
            'streamflow': Qs, 'srflow': Q0r, 'ssflow': Q1r, 'gwflow': Q2r,
            'AET_hydro': k(S['TAET']), 'PET_hydro': k(S['PET']),
            'streamflow_no_rout': Qsim.unsqueeze(-1),
            'srflow_no_rout': Q0.unsqueeze(-1), 'ssflow_no_rout': Q1.unsqueeze(-1),
            'gwflow_no_rout': Q2.unsqueeze(-1),
            'infiltration': k(S['INFIL']), 'percolation': k(S['PERC']),
            'deep_loss': k(S['IGWI']),
            'LZS': k(torch.stack(lzs_s) * MM_PER_IN),
            'UZS': k(torch.stack(uzs_s) * MM_PER_IN),
            'AGWS': k(torch.stack(agws_s) * MM_PER_IN),
            'BFI': bfi,
        }
        if self.snow_on:
            flux_dict['SWE'] = k(torch.stack(snow_series['SWE']) * MM_PER_IN)
            flux_dict['snowmelt_yield'] = k(torch.stack(snow_series['WYIELD']) * MM_PER_IN)
            flux_dict['snowfall'] = k(torch.stack(snow_series['SNOWF']) * MM_PER_IN)
        if self.imp_on:
            flux_dict['impervious_runoff'] = k(S_imp['SURO'])
            flux_dict['impervious_evap'] = k(S_imp['IMPEV'])
        if self.pq_on:
            # loads lb/ac/interval -> kg-N/ha/day, per basin area (pervious only:
            # no IQUAL for the impervious fraction)
            fp = (1.0 - self.fimp) if self.imp_on else 1.0
            cf = 1.0 / LBAC_PER_KGHA * (1440.0 / self.delt)
            L = {k: fp * torch.stack(v, 0) * cf for k, v in qseries.items() if k != 'SQO'}
            Lsum = avg(L['POQUAL'])
            Lr = route(Lsum)
            # concentration at the outlet: routed load / routed flow (no in-stream
            # reaction), converted back with the HSP2 PQUAL factor so that a flow
            # of a single concentration C returns exactly C (mg/L)
            pos = Qs > 0.0
            lb_ac = Lr * LBAC_PER_KGHA * (self.delt / 1440.0)
            q_in = torch.where(pos, Qs, torch.ones_like(Qs)) / MM_PER_IN
            conc = torch.where(pos, lb_ac / (q_in * MGL_TO_LB_PER_ACIN),
                               torch.full_like(Qs, float('nan')))
            flux_dict.update({
                'no3_load': Lr, 'no3_conc': conc, 'no3_load_no_rout': Lsum.unsqueeze(-1),
                'no3_surface': k(L['SOQO']), 'no3_interflow': k(L['IOQUAL']),
                'no3_groundwater': k(L['AOQUAL']),
                'no3_sqo': k(torch.stack(qseries['SQO'], 0) / LBAC_PER_KGHA)})
        return flux_dict, all_states
