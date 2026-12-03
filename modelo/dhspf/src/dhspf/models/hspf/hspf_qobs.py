"""HspfQobs -- HSPF PQUAL (NO3-N) driven by OBSERVED streamflow partitioned into
quick and base components (dHSPF project, front "observed flow as input"; decision D33).

No PWATER/SNOW and no routing: the water fluxes come from the outlet streamflow
(gap-filled, D30) split by a recursive digital filter (Lyne-Hollick, D31; IH as
sensitivity). The N chemistry is the existing PQUAL port, unchanged:

  ``dhspf.models.hspf.pqual.pqual_step``  <- HSP2 ``src/hsp2/hsp2/PQUAL.py`` ``_pqual_``
  HSPF User Manual, PQUAL 4.2(1).7, eq. 3-7 (p. 87-89); QUAL-INPUT p. 369-370.

Mapping of the observed components onto the PQUAL pathways (decision D33-1):
  mode 'M3' (default): SURO = FQS * Q_quick ; IFWO = (1 - FQS) * Q_quick ; AGWO = Q_base
                        FQS in [0, 1] is a dHSPF parameter (not HSPF), learned.
                        QUALOF on (surface store SQO; ADFX = NLOADF * NLOAD, decision A1),
                        QUALIF (IOQC) and QUALGW (AOQC) on.
  mode 'M1' (ablation): two end members only: IFWO = Q_quick (IOQC), AGWO = Q_base (AOQC);
                        QUALOF off (no NLOAD needed).
Outlet concentration (mg/L) = (SOQO + IOQUAL + AOQUAL) / (Q_total * MGL_TO_LB_PER_ACIN),
Q_total = Q_quick + Q_base (in/day); where Q_total = 0 the concentration is undefined and is
set to ``hspf_qobs.conc_no_flow`` (default NaN; use 0.0 under dMG, whose Metrics refuses NaN
predictions; the target is NaN on those days, so loss and metrics are unaffected).

Time integration (2026-12-01): ``hspf_qobs.vectorized`` (default False) selects the
original day-by-day loop over ``pqual_step`` (False) or a vectorised-in-time path (True)
with identical equations. In mode M3 (QSOFG = 1, daily step) the only state, the surface
store, follows the affine recurrence obtained by composing manual eq. 5, 3 and 4:
    SQO_t = a_t * SQO_{t-1} + b_t,  a_t = (1 - REMQOP_t) * E_t,  b_t = (ACQOP_t + ADFX_t) * E_t,
    E_t = exp(-SURO_t * 2.30 / WSQOP_t) where SURO_t > 0 and SURO_t*WSFAC >= 1e-5, else 1,
and interflow/groundwater loads have no state. The recurrence is solved in blocks of
``hspf_qobs.scan_block`` days (default 32): inside a block by a lower-triangular matrix of
products exp(sum log a) (log a clipped at log 1e-13), across blocks by carrying the store.
Equivalence with the loop is tested in float64 (tests/test_hspf_qobs.py).

Patterns followed: hydrodl2 ``BasePhysicsModel`` contract and the ``Hspf`` class of this
package (sigmoid outputs of the NN -> bounds; log-space mapping for wide ranges;
static parameter = last time step of the NN output; dynamic via ``dynamic_params``;
warm-up under ``torch.no_grad()``; ``trim_warmup``; ``nmul`` parallel components).

Forcing variables (``config['variables']``, order = x_phy last dim):
  role    accepted names                 unit in        needed
  qquick  Q_RAP_LH | Q_RAP_IH            mm/day         always
  qbase   Q_BAS_LH | Q_BAS_IH            mm/day         always
  prec    PREC                           mm/day         always (PQUAL wet deposition
                                                        term; ADCN not used -> no effect)
  nload   NLOAD                          kg-N/ha/day    mode M3
Outputs: no3_conc (mg-N/L), no3_load (kg-N/ha/day), no3_surface, no3_interflow,
no3_groundwater (kg-N/ha/day), no3_sqo (kg-N/ha), streamflow, quickflow, baseflow (mm/day).
"""

import warnings
from typing import Any, Optional

import torch

from hydrodl2.core.calc import change_param_range, trim_warmup
from hydrodl2.models.base import BasePhysicsModel

# Absolute imports (hydrodl2/dMG may load model files standalone).
from dhspf.models.hspf.pqual import (MGL_TO_LB_PER_ACIN, PqualFlags, PqualState,
                                     pqual_step)

MM_PER_IN = 25.4
LBAC_PER_KGHA = 0.892179            # kg/ha -> lb/ac (same constant as hspf.py)

FORCING_SPEC = {
    'Q_RAP_LH': 'qquick', 'Q_RAP_IH': 'qquick',
    'Q_BAS_LH': 'qbase', 'Q_BAS_IH': 'qbase',
    'PREC': 'prec', 'NLOAD': 'nload',
}

# Same PQUAL bounds as hspf.py (PQUAL_BOUNDS, provisional: the manual gives no Max),
# plus FQS (dHSPF parameter). REMQOP is the dHSPF reparameterisation of SQOLIM
# (SQOLIM = ACQOP/REMQOP, keeps eq. 5 stable).
QOBS_BOUNDS = {
    'ACQOP': [1.0e-4, 1.0],     # lb/ac/day   PROVISIONAL
    'REMQOP': [1.0e-3, 1.0],    # 1/day       dHSPF reparam. of SQOLIM
    'WSQOP': [0.01, 10.0],      # in/hr       PROVISIONAL max
    'NLOADF': [0.0, 1.0],       # -           dHSPF
    'IOQC': [1.0e-3, 50.0],     # mg/L        PROVISIONAL
    'AOQC': [1.0e-3, 50.0],     # mg/L        PROVISIONAL
    'FQS': [0.0, 1.0],          # -           dHSPF: surface share of the quick flow
}
QOBS_LOG_SCALE = {'ACQOP', 'REMQOP', 'WSQOP', 'IOQC', 'AOQC'}
MODE_PARAMS = {
    'M3': ['ACQOP', 'REMQOP', 'WSQOP', 'NLOADF', 'IOQC', 'AOQC', 'FQS'],
    'M1': ['IOQC', 'AOQC'],
}


class HspfQobs(BasePhysicsModel):
    """PQUAL (NO3-N) on observed quick/base flow; no hydrology, no routing."""

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.name = 'HSPF PQUAL on observed flow'
        self.config = config
        self.initialize = False
        self.warmup = 0
        self.warmup_states = True
        self.dynamic_params = []
        self.dy_drop = 0.0
        self.variables = ['Q_RAP_LH', 'Q_BAS_LH', 'PREC', 'NLOAD']
        self.nmul = 1
        self.cache_states = False
        self.device = device
        self.delt = 1440.0          # minutes; daily step
        self.mode = 'M3'
        self.states, self._state_cache = None, None
        self.sqo0 = 0.0             # initial surface store, lb/ac
        self.conc_no_flow = float('nan')  # concentration reported where Q_total = 0
        self.vectorized = False     # True: vectorised-in-time PQUAL (same equations)
        self.scan_block = 32        # days per block of the vectorised recurrence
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
            self.nmul = config.get('nmul', self.nmul)
            self.cache_states = config.get('cache_states', False)
            hcfg = config.get('hspf_qobs', {}) or {}
            self.mode = hcfg.get('mode', self.mode)
            self.conc_no_flow = float(hcfg.get('conc_no_flow', self.conc_no_flow))
            self.vectorized = bool(hcfg.get('vectorized', self.vectorized))
            self.scan_block = int(hcfg.get('scan_block', self.scan_block))
        if self.scan_block < 1:
            raise ValueError('HspfQobs: scan_block must be >= 1')
        if self.mode not in MODE_PARAMS:
            raise ValueError(f"HspfQobs: mode must be one of {sorted(MODE_PARAMS)}")
        self.pqflags = (PqualFlags(QSOFG=1, QIFWFG=1, QAGWFG=1) if self.mode == 'M3'
                        else PqualFlags(QSOFG=0, QIFWFG=1, QAGWFG=1))

        self._roles = {}
        for i, v in enumerate(self.variables):
            if v in FORCING_SPEC:
                role = FORCING_SPEC[v]
                if role in self._roles:
                    raise ValueError(f'HspfQobs: two forcing variables for role {role!r}')
                self._roles[role] = i
        need = ['qquick', 'qbase', 'prec'] + (['nload'] if self.mode == 'M3' else [])
        missing = [r for r in need if r not in self._roles]
        if missing:
            raise ValueError(f'HspfQobs: missing forcing variables for roles {missing} '
                             f'(names: {FORCING_SPEC})')

        self.parameter_bounds = {k: list(QOBS_BOUNDS[k]) for k in MODE_PARAMS[self.mode]}
        for k, v in hcfg.get('parameter_bounds', {}).items():
            if k not in self.parameter_bounds:
                raise ValueError(f'HspfQobs: unknown parameter in parameter_bounds: {k}')
            self.parameter_bounds[k] = list(v)
        self.fixed_params = {}
        for k, v in hcfg.get('fixed_params', {}).items():
            if k not in QOBS_BOUNDS:
                raise ValueError(f'HspfQobs: unknown parameter in fixed_params: {k}')
            self.fixed_params[k] = float(v)
            self.parameter_bounds.pop(k, None)
        bad = [k for k in self.dynamic_params if k not in self.parameter_bounds]
        if bad:
            raise ValueError(f'HspfQobs: dynamic_params not learnable here: {bad}')
        self.log_scale = set(QOBS_LOG_SCALE)
        self.routing_parameter_bounds = {}
        self.state_names = ['PQ_' + f for f in PqualState._fields]
        self.flux_names = ['no3_conc', 'no3_load', 'no3_surface', 'no3_interflow',
                           'no3_groundwater', 'no3_sqo', 'streamflow', 'quickflow',
                           'baseflow']
        prov = {'ACQOP', 'WSQOP', 'IOQC', 'AOQC'} & set(self.parameter_bounds)
        if prov:
            warnings.warn(f'HspfQobs: provisional parameter bounds in use: {sorted(prov)}')
        self._set_parameters()

    # ------------------------------------------------------------ params
    def _set_parameters(self) -> None:
        self.phy_param_names = self.parameter_bounds.keys()
        self.routing_param_names = []
        self.learnable_param_count = len(self.phy_param_names) * self.nmul

    def _unpack_parameters(self, parameters: torch.Tensor):
        n = len(self.parameter_bounds)
        return torch.sigmoid(parameters[:, :, : n * self.nmul]).view(
            parameters.shape[0], parameters.shape[1], n, self.nmul)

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

    def _init_states(self, ngrid: int) -> tuple[torch.Tensor, ...]:
        return (torch.full((ngrid, self.nmul), self.sqo0, dtype=torch.float32,
                           device=self.device),)

    # ------------------------------------------------------------ forward
    def forward(self, x_dict: dict[str, torch.Tensor], parameters: torch.Tensor):
        x = x_dict['x_phy']
        ngrid = x.shape[1]
        phy_params = self._unpack_parameters(parameters)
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
                init_flag = self.initialize
                self.initialize = True
                states = self._PBM(x[:warmup], states, pw)
                self.initialize = init_flag
        pdict = self._descale_phy_parameters(phy_params[warmup:],
                                             dy_list=self.dynamic_params)
        fluxes, states = self._PBM(x[warmup:], states, pdict)
        fluxes = trim_warmup(fluxes, pred_cutoff, x.shape[0] - warmup)
        self._state_cache = tuple(s.detach() for s in states)
        if self.cache_states:
            self.states = self._state_cache
        return fluxes

    def _var(self, forcing, role, scale=1.0):
        return (forcing[:, :, self._roles[role]] * scale).unsqueeze(2).expand(
            -1, -1, self.nmul)

    def _PBM(self, forcing, states, pdict):
        nsteps = forcing.shape[0]
        qq = self._var(forcing, 'qquick', 1.0 / MM_PER_IN)       # in/day
        qb = self._var(forcing, 'qbase', 1.0 / MM_PER_IN)
        pm = self._var(forcing, 'prec', 1.0 / MM_PER_IN)
        nl = (self._var(forcing, 'nload', LBAC_PER_KGHA) if self.mode == 'M3'
              else None)                                           # lb/ac/day
        fixed = {k: torch.full_like(qq[0], v) for k, v in self.fixed_params.items()}
        if self.vectorized:
            soqo, ioqual, aoqual, sqo = self._pqual_vectorized(qq, qb, nl, states[0],
                                                               pdict, fixed)
            if self.initialize:
                return (sqo[-1],)
            return self._assemble(qq, qb, soqo, ioqual, aoqual, sqo), (sqo[-1],)
        qstate = PqualState(*states)
        out = {'SOQO': [], 'IOQUAL': [], 'AOQUAL': [], 'SQO': []}
        delt60 = self.delt / 60.0
        for t in range(nsteps):
            p_t = {k: v[t] for k, v in pdict.items()}
            p_t.update(fixed)
            if self.mode == 'M3':
                fqs = p_t['FQS']
                suro, ifwo = fqs * qq[t], (1.0 - fqs) * qq[t]
                p_t['SQOLIM'] = p_t['ACQOP'] / p_t['REMQOP']
                adfx = p_t['NLOADF'] * nl[t] * (self.delt / 1440.0)
            else:
                suro, ifwo, adfx = torch.zeros_like(qq[t]), qq[t], None
            qstate, fx = pqual_step(qstate, suro, ifwo, qb[t], pm[t], p_t, delt60,
                                    True, self.pqflags, adfx)
            for k in out:
                out[k].append(fx[k])
        if self.initialize:
            return tuple(qstate)
        st = {k: torch.stack(v, 0) for k, v in out.items()}
        return (self._assemble(qq, qb, st['SOQO'], st['IOQUAL'], st['AOQUAL'], st['SQO']),
                tuple(qstate))

    def _assemble(self, qq, qb, soqo, ioqual, aoqual, sqo):
        """Outlet fluxes from per-pathway loads [t, grid, nmul] (lb/ac/interval)."""
        def avg(v):  # mean over nmul -> [t, grid, 1]
            return v.mean(-1, keepdim=True)

        cf = 1.0 / LBAC_PER_KGHA * (1440.0 / self.delt)   # lb/ac/interval -> kg/ha/day
        s, i, g = avg(soqo), avg(ioqual), avg(aoqual)
        load_lb = s + i + g                                 # lb/ac/day
        qtot_in = (qq + qb)[:, :, :1]                       # same over nmul
        pos = qtot_in > 0.0
        denom = torch.where(pos, qtot_in, torch.ones_like(qtot_in)) * MGL_TO_LB_PER_ACIN
        conc = torch.where(pos, load_lb / denom, torch.full_like(load_lb, self.conc_no_flow))
        fluxes = {
            'no3_conc': conc,
            'no3_load': load_lb * cf,
            'no3_surface': s * cf, 'no3_interflow': i * cf, 'no3_groundwater': g * cf,
            'no3_sqo': avg(sqo) / LBAC_PER_KGHA,
            'streamflow': qtot_in * MM_PER_IN, 'quickflow': qq[:, :, :1] * MM_PER_IN,
            'baseflow': qb[:, :, :1] * MM_PER_IN,
        }
        return fluxes

    # ------------------------------------------------- vectorised in time
    def _pqual_vectorized(self, qq, qb, nl, sqo0, pdict, fixed):
        """Same equations as the loop over ``pqual_step`` (QSOFG = 1, daily step, ADCN
        unused), computed for all days at once. Returns SOQO, IOQUAL, AOQUAL, SQO
        [t, grid, nmul] in lb/ac/interval (SQO in lb/ac, after washoff)."""
        nsteps = qq.shape[0]

        def par(k):
            v = fixed[k] if k in fixed else pdict[k]
            return v.expand(nsteps, -1, -1) if v.dim() == 2 else v

        z = torch.zeros_like(qq)
        if self.mode == 'M3':
            fqs = par('FQS')
            suro, ifwo = fqs * qq, (1.0 - fqs) * qq
            acqop = par('ACQOP')
            sqolim = acqop / par('REMQOP')
            remqop = torch.clamp(acqop / sqolim, max=1.0)              # pqual.py, eq. 6
            intot = par('NLOADF') * nl * (self.delt / 1440.0)          # ADFX (eq. 3)
            x = suro * (2.30 / par('WSQOP'))                           # eq. 7, eq. 4
            wash = (suro > 0.0) & (x >= 1.0e-5)
            e = torch.where(wash, torch.exp(-torch.where(wash, x, z)), torch.ones_like(x))
            a = (1.0 - remqop) * e
            b = (acqop + intot) * e
            sqo = self._affine_scan(a, b, sqo0)
            sqo_prev = torch.cat([sqo0.unsqueeze(0).to(sqo.dtype), sqo[:-1]], 0)
            soqo = (acqop + sqo_prev * (1.0 - remqop) + intot) * (1.0 - e)
        else:
            ifwo, sqo, soqo = qq, z, z
        ioqual = torch.where(ifwo > 0.0, par('IOQC') * MGL_TO_LB_PER_ACIN * ifwo, z)
        aoqual = torch.where(qb > 0.0, par('AOQC') * MGL_TO_LB_PER_ACIN * qb, z)
        return soqo, ioqual, aoqual, sqo

    def _affine_scan(self, a, b, s0):
        """s_t = a_t * s_{t-1} + b_t for all t (a, b [t, ...]; s0 [...]); a in [0, 1].
        Blocks of L steps: s = M @ b + exp(c) * s_in, with c = cumsum(log a) and
        M[t, k] = exp(c_t - c_k) for k <= t (else 0)."""
        nsteps, L = a.shape[0], self.scan_block
        la = torch.log(torch.clamp(a, min=1.0e-13))
        out, s_in = [], s0.to(a.dtype)
        for t0 in range(0, nsteps, L):
            c = torch.cumsum(la[t0:t0 + L], 0)                         # [l, ...]
            l = c.shape[0]
            d = c.unsqueeze(1) - c.unsqueeze(0)                        # [l, l, ...]
            low = torch.tril(torch.ones(l, l, dtype=torch.bool, device=a.device))
            low = low.view(l, l, *([1] * (c.dim() - 1)))
            m = torch.where(low, torch.exp(torch.where(low, d, torch.zeros_like(d))),
                            torch.zeros_like(d))
            s_blk = (m * b[t0:t0 + l].unsqueeze(0)).sum(1) + torch.exp(c) * s_in
            out.append(s_blk)
            s_in = s_blk[-1]
        return torch.cat(out, 0)
