"""Run HSP2's original ``_snow_`` / ``_atemp_`` as numerical reference.

Same technique as hsp2_pwater_ref: the unmodified HSP2 source is executed
with ``@njit`` replaced by the identity and the I/O imports stubbed.
"""
import os
import types

import numpy as np


def _load(hsp2_src, fname, replacements):
    hsp2_src = hsp2_src or os.environ.get('HSP2_SRC')
    if not hsp2_src:
        raise RuntimeError('Set HSP2_SRC to HSPsquared/src')
    path = os.path.join(hsp2_src, 'hsp2', 'hsp2', fname)
    with open(path, encoding='utf-8') as f:
        code = f.read()
    code = code.replace('from numba import njit',
                        'njit = lambda *a, **k: (lambda f: f)')
    for old, new in replacements:
        code = code.replace(old, new)
    mod = types.ModuleType('hsp2_' + fname[:-3].lower() + '_ref')
    exec(compile(code, path, 'exec'), mod.__dict__)
    return mod


def load_hsp2_snow(hsp2_src=None):
    return _load(hsp2_src, 'SNOW.py', [
        ('from hsp2.hsp2.utilities import hourflag, monthval, hoursval, '
         'make_numba_dict, initm, SEASONS, SVP', 'SEASONS = SVP = None'),
        ('from hsp2.hsp2io.protocols import SupportsReadTS, Category',
         'SupportsReadTS = Category = object'),
    ])


def load_hsp2_atemp(hsp2_src=None):
    return _load(hsp2_src, 'ATEMP.py', [
        ('from hsp2.hsp2.utilities import hoursval, make_numba_dict, LAPSE',
         'LAPSE = None'),
        ('from hsp2.hsp2io.protocols import SupportsReadTS, Category',
         'SupportsReadTS = Category = object'),
    ])


def run_snow_reference(mod, svp, forc, params, init, flags, delt, hrfg, hr6ind,
                       seasons):
    """forc: dict AIRTMP, PREC, DTMPG, WINMOV, SOLRAD, CLOUD (English units)."""
    steps = len(forc['PREC'])
    ui = {
        'steps': float(steps), 'delt': float(delt), 'uunits': 1.0,
        'errlen': float(len(mod.ERRMSGS)),
        'cloudfg': float(flags.get('CLOUDFG', 0)),
        'ICEFG': float(flags.get('ICEFG', 0)),
        'SNOPFG': float(flags.get('SNOPFG', 0)),
        'MELEV': params['MELEV'], 'RDCSN': params['RDCSN'],
        'TSNOW': params['TSNOW'], 'TBASE': params.get('TBASE', 32.0),
        **{k: float(init[k]) for k in ('PACKF', 'PACKI', 'PACKW', 'PAKTMP',
                                        'RDENPF', 'DULL', 'COVINX', 'XLNMLT',
                                        'SKYCLR')},
    }
    ts = {k: np.asarray(v, float) for k, v in forc.items()}
    if 'CLOUD' not in ts:
        ts['CLOUD'] = np.full(steps, np.nan)
    for k in ('CCFACT', 'COVIND', 'MGMELT', 'MWATER', 'SHADE', 'SNOEVP',
              'SNOWCF'):
        ts[k] = np.full(steps, float(params[k]))
    ts['KMELT'] = np.full(steps, float(params.get('KMELT', 0.0)))
    ts['HRFG'] = np.asarray(hrfg, float)
    ts['HR6IND'] = np.asarray(hr6ind, float)
    ts['SEASONS'] = np.asarray(seasons, float)
    ts['SVP'] = np.asarray(svp, float)
    errors = mod._snow_(ui, ts)
    return ts, errors
