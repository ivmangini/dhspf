"""Run HSP2's original ``_iwater_`` as the numerical reference.

Same technique as hsp2_pwater_ref.py: ``HSPsquared/src/hsp2/hsp2/IWATER.py``
is read from disk (env var ``HSP2_SRC``), ``numba.njit`` is replaced by the
identity and the ``utilities`` imports by stubs, so the unmodified body of
``_iwater_`` runs as plain Python/NumPy.
"""

import os
import types

import numpy as np

_STUB_UTIL = """
def initm(*a, **k): raise NotImplementedError
def hourflag(*a, **k): raise NotImplementedError
def hoursval(*a, **k): raise NotImplementedError
def make_numba_dict(*a, **k): raise NotImplementedError
"""


def load_hsp2_iwater(hsp2_src=None):
    hsp2_src = hsp2_src or os.environ.get('HSP2_SRC')
    if not hsp2_src:
        raise RuntimeError('Set HSP2_SRC to HSPsquared/src')
    path = os.path.join(hsp2_src, 'hsp2', 'hsp2', 'IWATER.py')
    with open(path, encoding='utf-8') as f:
        code = f.read()
    code = code.replace('from numba import njit',
                        'njit = lambda *a, **k: (lambda f: f)')
    code = code.replace(
        'from hsp2.hsp2.utilities import hourflag, hoursval, initm, '
        'make_numba_dict', _STUB_UTIL)
    mod = types.ModuleType('hsp2_iwater_ref')
    exec(compile(code, path, 'exec'), mod.__dict__)
    return mod


def run_iwater_reference(mod, prec, petinp, params, init, rtopfg=0,
                         delt=1440.0, snow=None, hrfg=None, hr1fg=None):
    """Run HSP2 ``_iwater_`` for one ILS in English units (uunits = 1).

    params: RETSC, NSUR, LSUR, SLSUR (+ PETMAX, PETMIN if snow);
    init: RETS, SURS; snow: dict AIRTMP, RAINF, SNOCOV, WYIELD.
    """
    steps = len(prec)
    ui = {'steps': float(steps), 'delt': float(delt), 'uunits': 1.0,
          'errlen': float(len(mod.ERRMSGS)),
          'CSNOFG': 0.0 if snow is None else 1.0, 'RTOPFG': float(rtopfg),
          'RTLIFG': 0.0, 'LSUR': float(params['LSUR']),
          'SLSUR': float(params['SLSUR']),
          'RETS': float(init['RETS']), 'SURS': float(init['SURS'])}
    ones = np.ones(steps)
    ts = {'PREC': np.asarray(prec, float), 'PETINP': np.asarray(petinp, float),
          'HRFG': ones.copy() if hrfg is None else np.asarray(hrfg, float),
          'HR1FG': ones.copy() if hr1fg is None else np.asarray(hr1fg, float),
          'SURLI': np.zeros(steps),
          'RETSC': np.full(steps, float(params['RETSC'])),
          'NSUR': np.full(steps, float(params['NSUR'])),
          'PETMAX': np.full(steps, float(params.get('PETMAX', np.nan))),
          'PETMIN': np.full(steps, float(params.get('PETMIN', np.nan)))}
    for name in ('AIRTMP', 'RAINF', 'SNOCOV', 'WYIELD'):
        ts[name] = (np.full(steps, np.nan) if snow is None
                    else np.asarray(snow[name], float))
    errors = mod._iwater_(ui, ts)
    return ts, errors
