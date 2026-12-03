"""Run HSP2's original ``_pqual_`` (PQUAL.py) as the numerical reference.

Same technique as hsp2_pwater_ref.py: the file is read from ``HSP2_SRC``,
``numba.njit`` is replaced by the identity and the ``utilities`` import by
stubs; ``_pqual_`` runs unmodified as plain Python/NumPy. One constituent,
QSDFG = 0, lateral inflow arrays = 0 with *LIFAC = 0 (HSP2 defaults),
VIQCFG = VAQCFG = 3 (IOQC/AOQC in mg/L, qty = lb).
"""
import os
import types

import numpy as np

_STUB = """
def initm(*a, **k): raise NotImplementedError
def make_numba_dict(*a, **k): raise NotImplementedError
def hourflag(*a, **k): raise NotImplementedError
def initmdiv(*a, **k): raise NotImplementedError
"""


def load_hsp2_pqual(hsp2_src=None):
    hsp2_src = hsp2_src or os.environ.get('HSP2_SRC')
    if not hsp2_src:
        raise RuntimeError('Set HSP2_SRC to HSPsquared/src')
    path = os.path.join(hsp2_src, 'hsp2', 'hsp2', 'PQUAL.py')
    with open(path, encoding='utf-8') as f:
        code = f.read()
    code = code.replace('from numba import njit', 'njit = lambda *a, **k: (lambda f: f)')
    code = code.replace('from hsp2.hsp2.utilities import initm, make_numba_dict, hourflag, initmdiv',
                        _STUB)
    mod = types.ModuleType('hsp2_pqual_ref')
    exec(compile(code, path, 'exec'), mod.__dict__)
    return mod


def run_pqual_reference(mod, suro, ifwo, agwo, prec, p, qsofg=1, qifwfg=1, qagwfg=1,
                        sqo0=0.0, delt=1440.0, adfx=None, adcn=None, dayfg=None):
    n = len(suro)
    z = np.zeros(n)
    full = lambda v: np.full(n, float(v))
    ui = {'errlen': float(len(mod.ERRMSGS)), 'simlen': float(n), 'delt60': delt / 60.0,
          'nquals': 1.0, 'SDLFAC': 0.0, 'SLIFAC': 0.0, 'ILIFAC': 0.0, 'ALIFAC': 0.0,
          'QSDFG1': 0.0, 'QSOFG1': float(qsofg), 'QIFWFG1': float(qifwfg),
          'QAGWFG1': float(qagwfg), 'SQO1': float(sqo0), 'WSQOP1': float(p['WSQOP']),
          'pqadfgf1': 0.0 if adfx is None else 1.0, 'pqadfgc1': 0.0 if adcn is None else 1.0,
          'VIQCFG1': 3.0, 'VAQCFG1': 3.0}
    pero = np.asarray(suro) + np.asarray(ifwo) + np.asarray(agwo)
    ts = {'SURO': np.asarray(suro, float), 'IFWO': np.asarray(ifwo, float),
          'AGWO': np.asarray(agwo, float), 'PERO': pero, 'WSSD': z.copy(), 'SCRSD': z.copy(),
          'PREC': np.asarray(prec, float),
          'DAYFG': np.ones(n) if dayfg is None else np.asarray(dayfg, float),
          'SLIQSP': z.copy(), 'ILIQC': z.copy(), 'ALIQC': z.copy(),
          'POTFW1': z.copy(), 'POTFS1': z.copy(), 'ACQOP1': full(p['ACQOP']),
          'SQOLIM1': full(p['SQOLIM']), 'REMQOP1': full(p['ACQOP'] / p['SQOLIM']),
          'IOQCP1': full(p['IOQC']), 'AOQCP1': full(p['AOQC']),
          'PQADFX1': z.copy() if adfx is None else np.asarray(adfx, float),
          'PQADCN1': z.copy() if adcn is None else np.asarray(adcn, float)}
    err = mod._pqual_(ui, ts)
    return ts, err
