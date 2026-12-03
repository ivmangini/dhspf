"""Run HSP2's original ``_pwater_`` as the numerical reference.

The original file ``HSPsquared/src/hsp2/hsp2/PWATER.py`` is loaded from disk
(path from env var ``HSP2_SRC`` or argument). Its imports of ``numba`` and
``hsp2.hsp2.utilities`` are replaced by stubs so that the *unmodified*
function bodies of ``_pwater_`` and ``proute`` run as plain Python/NumPy
(``@njit`` becomes the identity). The algorithm is therefore exactly HSP2's;
only the JIT compilation is skipped.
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


def load_hsp2_pwater(hsp2_src=None):
    hsp2_src = hsp2_src or os.environ.get('HSP2_SRC')
    if not hsp2_src:
        raise RuntimeError('Set HSP2_SRC to HSPsquared/src')
    path = os.path.join(hsp2_src, 'hsp2', 'hsp2', 'PWATER.py')
    with open(path, encoding='utf-8') as f:
        code = f.read()
    code = code.replace('from numba import njit',
                        'njit = lambda *a, **k: (lambda f: f)')
    code = code.replace(
        'from hsp2.hsp2.utilities import initm, hourflag, hoursval, '
        'make_numba_dict', _STUB_UTIL)
    mod = types.ModuleType('hsp2_pwater_ref')
    exec(compile(code, path, 'exec'), mod.__dict__)
    return mod


def run_reference(mod, prec, petinp, params, init, flags, delt=1440.0,
                  dayfg=None, snow=None, hrfg=None, icefg=0):
    """Run HSP2 ``_pwater_`` for one PLS in English units (uunits = 1).

    prec, petinp : in/interval arrays; params : dict of scalars (INFILT in/hr);
    init : dict of initial storages; flags : dict of PWAT-PARM1 flags.
    """
    steps = len(prec)
    if dayfg is None:
        dayfg = np.ones(steps)
    ui = {
        'steps': float(steps), 'delt': float(delt), 'uunits': 1.0,
        'errlen': float(len(mod.ERRMSGS)),
        # CSNOFG present -> HSP2 reads the other flags from ui
        'CSNOFG': 0.0 if snow is None else 1.0, 'IFFCFG': 1.0,
        'ICEFG': float(icefg), 'FZG': params.get('FZG', 1.0),
        'FZGL': params.get('FZGL', 0.1),
        'IFRDFG': float(flags.get('IFRDFG', 0)),
        'RTOPFG': float(flags.get('RTOPFG', 0)),
        'UZFG': float(flags.get('UZFG', 0)),
        'VLEFG': float(flags.get('VLEFG', 0)),
        'AGWETP': params['AGWETP'], 'BASETP': params['BASETP'],
        'INFEXP': params['INFEXP'], 'INFILD': params['INFILD'],
        'LSUR': params['LSUR'], 'SLSUR': params['SLSUR'], 'FOREST': params.get('FOREST', 0.0),
        'CEPS': init['CEPS'], 'SURS': init['SURS'], 'UZS': init['UZS'],
        'IFWS': init['IFWS'], 'LZS': init['LZS'], 'AGWS': init['AGWS'],
        'GWVS': init['GWVS'],
    }
    ts = {
        'PREC': np.asarray(prec, float), 'PETINP': np.asarray(petinp, float),
        'DAYFG': np.asarray(dayfg, float),
        'HRFG': np.ones(steps) if hrfg is None else np.asarray(hrfg, float),
    }
    for name in ('AGWLI', 'IFWLI', 'LGTMP', 'LZLI', 'SURLI', 'UZLI'):
        ts[name] = np.zeros(steps)
    for name in ('AIRTMP', 'PACKI', 'RAINF', 'SNOCOV', 'WYIELD'):
        ts[name] = (np.full(steps, np.nan) if snow is None
                    else np.asarray(snow[name], float))
    for name in ('PETMAX', 'PETMIN'):
        ts[name] = np.full(steps, float(params.get(name, np.nan)))
    for name in ('AGWRC', 'DEEPFR', 'INFILT', 'KVARY', 'LZSN', 'LZETP',
                 'CEPSC', 'INTFW', 'IRC', 'NSUR', 'UZSN'):
        ts[name] = np.full(steps, float(params[name]))
    errors = mod._pwater_(ui, ts)
    return ts, errors
