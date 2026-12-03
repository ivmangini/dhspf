"""Shared synthetic inputs for dHSPF tests (English units, in/interval)."""
import numpy as np
import torch

BASE_PARAMS = dict(
    LZSN=6.0, INFILT=0.01, KVARY=0.0, AGWRC=0.97, LSUR=400.0, SLSUR=0.01,
    INFEXP=2.0, INFILD=1.5, DEEPFR=0.1, BASETP=0.03, AGWETP=0.03, CEPSC=0.1,
    UZSN=0.8, NSUR=0.2, INTFW=2.0, IRC=0.6, LZETP=0.5,
)
INIT = dict(CEPS=0.0, SURS=0.0, UZS=0.5, IFWS=0.0, LZS=5.0, AGWS=0.5, GWVS=0.0)
STATES = ('CEPS', 'SURS', 'UZS', 'IFWS', 'LZS', 'AGWS', 'GWVS')


def daily_forcing(ndays, seed=0):
    rng = np.random.default_rng(seed)
    wet = rng.random(ndays) < 0.35
    p = np.where(wet, rng.gamma(0.7, 0.5, ndays), 0.0)
    p[rng.integers(0, ndays, 3)] = rng.uniform(2, 5, 3)
    pet = 0.12 + 0.08 * np.sin(2 * np.pi * (np.arange(ndays) - 100) / 365)
    return p, pet


def hourly_from_daily(p, pet):
    w = np.zeros(24); w[10:16] = 1 / 6
    pw = np.clip(np.sin(np.pi * (np.arange(24) - 6) / 12), 0, None); pw /= pw.sum()
    dayfg = np.zeros(len(p) * 24, bool); dayfg[::24] = True
    return (p[:, None] * w).ravel(), (pet[:, None] * pw).ravel(), dayfg


def random_params(n, seed=0, kvary=False):
    rng = np.random.default_rng(seed); u = rng.uniform
    return [dict(LZSN=u(2, 15), INFILT=u(0.005, 0.3), KVARY=u(0.5, 3) if kvary else 0.0,
                 AGWRC=u(0.9, 0.995), LSUR=u(100, 600), SLSUR=u(0.001, 0.2),
                 INFEXP=u(1, 3), INFILD=u(1, 2), DEEPFR=u(0, 0.3), BASETP=u(0, 0.1),
                 AGWETP=u(0, 0.1), CEPSC=u(0, 0.3), UZSN=u(0.1, 2.0), NSUR=u(0.05, 0.4),
                 INTFW=u(0.5, 5), IRC=u(0.3, 0.85), LZETP=u(0.1, 0.95)) for _ in range(n)]


def to_tensor_params(plist, dtype=torch.float64):
    return {k: torch.tensor([[q[k]] for q in plist], dtype=dtype) for k in plist[0]}


def expand_series(a, ngrid, dtype=torch.float64):
    return torch.tensor(a, dtype=dtype)[:, None, None].expand(-1, ngrid, 1).clone()
