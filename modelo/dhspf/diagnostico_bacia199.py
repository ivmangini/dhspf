"""Diagnostico 2: bacia 199 isolada (entradas exatas do desempenho.py, 500 bacias).

1) roda o Hspf so com a bacia 199 e confere se o NaN se reproduz;
2) registra, a cada chamada do DIVISN, os extremos de IMIN, IMAX, MSUPY, do
   numerador e do denominador, e mostra os dias com valores enormes, minusculos
   ou nao finitos;
3) registra LZRAT, IBAR e RATIO por dia (via o proprio pwater_step).
Usa a versao de pwater.py que estiver na pasta (antes ou depois da correcao).
"""
import math
import warnings

import torch

warnings.filterwarnings('ignore', message='Hspf: provisional')
import dhspf.models.hspf.pwater as pw  # noqa: E402
from dhspf.models.hspf.hspf import Hspf  # noqa: E402

NSTEPS, NG, B = 365, 500, 199


def forcantes(variaveis, device, NGRID):  # identico ao desempenho.py
    g = torch.Generator().manual_seed(0)
    t = torch.arange(NSTEPS, dtype=torch.float32)
    tmean = (8 - 14 * torch.cos(2 * torch.pi * t / 365)).unsqueeze(1) + torch.randn(NSTEPS, NGRID, generator=g) * 3
    prcp = torch.rand(NSTEPS, NGRID, generator=g) * 20 * (torch.rand(NSTEPS, NGRID, generator=g) < 0.35)
    pet = torch.clamp(0.25 * (tmean + 5), min=0.0)
    cols = {'prcp': prcp, 'pet': pet, 'tmean': tmean}
    return torch.stack([cols[v] for v in variaveis], -1).to(device)


cfg = {'warmup': 0, 'warmup_states': True, 'dy_drop': 0.0, 'dynamic_params': {'Hspf': []},
       'routing': True, 'nearzero': 1e-5, 'nmul': 1, 'cache_states': False,
       'variables': ['prcp', 'pet', 'tmean'], 'hspf': {'snow': {'SNOPFG': 1}}}
m = Hspf(cfg, device=torch.device('cpu'))
x_all = forcantes(m.variables, 'cpu', NG)
g = torch.Generator().manual_seed(1)
raw_all = torch.randn(NSTEPS, NG, m.learnable_param_count, generator=g)
x = {'x_phy': x_all[:, B:B + 1, :].clone()}
raw = raw_all[:, B:B + 1, :].clone()

# --- registro do DIVISN -------------------------------------------------------
reg = []
orig_divisn = pw._divisn


def divisn_reg(imin, imax, msupy):
    out = orig_divisn(imin, imax, msupy)
    reg.append(tuple(float(v.detach().abs().max()) for v in (imin, imax, msupy, imax - imin, msupy - imin)))
    return out


pw._divisn = divisn_reg
lzr = []
orig_step = pw.pwater_step


def step_reg(state, *a, **k):
    p = a[2]
    lzr.append(float((state.LZS / p['LZSN']).detach().max()))
    return orig_step(state, *a, **k)


import dhspf.models.hspf.hspf as hs  # noqa: E402
hs.pwater_step = step_reg

p = raw.clone().requires_grad_(True)
out = m(x, p)
out['streamflow'].mean().backward()
print('bacia 199 isolada: grad nao finito =', int((~torch.isfinite(p.grad)).sum()), 'de', p.grad.numel())
print('LZRAT: min %.4g  max %.4g' % (min(lzr), max(lzr)))
print('\nDIVISN (2 chamadas por dia: linha I e linha II). Colunas: |IMIN| |IMAX| |MSUPY| |IMAX-IMIN| |MSUPY-IMIN|')
mx = [max(r[i] for r in reg) for i in range(5)]
print('maximos:', ['%.3g' % v for v in mx])
mn = [min(r[i] for r in reg) for i in range(5)]
print('minimos:', ['%.3g' % v for v in mn])
susp = [(i // 2, 'I' if i % 2 == 0 else 'II', r) for i, r in enumerate(reg)
        if any((not math.isfinite(v)) or v > 1e18 for v in r) or (0 < r[3] < 1e-20)]
print('chamadas suspeitas (nao finito, > 1e18, ou IMAX-IMIN < 1e-20):', len(susp))
for d, linha, r in susp[:15]:
    print(f'  dia {d:3d} linha {linha:2s}: ' + '  '.join('%.3g' % v for v in r))
