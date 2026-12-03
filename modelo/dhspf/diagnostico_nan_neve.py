"""Diagnostico do gradiente nao finito: dHSPF com neve grau-dia, 500 bacias, CPU.

Mesmas entradas do desempenho.py. Lista parametros/bacias afetados, valores dos
parametros nessas bacias e roda o detector de anomalias do PyTorch.
"""
import traceback
import warnings

import torch

warnings.filterwarnings('ignore', message='Hspf: provisional')
from dhspf.models.hspf.hspf import Hspf  # noqa: E402

NSTEPS = 365


def forcantes(variaveis, device, NGRID):  # identico ao desempenho.py
    g = torch.Generator().manual_seed(0)
    t = torch.arange(NSTEPS, dtype=torch.float32)
    tmean = (8 - 14 * torch.cos(2 * torch.pi * t / 365)).unsqueeze(1) + torch.randn(NSTEPS, NGRID, generator=g) * 3
    prcp = torch.rand(NSTEPS, NGRID, generator=g) * 20 * (torch.rand(NSTEPS, NGRID, generator=g) < 0.35)
    pet = torch.clamp(0.25 * (tmean + 5), min=0.0)
    cols = {'prcp': prcp, 'pet': pet, 'tmean': tmean}
    return torch.stack([cols[v] for v in variaveis], -1).to(device)


def config_hspf(neve, nmul):  # identico ao desempenho.py
    cfg = {'warmup': 0, 'warmup_states': True, 'dy_drop': 0.0, 'dynamic_params': {'Hspf': []},
           'routing': True, 'nearzero': 1e-5, 'nmul': nmul, 'cache_states': False,
           'variables': ['prcp', 'pet'] + (['tmean'] if neve else [])}
    if neve:
        cfg['hspf'] = {'snow': {'SNOPFG': 1}}
    return cfg

NGRID = 500
dev = torch.device('cpu')
m = Hspf(config_hspf(True, 1), device=dev)
x = {'x_phy': forcantes(m.variables, dev, NGRID)}
g = torch.Generator().manual_seed(1)
raw = torch.randn(NSTEPS, NGRID, m.learnable_param_count, generator=g)


def rodar():
    p = raw.clone().requires_grad_(True)
    out = m(x, p)
    out['streamflow'].mean().backward()
    return p, out


p, out = rodar()
bad = ~torch.isfinite(p.grad)
print('nao finitos:', int(bad.sum()), '| NaN:', int(torch.isnan(p.grad).sum()),
      '| inf:', int(torch.isinf(p.grad).sum()), '| total:', p.grad.numel())
names = list(m.parameter_bounds)
nb = sorted({b for _, b, _ in bad.nonzero().tolist()})
print('bacias afetadas:', nb[:30], '(total', len(nb), ')')
afet = sorted({names[c] if c < len(names) else 'roteamento' for _, _, c in bad.nonzero().tolist()})
print('parametros com grad nao finito:', afet)
phy, _ = m._unpack_parameters(raw)
pd = m._descale_phy_parameters(phy, [])
for b in nb[:5]:
    print(f'\nbacia {b}: ' + ', '.join(f'{k}={float(v[-1, b, 0]):.4g}' for k, v in pd.items()))
for k in ('SWE', 'snowmelt_yield', 'streamflow'):
    v = out[k][:, nb[:5], 0] if nb else out[k]
    print(f'{k} nas bacias afetadas: min {float(v.min()):.4g} max {float(v.max()):.4g}')

print('\n--- detector de anomalias ---', flush=True)
torch.autograd.set_detect_anomaly(True)
try:
    rodar()
    print('detector nao disparou')
except Exception:
    traceback.print_exc()
