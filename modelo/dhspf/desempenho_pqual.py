"""Teste de desempenho (secao 6, item 4) do modelo completo: dHSPF com PQUAL (NO3) e IMPLND.

Mesmo procedimento do desempenho.py (forward + backward por lote, float32, parametros
aleatorios, 365 dias, forcantes sinteticas). A perda inclui vazao e log da concentracao
de NO3 nos dias com vazao, como no treino. dHBV 1.0 do hydrodl2 como referencia.
"""
import platform
import time
import traceback
import warnings

import torch

warnings.filterwarnings('ignore', message='Hspf: provisional')
from dhspf.models.hspf.hspf import Hspf  # noqa: E402
from hydrodl2.models.hbv.hbv import Hbv  # noqa: E402

NSTEPS, REPET = 365, 2
LOTES = (100, 1000)


def forcantes(variaveis, device, ngrid):
    g = torch.Generator().manual_seed(0)
    t = torch.arange(NSTEPS, dtype=torch.float32)
    tmean = (8 - 14 * torch.cos(2 * torch.pi * t / 365)).unsqueeze(1) + torch.randn(NSTEPS, ngrid, generator=g) * 3
    prcp = torch.rand(NSTEPS, ngrid, generator=g) * 20 * (torch.rand(NSTEPS, ngrid, generator=g) < 0.35)
    pet = torch.clamp(0.25 * (tmean + 5), min=0.0)
    nload = torch.rand(NSTEPS, ngrid, generator=g) * 0.3          # kg/ha/dia
    cols = {'prcp': prcp, 'pet': pet, 'tmean': tmean, 'NLOAD': nload}
    return torch.stack([cols[v] for v in variaveis], -1).to(device)


def config_hspf(neve=False, pqual=False, imp=False):
    hcfg = {}
    if neve:
        hcfg['snow'] = {'SNOPFG': 1}
    if pqual:
        hcfg['pqual'] = {'QSOFG': 1, 'QIFWFG': 1, 'QAGWFG': 1}
    if imp:
        hcfg['impervious'] = {'RTOPFG': 0}
    return {'warmup': 0, 'warmup_states': True, 'dy_drop': 0.0, 'dynamic_params': {'Hspf': []},
            'routing': True, 'nearzero': 1e-5, 'nmul': 1, 'cache_states': False,
            'variables': ['prcp', 'pet'] + (['tmean'] if neve else []) + (['NLOAD'] if pqual else []),
            'hspf': hcfg}


def config_hbv():
    return {'warmup': 0, 'warmup_states': True, 'dy_drop': 0.0, 'dynamic_params': {'Hbv': []},
            'routing': True, 'nearzero': 1e-5, 'nmul': 1, 'cache_states': False,
            'variables': ['prcp', 'tmean', 'pet']}


def medir(nome, model, device, ngrid, imp):
    x = {'x_phy': forcantes(model.variables, device, ngrid)}
    if imp:
        x['frac_imp'] = torch.full((ngrid,), 0.1, device=device)
    g = torch.Generator().manual_seed(1)
    raw = torch.randn(NSTEPS, ngrid, model.learnable_param_count, generator=g).to(device)
    tempos = []
    for i in range(REPET + 1):          # a 1a rodada e aquecimento (nao conta)
        p = raw.clone().requires_grad_(True)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x, p)
        loss = out['streamflow'].mean()
        if 'no3_conc' in out:
            c = out['no3_conc']
            ok = torch.isfinite(c)
            loss = loss + torch.where(ok, torch.log(torch.where(ok, c, torch.ones_like(c)) + 0.01),
                                      torch.zeros_like(c)).mean()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss.backward()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i > 0:
            tempos.append((t1 - t0, t2 - t1))
    fw = sum(a for a, _ in tempos) / len(tempos)
    bw = sum(b for _, b in tempos) / len(tempos)
    finito = bool(torch.isfinite(p.grad).all())
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == 'cuda' else float('nan')
    print(f'{ngrid:5d} bacias  {nome:34s} {device.type:5s} forward {fw:7.2f} s  backward {bw:7.2f} s  '
          f'total {fw + bw:7.2f} s  grad finito {finito}  mem GPU {mem:8.1f} MiB', flush=True)


print('torch', torch.__version__, '| CPU', platform.processor(), '| threads', torch.get_num_threads())
devices = [torch.device('cpu')]
if torch.cuda.is_available():
    devices.append(torch.device('cuda'))
    print('GPU', torch.cuda.get_device_name(0))
print(f'lotes: {LOTES} bacias x {NSTEPS} dias, float32, media de {REPET} repeticoes\n')

casos = [
    ('dHBV 1.0 (hydrodl2)', lambda d: Hbv(config_hbv(), device=d), False),
    ('dHSPF sem neve', lambda d: Hspf(config_hspf(), device=d), False),
    ('dHSPF + PQUAL', lambda d: Hspf(config_hspf(pqual=True), device=d), False),
    ('dHSPF + IMPLND + PQUAL', lambda d: Hspf(config_hspf(pqual=True, imp=True), device=d), True),
    ('dHSPF neve + IMPLND + PQUAL', lambda d: Hspf(config_hspf(True, True, True), device=d), True),
]
for ngrid in LOTES:
    for d in devices:
        for nome, fabrica, imp in casos:
            try:
                if d.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                medir(nome, fabrica(d), d, ngrid, imp)
            except Exception:
                print(f'{ngrid:5d} bacias  {nome:34s} {d.type:5s} ERRO:')
                traceback.print_exc()
    print()
