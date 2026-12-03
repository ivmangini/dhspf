"""Teste de desempenho (secao 6, item 4): tempo de forward + backward por lote.

Lotes de 100, 500 e 1000 bacias x NSTEPS dias, float32, parametros aleatorios (como na saida
de uma rede ainda nao treinada). Compara CPU x GPU, dHSPF (sem neve e com neve
grau-dia) e o dHBV 1.0 do hydrodl2 como referencia. Forcantes sinteticas.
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
LOTES = (100, 500, 1000)


def forcantes(variaveis, device, NGRID):
    g = torch.Generator().manual_seed(0)
    t = torch.arange(NSTEPS, dtype=torch.float32)
    tmean = (8 - 14 * torch.cos(2 * torch.pi * t / 365)).unsqueeze(1) + torch.randn(NSTEPS, NGRID, generator=g) * 3
    prcp = torch.rand(NSTEPS, NGRID, generator=g) * 20 * (torch.rand(NSTEPS, NGRID, generator=g) < 0.35)
    pet = torch.clamp(0.25 * (tmean + 5), min=0.0)
    cols = {'prcp': prcp, 'pet': pet, 'tmean': tmean}
    return torch.stack([cols[v] for v in variaveis], -1).to(device)


def config_hspf(neve, nmul):
    cfg = {'warmup': 0, 'warmup_states': True, 'dy_drop': 0.0, 'dynamic_params': {'Hspf': []},
           'routing': True, 'nearzero': 1e-5, 'nmul': nmul, 'cache_states': False,
           'variables': ['prcp', 'pet'] + (['tmean'] if neve else [])}
    if neve:
        cfg['hspf'] = {'snow': {'SNOPFG': 1}}
    return cfg


def config_hbv(nmul):
    return {'warmup': 0, 'warmup_states': True, 'dy_drop': 0.0, 'dynamic_params': {'Hbv': []},
            'routing': True, 'nearzero': 1e-5, 'nmul': nmul, 'cache_states': False,
            'variables': ['prcp', 'tmean', 'pet']}


def medir(nome, model, device, NGRID):
    x = {'x_phy': forcantes(model.variables, device, NGRID)}
    g = torch.Generator().manual_seed(1)
    raw = torch.randn(NSTEPS, NGRID, model.learnable_param_count, generator=g).to(device)
    tempos = []
    for i in range(REPET + 1):          # a 1a rodada e aquecimento (nao conta)
        p = raw.clone().requires_grad_(True)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x, p)
        loss = out['streamflow'].mean()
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
    print(f'{NGRID:5d} bacias  {nome:28s} {device.type:5s} forward {fw:7.2f} s  backward {bw:7.2f} s  '
          f'total {fw + bw:7.2f} s  grad finito {finito}  mem GPU {mem:8.1f} MiB', flush=True)


print('torch', torch.__version__, '| CPU', platform.processor(), '| threads', torch.get_num_threads())
devices = [torch.device('cpu')]
if torch.cuda.is_available():
    devices.append(torch.device('cuda'))
    print('GPU', torch.cuda.get_device_name(0))
print(f'lotes: {LOTES} bacias x {NSTEPS} dias, float32, media de {REPET} repeticoes')
print('versao otimizada: tabelas constantes em cache; Newton verifica convergencia a cada 4 iteracoes na GPU\n')

casos = [
    ('dHBV 1.0 (hydrodl2), nmul=1', lambda d: Hbv(config_hbv(1), device=d)),
    ('dHSPF sem neve, nmul=1', lambda d: Hspf(config_hspf(False, 1), device=d)),
    ('dHSPF neve grau-dia, nmul=1', lambda d: Hspf(config_hspf(True, 1), device=d)),
]
for ngrid in LOTES:
    for d in devices:
        for nome, fabrica in casos:
            try:
                if d.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                medir(nome, fabrica(d), d, ngrid)
            except Exception:
                print(f'{ngrid:5d} bacias  {nome:28s} {d.type:5s} ERRO:')
                traceback.print_exc()
    print()
