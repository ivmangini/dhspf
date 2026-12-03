# =============================================================================
# vo_17_tempo_pqual_vetorizado.py — Projeto dHSPF, frente vazão observada (2026-12-01)
# Mede o tempo (forward + backward) do HspfQobs com o laço diário original
# (hspf_qobs.vectorized = False) e com a versão vetorizada no tempo (True), em vários
# tamanhos de bloco (scan_block), na GPU se houver. Também confere, na mesma GPU, a
# diferença entre as duas versões (float32).
# Não usa dados reais: forçantes sintéticas com o mesmo formato do treino
# (730 dias = 365 de aquecimento + 365 de treino; 400 bacias por lote; nmul 4;
# IOQC e AOQC dinâmicos, como no A2).
# Não treina nada e não lê nem grava dados do projeto, só o relatório de saída.
#
# Uso (PC, env dmgb_cuda; ou no CENAPAD, env dhspf_cenapad):
#   python scripts/vo_17_tempo_pqual_vetorizado.py
#   python scripts/vo_17_tempo_pqual_vetorizado.py --bacias 400 --dias 730 --saida docs/logs
# =============================================================================
import argparse
import os
import time
from datetime import datetime

import numpy as np
import torch

from dhspf.models.hspf.hspf_qobs import HspfQobs

ap = argparse.ArgumentParser()
ap.add_argument('--bacias', type=int, default=400)
ap.add_argument('--dias', type=int, default=730)
ap.add_argument('--aquecimento', type=int, default=365)
ap.add_argument('--nmul', type=int, default=4)
ap.add_argument('--repeticoes', type=int, default=3)
ap.add_argument('--blocos', type=str, default='16,32,64,128')
ap.add_argument('--saida', type=str, default='docs/logs')
a = ap.parse_args()

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
VARS = ['Q_RAP_LH', 'Q_BAS_LH', 'PREC', 'NLOAD']
rng = np.random.default_rng(0)
nt, ng = a.dias, a.bacias
qb = 0.2 + rng.gamma(2.0, 0.3, (nt, ng))
qq = rng.gamma(0.6, 1.5, (nt, ng)) * (rng.random((nt, ng)) < 0.4)
prec = rng.gamma(0.5, 6.0, (nt, ng))
nload = np.full((nt, ng), 30.0 / 365.0)
x = torch.tensor(np.stack([qq, qb, prec, nload], -1), dtype=torch.float32, device=dev)


def modelo(vec, bloco=32):
    cfg = {'variables': VARS, 'warmup': a.aquecimento, 'nmul': a.nmul,
           'dynamic_params': {'HspfQobs': ['IOQC', 'AOQC']},
           'hspf_qobs': {'mode': 'M3', 'conc_no_flow': 0.0, 'vectorized': vec,
                         'scan_block': bloco}}
    return HspfQobs(cfg, device=dev)


def sync():
    if dev.type == 'cuda':
        torch.cuda.synchronize()


torch.manual_seed(0)
npar = modelo(False).learnable_param_count
raw0 = torch.randn(nt, ng, npar, device=dev)


def medir(vec, bloco=32):
    m = modelo(vec, bloco)
    tempos, saida = [], None
    for r in range(a.repeticoes + 1):            # 1ª rodada = aquecimento da GPU
        raw = raw0.clone().requires_grad_(True)
        sync(); t0 = time.perf_counter()
        out = m(dict(x_phy=x), raw)
        out['no3_conc'].mean().backward()
        sync(); dt = time.perf_counter() - t0
        if r > 0:
            tempos.append(dt)
        saida = out['no3_conc'].detach()
    return float(np.median(tempos)), saida


linhas = [f'vo_17 {datetime.now().isoformat(timespec="seconds")} dispositivo={dev} '
          f'{torch.cuda.get_device_name(0) if dev.type == "cuda" else ""} torch={torch.__version__}',
          f'{nt} dias ({a.aquecimento} de aquecimento) x {ng} bacias x nmul {a.nmul}; '
          f'IOQC/AOQC dinâmicos; mediana de {a.repeticoes} repetições (forward + backward)']
t_laco, c_laco = medir(False)
linhas.append(f'laço diário original:        {t_laco:8.3f} s')
for b in [int(v) for v in a.blocos.split(',')]:
    t, c = medir(True, b)
    dif = float((c - c_laco).abs().max())
    rel = float(((c - c_laco).abs() / c_laco.abs().clamp(min=1e-3)).max())
    linhas.append(f'vetorizado, bloco {b:4d}:      {t:8.3f} s  (x{t_laco / t:5.1f})  '
                  f'dif. máx. conc. {dif:.2e} mg/L (rel. {rel:.1e})')
texto = '\n'.join(linhas)
print(texto)
os.makedirs(a.saida, exist_ok=True)
arq = os.path.join(a.saida, f'vo_17_tempo_pqual_vetorizado_{datetime.now():%Y%m%d_%H%M%S}.txt')
with open(arq, 'w', encoding='utf-8') as f:
    f.write(texto + '\n')
print(f'relatório: {arq}')
