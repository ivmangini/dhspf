"""Calibracao por gradiente do dHSPF nas 12 bacias de teste, SEM rede neural.

Roda no ambiente dmgb_cuda (PYTHONPATH=src;.). Le bacias_teste.npz (gerado por
preparar_bacias_teste.py) e grava em HSPF\\modelo\\saidas\\calibracao_12\\.

Objetivo: (1) testar os gradientes do modelo completo com dados reais;
(2) verificar se a estrutura do HSPF reproduz a vazao com parametros ajustados;
(3) diagnosticar a ET (decisao do usuario, 2026-11-11: calibrar SEM fator de
PET; se o vies de volume persistir, ou so fechar com parametros extremos,
reavaliar o PET de entrada).

Versao 2 (2026-11-11): opcoes de linha de comando
  --modelo hspf|hbv   hbv = linha de base dHBV 1.0 do hydrodl2 (prcp, tmean, pet
                      = PREC, GATMP, PETINP da E2), mesma calibracao;
  --saida NOME        pasta em saidas/ (padrao calibracao_12_<modelo>_v2);
  --sclip S           valor inicial levado ao interior da faixa: posicao
                      escalada (0-1, log ou linear) limitada a [S, 1-S]
                      (padrao 0,05; v1 usava 1e-6 e travou parametros nos limites);
  --infilt0 V         INFILT inicial (pol/h; padrao 0,05; v1: 0,7 do manual).
  HBV: inicio no meio das faixas (saida bruta 0).
  Proximidade dos limites: medida na posicao escalada (sigmoide do bruto),
  ou seja, em escala log para os parametros em escala log.

Configuracao (escolhas do assistente):
  * Modelo: Hspf, SNOW balanco de energia + PWATER + HU gama (como na
    primeira_simulacao.py). PETINP = PEVAP do NLDAS-2 sem alteracao.
  * Parametros livres por bacia: todos os de Hspf.parameter_bounds (faixas do
    manual) + route_a, route_b. FOREST fica fixo no atributo (TOT_FOREST_2011).
    TSNOW nao recebe gradiente (particao chuva/neve exata; ver log etapa 1,
    achado 7) e fica no valor inicial.
  * Ponto de partida: exemplos do manual (mesmos da primeira simulacao).
  * Calibracao: 1980-10-01 a 2002-09-30. Validacao: 2003-10-01 a 2023-09-30.
    O ano 2002-10 a 2003-09 fica de fora (separa os periodos).
  * Cada iteracao: K janelas por bacia, cada uma com 1 ano de aquecimento
    (sem gradiente) + 2 anos com perda, comecando em 1 de outubro de anos
    sorteados. Perda = media, nas janelas, de soma((Qsim-Qobs)^2)/(n*var_b),
    var_b = variancia da vazao observada da bacia no periodo de calibracao
    (equivale a 1 - NSE). Dias sem vazao observada ficam fora da perda.
  * Adam, taxa 0,05 nos parametros brutos (antes da sigmoide); norma do
    gradiente limitada a 5. Ponto de controle a cada 10 iteracoes (retoma se
    o arquivo existir).
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dhspf.models.hspf.hspf import Hspf
from primeira_simulacao import PARAMS, metricas, raw_for

HSPF = Path(__file__).resolve().parents[2]
ENTRADA = HSPF / 'modelo' / 'saidas' / 'primeira_simulacao'
PASTA = None                      # definido em main() a partir de --saida
N_ITER = 120
K_JANELAS = 8
AQUEC = 365
TREINO = 731
LR = 0.05
SEMENTE = 0
CAL = ('1980-10-01', '2002-09-30')
VAL = ('2003-10-01', '2023-09-30')
FIXOS = ['FOREST']


class _Tee:
    """Escreve na tela e no log ao mesmo tempo."""
    def __init__(self, path):
        self.f = open(path, 'a', encoding='utf-8')
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.out.flush(); self.f.flush()


HBV_VARS = {'PREC': 'prcp', 'GATMP': 'tmean', 'PETINP': 'pet'}


def make_model(warmup, variaveis, modelo='hspf', inf_hours=None):
    cfg = {'warmup': warmup, 'warmup_states': True, 'dy_drop': 0.0,
           'dynamic_params': {'Hspf': [], 'Hbv': []}, 'variables': variaveis, 'routing': True,
           'nearzero': 1e-5, 'nmul': 1, 'cache_states': False,
           'hspf': {'snow': {'SNOPFG': 0}, 'inf_hours': inf_hours}}
    if modelo == 'hbv':
        from hydrodl2.models.hbv.hbv import Hbv
        return Hbv(cfg, device=torch.device('cpu'))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Hspf: provisional')
        return Hspf(cfg, device=torch.device('cpu'))


def raw_interior(model, name, value, sclip):
    """Como raw_for, mas com a posicao escalada limitada a [sclip, 1-sclip]."""
    lo, hi = model.parameter_bounds[name]
    value = np.asarray(value, dtype=np.float64)
    if name in getattr(model, 'log_scale', set()):
        s = (np.log(value) - math.log(lo)) / (math.log(hi) - math.log(lo))
    else:
        s = (value - lo) / (hi - lo)
    s = np.clip(s, sclip, 1 - sclip)
    return np.log(s / (1 - s))


def efetivos(model, theta):
    """Physical parameter values [bacia, nome] from raw theta [bacia, n]."""
    with torch.no_grad():
        phy, rout = model._unpack_parameters(theta.unsqueeze(0))
        eff = model._descale_phy_parameters(phy, [])
        out = {k: v[0, :, 0].numpy() for k, v in eff.items()}
        lo_hi = model.routing_parameter_bounds
        for i, k in enumerate(lo_hi):
            lo, hi = lo_hi[k]
            out[k] = (lo + torch.sigmoid(theta[:, -len(lo_hi) + i]) * (hi - lo)).numpy()
    return out


def main():
    global PASTA
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', choices=['hspf', 'hbv'], default='hspf')
    ap.add_argument('--saida', default=None)
    ap.add_argument('--sclip', type=float, default=0.05)
    ap.add_argument('--infilt0', type=float, default=0.05)
    args = ap.parse_args()
    PASTA = HSPF / 'modelo' / 'saidas' / (args.saida or f'calibracao_12_{args.modelo}_v2')
    torch.manual_seed(SEMENTE)
    rng = np.random.default_rng(SEMENTE)
    PASTA.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(PASTA / 'log_calibracao.txt')
    print(f'=== inicio {time.strftime("%Y-%m-%d %H:%M")} === {vars(args)}')
    d = np.load(ENTRADA / 'bacias_teste.npz', allow_pickle=False)
    attr = pd.read_csv(ENTRADA / 'bacias_teste.csv')
    X = torch.tensor(d['x']).permute(1, 0, 2).contiguous()          # [dia, bacia, var]
    variaveis = [str(v) for v in d['variaveis']]
    i_prec = variaveis.index('PREC')
    if args.modelo == 'hbv':
        X = X[:, :, [variaveis.index(k) for k in HBV_VARS]].contiguous()
        variaveis = list(HBV_VARS.values())
        i_prec = 0
    ids = [str(v) for v in d['ids']]
    datas = pd.to_datetime(d['datas'])
    Q = torch.tensor(d['q_obs'].T)                                    # [dia, bacia]
    nt, ng, _ = X.shape
    summer_all = torch.tensor(np.asarray((datas.month >= 4) & (datas.month <= 9)))
    melev = torch.tensor(attr['TOT_ELEV_MEAN'].to_numpy() * 3.2808, dtype=torch.float32)
    slsur = torch.tensor(np.clip(attr['TOT_BASIN_SLOPE'].to_numpy() / 100.0, 1e-6, 10.0),
                         dtype=torch.float32)

    model = make_model(AQUEC, variaveis, args.modelo)
    names = list(model.parameter_bounds)
    n_all = len(names) + len(model.routing_parameter_bounds)
    raw0 = np.zeros((ng, n_all))
    livre = torch.ones(n_all)
    vals = {}
    if args.modelo == 'hspf':
        vals = dict(PARAMS)
        vals['INFILT'] = args.infilt0
        vals['FOREST'] = np.clip(attr['TOT_FOREST_2011'].to_numpy() / 100.0, 0.0, 1.0)
        for i, k in enumerate(names):
            if k in FIXOS:
                raw0[:, i] = raw_for(model, k, np.broadcast_to(vals[k], (ng,)))
            else:
                raw0[:, i] = raw_interior(model, k, np.broadcast_to(vals[k], (ng,)), args.sclip)
        for k in FIXOS:
            livre[names.index(k)] = 0.0

    ck = PASTA / 'ponto_controle.pt'
    theta = torch.tensor(raw0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=LR)
    hist, it0 = [], 0
    if ck.exists():
        st = torch.load(ck)
        theta.data.copy_(st['theta']); opt.load_state_dict(st['opt'])
        hist, it0 = st['hist'], st['it']
        rng = np.random.default_rng(SEMENTE + it0)
        print(f'retomando da iteracao {it0}')

    # janelas possiveis: inicio em 1 de outubro, fim (aquec+treino) <= fim da calibracao
    i_cal_end = int(np.where(datas == pd.Timestamp(CAL[1]))[0][0])
    inicios = [int(i) for i in np.where((datas.month == 10) & (datas.day == 1))[0]
               if i + AQUEC + TREINO - 1 <= i_cal_end]
    cal = (datas >= CAL[0]) & (datas <= CAL[1])
    var_b = torch.tensor(np.nanvar(d['q_obs'][:, cal], axis=1), dtype=torch.float32)
    print(f'{len(inicios)} inicios possiveis; var obs por bacia:', np.round(var_b.numpy(), 2).tolist())
    W = AQUEC + TREINO

    for it in range(it0, N_ITER):
        t0 = time.perf_counter()
        st_idx = rng.choice(inicios, size=(ng, K_JANELAS))            # [bacia, K]
        cols = np.repeat(np.arange(ng), K_JANELAS)                     # grid -> bacia
        starts = st_idx.reshape(-1)
        tt = torch.tensor(starts)[None, :] + torch.arange(W)[:, None]  # [W, G]
        x = X[tt, torch.tensor(cols)[None, :]]                          # [W, G, var]
        q = Q[tt[AQUEC:], torch.tensor(cols)[None, :]]                  # [TREINO, G]
        summer = summer_all[starts[0]:starts[0] + W]   # 1 out: calendario igual (+-1 dia bissexto)
        p = theta[torch.tensor(cols)].unsqueeze(0).expand(W, -1, -1)
        xd = {'x_phy': x}
        if args.modelo == 'hspf':
            xd.update(summer=summer, basin_params={'MELEV': melev[cols], 'SLSUR': slsur[cols]})
        out = model(xd, p)
        sim = out['streamflow'][:, :, 0]
        m = torch.isfinite(q)
        err = torch.where(m, sim - torch.nan_to_num(q), torch.zeros_like(sim)) ** 2
        n = m.sum(0).clamp(min=1)
        loss_g = err.sum(0) / (n * var_b[cols])
        loss = loss_g.mean()
        opt.zero_grad()
        loss.backward()
        g = theta.grad
        nan_g = int((~torch.isfinite(g)).sum())
        g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0) * livre
        theta.grad = g
        gnorm = float(torch.nn.utils.clip_grad_norm_([theta], 5.0))
        opt.step()
        dt = time.perf_counter() - t0
        lb = loss_g.detach().reshape(ng, K_JANELAS).mean(1).numpy()
        hist.append(dict(it=it + 1, perda=float(loss.detach()), norma_grad=gnorm, grad_nao_finito=nan_g,
                         s=dt, **{f'perda_{i}': float(v) for i, v in enumerate(lb)}))
        print(f'it {it + 1:4d}  perda {loss.item():.3f}  (NSE ~ {1 - loss.item():.3f})  '
              f'|g| {gnorm:.2e}  nao-finitos {nan_g}  {dt:.1f} s', flush=True)
        if (it + 1) % 10 == 0 or it + 1 == N_ITER:
            torch.save({'theta': theta.detach().clone(), 'opt': opt.state_dict(),
                        'hist': hist, 'it': it + 1}, ck)
            pd.DataFrame(hist).to_csv(PASTA / 'historico_perda.csv', index=False)

    # ---------------- avaliacao: serie completa, sem gradiente ----------------
    print('avaliando serie completa...')
    WARM = 274                                   # 1980-01-01 .. 1980-09-30
    mfull = make_model(WARM, variaveis, args.modelo)
    with torch.no_grad():
        res = {}
        for nome, th in (('inicial', torch.tensor(raw0, dtype=torch.float32)),
                         ('calibrado', theta.detach())):
            xd = {'x_phy': X}
            if args.modelo == 'hspf':
                xd.update(summer=summer_all, basin_params={'MELEV': melev, 'SLSUR': slsur})
            o = mfull(xd, th.unsqueeze(0).expand(nt, -1, -1).contiguous())
            res[nome] = {k: o[k][:, :, 0].numpy() for k in
                         ('streamflow', 'srflow', 'ssflow', 'gwflow', 'AET_hydro', 'PET_hydro', 'SWE')}
            for k, v in res[nome].items():
                assert np.isfinite(v).all(), (nome, k)
    ev = datas[WARM:]
    qo = d['q_obs'].T[WARM:]
    prec = d['x'][:, WARM:, i_prec].T if args.modelo == 'hspf' else X[WARM:, :, 0].numpy()
    linhas = []
    for nome, S in res.items():
        for per, (a, b) in (('calibracao', CAL), ('validacao', VAL)):
            sel = np.asarray((ev >= a) & (ev <= b))
            anos = sel.sum() / 365.25
            for j, gid in enumerate(ids):
                mm = metricas(qo[sel, j], S['streamflow'][sel, j])
                tot = max(S['streamflow'][sel, j].sum(), 1e-9)
                ok = np.isfinite(qo[sel, j])
                linhas.append(dict(parametros=nome, periodo=per, **{'Gauge-ID': gid}, **mm,
                                   P_mm_ano=prec[sel, j].sum() / anos,
                                   Qobs_mm_ano=np.nanmean(qo[sel, j]) * 365.25,
                                   Qsim_mm_ano=S['streamflow'][sel, j][ok].mean() * 365.25,
                                   AET_mm_ano=S['AET_hydro'][sel, j].sum() / anos,
                                   PET_mm_ano=S['PET_hydro'][sel, j].sum() / anos,
                                   frac_superficial=S['srflow'][sel, j].sum() / tot,
                                   frac_interfluxo=S['ssflow'][sel, j].sum() / tot,
                                   BFI_sim_pct=100 * S['gwflow'][sel, j].sum() / tot,
                                   BFI_atributo=attr['TOT_BFI'][j]))
    tab = pd.DataFrame(linhas)
    tab.to_csv(PASTA / 'metricas_calibracao.csv', index=False, encoding='utf-8')

    eff = efetivos(model, theta.detach())
    par = pd.DataFrame({k: v for k, v in eff.items()}, index=ids)
    assert list(par.columns) == names + list(model.routing_parameter_bounds), list(par.columns)
    bounds = {**model.parameter_bounds, **model.routing_parameter_bounds}
    par.loc['limite_inferior'] = [bounds[k][0] for k in par.columns]
    par.loc['limite_superior'] = [bounds[k][1] for k in par.columns]
    par.loc['valor_inicial'] = [float(np.mean(vals[k])) if k in vals else np.nan for k in par.columns]
    par.to_csv(PASTA / 'parametros_calibrados.csv', encoding='utf-8')

    pd.set_option('display.width', 250)
    cols = ['Gauge-ID', 'NSE', 'KGE', 'vies_pct', 'NSE_log', 'Qobs_mm_ano', 'Qsim_mm_ano',
            'AET_mm_ano', 'PET_mm_ano', 'BFI_sim_pct', 'BFI_atributo']
    for (nome, per), g in tab.groupby(['parametros', 'periodo'], sort=False):
        print(f'\n=== {nome} | {per} ===')
        print(g[cols].round(2).to_string(index=False))
        print('medianas: NSE {:.2f} | KGE {:.2f} | vies {:.1f}%'.format(
            g['NSE'].median(), g['KGE'].median(), g['vies_pct'].median()))
    print('\nparametros calibrados (bacias nas linhas):')
    print(par.T.round(3).to_string())
    # posicao escalada (0-1; log para parametros em escala log) = sigmoide do bruto
    pos = torch.sigmoid(theta.detach()).numpy()
    perto = {k: int(((pos[:, i] < 0.02) | (pos[:, i] > 0.98)).sum())
             for i, k in enumerate(list(par.columns)) if livre[i] > 0}
    print('\nbacias com parametro livre a < 2% de um limite (posicao escalada):',
          {k: v for k, v in perto.items() if v})
    pd.DataFrame(pos, index=ids, columns=par.columns).to_csv(PASTA / 'posicao_escalada.csv')
    serie = pd.DataFrame({'data': np.repeat(ev, ng), 'Gauge-ID': np.tile(ids, len(ev)),
                          'q_obs': qo.ravel(),
                          'q_sim_inicial': res['inicial']['streamflow'].ravel(),
                          'q_sim_calibrado': res['calibrado']['streamflow'].ravel(),
                          'superficial': res['calibrado']['srflow'].ravel(),
                          'interfluxo': res['calibrado']['ssflow'].ravel(),
                          'base': res['calibrado']['gwflow'].ravel(),
                          'AET': res['calibrado']['AET_hydro'].ravel(),
                          'SWE': res['calibrado']['SWE'].ravel()})
    serie.to_csv(PASTA / 'series_calibracao.csv.gz', index=False, float_format='%.4f')
    (PASTA / 'config_calibracao.json').write_text(json.dumps(dict(
        N_ITER=N_ITER, K_JANELAS=K_JANELAS, AQUEC=AQUEC, TREINO=TREINO, LR=LR,
        SEMENTE=SEMENTE, CAL=CAL, VAL=VAL, FIXOS=FIXOS, **vars(args)), indent=1), encoding='utf-8')
    print(f'\nresultados em {PASTA}')


if __name__ == '__main__':
    main()
