"""Primeiro treino dPL (differentiable parameter learning) com vazao.

Rede MLP: atributos da bacia (normalizados) -> parametros brutos do modelo
fisico (estaticos no tempo) -> modelo fisico diferenciavel -> vazao.
Uma unica rede para todas as bacias de treino (regionalizacao), no paradigma
do grupo de C. Shen (Feng et al. 2022; Shen et al. 2023, no projeto). Roda no ambiente dmgb_cuda (PYTHONPATH=src;.).

Uso:
  python treinar_dpl.py --modelo hspf            (dHSPF)
  python treinar_dpl.py --modelo hbv             (dHBV 1.0, linha de base)
  python treinar_dpl.py --modelo hbv --pet sem_tendencia   (teste do PET)

Escolhas (do assistente; registrar no log):
  * Rede: MLP 3 camadas ocultas (256, tanh), dropout 0,2; saida linear =
    parametros brutos (a sigmoide e a escala para as faixas ficam no modelo
    fisico, como no hydrodl2). Parametros estaticos (sem LSTM nesta etapa).
    Obs.: o MlpModel do dMG (dmg/models/neural_networks/mlp.py) nao tem
    ativacao entre camadas; aqui usa-se tanh.
  * dHSPF: vies inicial da ultima camada = ponto de partida da calibracao v2
    (exemplos do manual, INFILT 0,05, posicao escalada em [0,05; 0,95]);
    FOREST = atributo (nao aprendido); MELEV, SLSUR por bacia (basin_params).
    dHBV: vies inicial 0 (meio das faixas).
  * Perda: igual a NseBatchLoss do dMG (dmg/models/criterion/nse_batch_loss.py):
    media de (Qsim - Qobs)^2 / (std_b + 0,1)^2 nos dias com observacao,
    std_b = desvio-padrao da vazao da bacia no periodo de treino.
  * Treino: 1980-10-01..2002-09-30, bacias "treino". Cada iteracao: B bacias
    sorteadas x 1 janela (1 ano de aquecimento sem gradiente + 2 anos de
    perda, inicio em 1 de outubro). Adam lr 1e-3, norma do gradiente <= 1.
  * Avaliacao: serie completa sem gradiente; metricas em
    (a) treino/validacao temporal (2003-10..2023-09), bacias de treino;
    (b) teste espacial: bacias nunca vistas, nos dois periodos.
  * --pet sem_tendencia: PETINP de cada bacia multiplicado por
    media/tendencia_linear(ano) (ano hidrologico), removendo a tendencia
    linear do total anual e mantendo a media 1980-2023.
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
from calibrar_12_bacias import HBV_VARS, _Tee, make_model, raw_interior

HSPF = Path(__file__).resolve().parents[2]
ENTRADA = HSPF / 'modelo' / 'saidas' / 'dpl_vazao'
CAL = ('1980-10-01', '2002-09-30')
VAL = ('2003-10-01', '2023-09-30')
AQUEC, TREINO = 365, 731
EPS_STD = 0.1


class Mlp(torch.nn.Module):
    def __init__(self, nx, ny, hidden=256, dropout=0.2):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(nx, hidden), torch.nn.Tanh(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, ny))

    def forward(self, a):
        return self.net(a)


def pet_sem_tendencia(pet, datas):
    """pet [dia, bacia]; remove a tendencia linear do total anual (ano hidrologico)."""
    ano = np.asarray(datas.year + (datas.month >= 10))
    anos = np.unique(ano)
    tot = np.stack([pet[ano == y].sum(0) for y in anos])              # [ano, bacia]
    n_d = np.array([(ano == y).sum() for y in anos])[:, None]
    taxa = tot / n_d
    inc = n_d[:, 0] >= 360                                               # anos completos
    t = anos[inc].astype(float)
    fator = np.ones_like(taxa)
    for b in range(pet.shape[1]):
        a1, a0 = np.polyfit(t, taxa[inc, b], 1)
        tend = a0 + a1 * anos
        fator[:, b] = taxa[inc, b].mean() / tend
    out = pet.copy()
    for i, y in enumerate(anos):
        out[ano == y] *= fator[i]
    return out, fator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', choices=['hspf', 'hbv'], default='hspf')
    ap.add_argument('--pet', choices=['original', 'sem_tendencia'], default='original')
    ap.add_argument('--iter', type=int, default=None)
    ap.add_argument('--lote', type=int, default=None)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--semente', type=int, default=0)
    ap.add_argument('--inf_hours', type=float, default=None,
                    help='dHSPF: horas de chuva por dia para a infiltracao (None = HSPF)')
    args = ap.parse_args()
    n_iter = args.iter or (300 if args.modelo == 'hspf' else 1000)
    lote = args.lote or 100
    sufixo = '' if args.inf_hours is None else f'_inf{args.inf_hours:g}h'
    pasta = ENTRADA / f'treino_{args.modelo}_{args.pet}{sufixo}_s{args.semente}'
    pasta.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(pasta / 'log_treino.txt')
    print(f'=== inicio {time.strftime("%Y-%m-%d %H:%M")} === {vars(args)} iter={n_iter} lote={lote}')
    torch.manual_seed(args.semente)
    rng = np.random.default_rng(args.semente)

    d = np.load(ENTRADA / 'dados_dpl.npz', allow_pickle=False)
    ids = [str(v) for v in d['ids']]
    teste = d['teste'].astype(bool)
    datas = pd.to_datetime(d['datas'])
    variaveis = [str(v) for v in d['variaveis']]
    X = d['x'].transpose(1, 0, 2).copy()                                # [dia, bacia, var]
    if args.pet == 'sem_tendencia':
        j = variaveis.index('PETINP')
        X[:, :, j], fator = pet_sem_tendencia(X[:, :, j], datas)
        print('fator PET sem tendencia: min {:.3f} max {:.3f}'.format(fator.min(), fator.max()))
    if args.modelo == 'hbv':
        X = X[:, :, [variaveis.index(k) for k in HBV_VARS]]
        variaveis = list(HBV_VARS.values())
    X = torch.tensor(X)
    Q = torch.tensor(d['q_obs'].T.copy())
    nt, nb, _ = X.shape
    summer_all = torch.tensor(np.asarray((datas.month >= 4) & (datas.month <= 9)))
    melev = torch.tensor(d['elev_m'] * 3.2808)
    slsur = torch.tensor(np.clip(d['slope_pct'] / 100.0, 1e-6, 10.0))

    # atributos normalizados com estatisticas das bacias de treino
    A = d['atributos'].astype(np.float64)
    mu = np.nanmean(A[~teste], 0)
    sd = np.nanstd(A[~teste], 0)
    sd[sd == 0] = 1.0
    A = np.nan_to_num((A - mu) / sd, nan=0.0)
    A = torch.tensor(A, dtype=torch.float32)

    model = make_model(AQUEC, variaveis, args.modelo, args.inf_hours)
    names = list(model.parameter_bounds)
    n_out = len(names) + len(model.routing_parameter_bounds)
    net = Mlp(A.shape[1], n_out)
    bias0 = torch.zeros(n_out)
    fixo_raw = None
    if args.modelo == 'hspf':
        vals = dict(PARAMS)
        vals['INFILT'] = 0.05
        for i, k in enumerate(names):
            if k != 'FOREST':
                bias0[i] = float(raw_interior(model, k, vals[k], 0.05))
        jf = names.index('FOREST')
        fixo_raw = torch.tensor(raw_for(model, 'FOREST', np.clip(d['forest_pct'] / 100.0, 0, 1)),
                                dtype=torch.float32)
    with torch.no_grad():
        last = net.net[-1]
        last.weight.mul_(0.1)
        last.bias.copy_(bias0)

    def params_de(idx_b):
        raw = net(A[idx_b])
        if fixo_raw is not None:
            raw = torch.cat([raw[:, :jf], fixo_raw[idx_b, None], raw[:, jf + 1:]], 1)
        return raw

    cal = np.asarray((datas >= CAL[0]) & (datas <= CAL[1]))
    std_b = torch.tensor(np.nanstd(d['q_obs'][:, cal], axis=1), dtype=torch.float32)
    i_cal_end = int(np.where(datas == pd.Timestamp(CAL[1]))[0][0])
    inicios = np.array([int(i) for i in np.where((datas.month == 10) & (datas.day == 1))[0]
                        if i + AQUEC + TREINO - 1 <= i_cal_end])
    treino_ids = np.where(~teste)[0]
    W = AQUEC + TREINO
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    ck = pasta / 'ponto_controle.pt'
    hist, it0 = [], 0
    if ck.exists():
        st = torch.load(ck)
        net.load_state_dict(st['net']); opt.load_state_dict(st['opt'])
        hist, it0 = st['hist'], st['it']
        rng = np.random.default_rng(args.semente + it0)
        print(f'retomando da iteracao {it0}')
    print(f'{nb} bacias ({(~teste).sum()} treino, {teste.sum()} teste); {len(inicios)} inicios; '
          f'{A.shape[1]} atributos; {n_out} saidas da rede')

    net.train()
    for it in range(it0, n_iter):
        t0 = time.perf_counter()
        bidx = rng.choice(treino_ids, size=min(lote, len(treino_ids)), replace=False)
        # um mesmo inicio por iteracao: calendario (verao) comum a todas as janelas
        s0 = int(rng.choice(inicios))
        x = X[s0:s0 + W][:, torch.tensor(bidx)]
        q = Q[s0 + AQUEC:s0 + W][:, torch.tensor(bidx)]
        raw = params_de(torch.tensor(bidx))
        p = raw.unsqueeze(0).expand(W, -1, -1)
        xd = {'x_phy': x}
        if args.modelo == 'hspf':
            xd.update(summer=summer_all[s0:s0 + W],
                      basin_params={'MELEV': melev[bidx], 'SLSUR': slsur[bidx]})
        out = model(xd, p)
        sim = out['streamflow'][:, :, 0]
        m = torch.isfinite(q)
        w = 1.0 / (std_b[bidx] + EPS_STD) ** 2
        res = torch.where(m, (sim - torch.nan_to_num(q)) ** 2 * w, torch.zeros_like(sim))
        loss = res.sum() / m.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        nan_g = sum(int((~torch.isfinite(pp.grad)).sum()) for pp in net.parameters()
                    if pp.grad is not None)
        for pp in net.parameters():
            if pp.grad is not None:
                pp.grad = torch.nan_to_num(pp.grad, nan=0.0, posinf=0.0, neginf=0.0)
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        opt.step()
        dt = time.perf_counter() - t0
        hist.append(dict(it=it + 1, perda=loss.item(), norma_grad=gn, nao_finitos=nan_g, s=dt,
                         inicio=str(datas[s0].date())))
        if (it + 1) % 5 == 0 or it < 5:
            print(f'it {it + 1:5d}  perda {loss.item():.3f}  |g| {gn:.2e}  nao-finitos {nan_g}  '
                  f'{dt:.1f} s  (janela {datas[s0].year})', flush=True)
        if (it + 1) % 25 == 0 or it + 1 == n_iter:
            torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'hist': hist,
                        'it': it + 1}, ck)
            pd.DataFrame(hist).to_csv(pasta / 'historico_perda.csv', index=False)

    # ---------------- avaliacao ----------------
    print('avaliando serie completa...')
    net.eval()
    WARM = 274
    mfull = make_model(WARM, variaveis, args.modelo, args.inf_hours)
    S = {k: np.zeros((nt - WARM, nb), np.float32) for k in
         ('streamflow', 'srflow', 'ssflow', 'gwflow', 'AET_hydro', 'PET_hydro')}
    raws = []
    with torch.no_grad():
        for b0 in range(0, nb, 50):
            bi = torch.arange(b0, min(nb, b0 + 50))
            raw = params_de(bi)
            raws.append(raw)
            xd = {'x_phy': X[:, bi]}
            if args.modelo == 'hspf':
                xd.update(summer=summer_all,
                          basin_params={'MELEV': melev[bi], 'SLSUR': slsur[bi]})
            o = mfull(xd, raw.unsqueeze(0).expand(nt, -1, -1).contiguous())
            for k in S:
                S[k][:, bi.numpy()] = o[k][:, :, 0].numpy()
    for k, v in S.items():
        assert np.isfinite(v).all(), k
    raws = torch.cat(raws)
    ev = datas[WARM:]
    qo = d['q_obs'].T[WARM:]
    linhas = []
    for per, (a0, a1) in (('treino', CAL), ('validacao', VAL)):
        sel = np.asarray((ev >= a0) & (ev <= a1))
        for j, gid in enumerate(ids):
            mm = metricas(qo[sel, j], S['streamflow'][sel, j])
            tot = max(S['streamflow'][sel, j].sum(), 1e-9)
            linhas.append(dict(**{'Gauge-ID': gid}, conjunto='teste' if teste[j] else 'treino',
                               periodo=per, **mm,
                               BFI_sim_pct=100 * S['gwflow'][sel, j].sum() / tot,
                               frac_superficial=S['srflow'][sel, j].sum() / tot))
    tab = pd.DataFrame(linhas)
    tab.to_csv(pasta / 'metricas_dpl.csv', index=False, encoding='utf-8')
    print('\nmedianas por conjunto (bacias) e periodo:')
    resumo = tab.groupby(['conjunto', 'periodo'])[['NSE', 'KGE', 'vies_pct', 'NSE_log',
                                                   'BFI_sim_pct']].median().round(3)
    resumo['n_bacias'] = tab.groupby(['conjunto', 'periodo']).size()
    print(resumo.to_string())
    print('\nfracao de bacias com NSE > 0,5:')
    print(tab.assign(ok=tab['NSE'] > 0.5).groupby(['conjunto', 'periodo'])['ok'].mean().round(3)
          .to_string())

    # parametros previstos pela rede
    with torch.no_grad():
        phy, _ = model._unpack_parameters(raws.unsqueeze(0))
        eff = model._descale_phy_parameters(phy, [])
    par = pd.DataFrame({k: v[0, :, 0].numpy() for k, v in eff.items()}, index=ids)
    par.to_csv(pasta / 'parametros_previstos.csv', encoding='utf-8')
    pos = torch.sigmoid(raws[:, :len(names)]).numpy()
    print('\nparametros previstos (mediana; p10-p90; bacias com posicao < 2% ou > 98%):')
    for i, k in enumerate(names):
        v = par[k].to_numpy()
        n_lim = int(((pos[:, i] < 0.02) | (pos[:, i] > 0.98)).sum())
        print(f'  {k:8s} {np.median(v):9.4f}  [{np.percentile(v, 10):.4f}; '
              f'{np.percentile(v, 90):.4f}]  limite: {n_lim}')
    np.savez_compressed(pasta / 'series_dpl.npz', q_sim=S['streamflow'], q_obs=qo,
                        superficial=S['srflow'], interfluxo=S['ssflow'], base=S['gwflow'],
                        aet=S['AET_hydro'], pet=S['PET_hydro'], ids=np.array(ids),
                        datas=np.array(ev.strftime('%Y-%m-%d'), dtype='U10'))
    cfg = dict(vars(args))
    cfg.update(n_iter=n_iter, lote=lote, CAL=CAL, VAL=VAL, AQUEC=AQUEC, TREINO=TREINO,
               EPS_STD=EPS_STD)
    (pasta / 'config_treino.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
    print(f'\nresultados em {pasta}')


if __name__ == '__main__':
    main()
