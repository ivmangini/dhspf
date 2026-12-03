"""Primeira simulacao de vazao do dHSPF com dados reais, SEM rede neural.

Roda no ambiente dmgb_cuda (PYTHONPATH=src;.). Le bacias_teste.npz
(gerado por preparar_bacias_teste.py) e grava metricas, series e figura em
HSPF\\modelo\\saidas\\primeira_simulacao\\.

Objetivo: verificar que o modelo completo (Hspf: SNOW balanco de energia +
PWATER + hidrograma unitario gama) roda sobre forcantes reais da E2 e produz
vazao fisicamente plausivel. NAO e calibracao nem avaliacao de desempenho.

Parametros (iguais em todas as bacias, exceto os marcados):
  * HSPF User Manual, exemplos das tabelas (valores ilustrativos do manual,
    nao calibrados): PWAT-PARM2 p. 321 (LZSN 8,0; INFILT 0,7; AGWRC 0,98;
    LSUR 400); PWAT-PARM3 p. 323 (INFEXP 3,0; INFILD 1,5; DEEPFR, BASETP,
    AGWETP = padrao 0); PWAT-PARM4 p. 324 (CEPSC 0,1; UZSN 1,3; NSUR 0,1;
    INTFW 3,0; IRC 0,5; LZETP 0,7); SNOW-PARM1 p. 312 (SHADE 0,3; SNOWCF 1,2;
    COVIND 10); SNOW-PARM2 p. 313-314 (RDCSN 0,2; TSNOW 33; SNOEVP 0,1,
    CCFACT 1,0, MWATER 0,03, MGMELT 0,01 = padroes).
  * Por bacia (atributos IWAND; escolha do assistente): FOREST =
    TOT_FOREST_2011/100; MELEV = TOT_ELEV_MEAN (m) x 3,2808 ft; SLSUR =
    TOT_BASIN_SLOPE/100 (declividade media da bacia usada como declividade do
    plano de escoamento: inferencia, nao equivalencia verificada).
  * Roteamento: route_a, route_b no meio das faixas (saida bruta 0).
"""
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dhspf.models.hspf.hspf import Hspf

HSPF = Path(__file__).resolve().parents[2]
PASTA = HSPF / 'modelo' / 'saidas' / 'primeira_simulacao'
WARMUP = 731                      # 1980-01-01 .. 1981-12-31, descartado

PARAMS = {'LZSN': 8.0, 'INFILT': 0.7, 'AGWRC': 0.98, 'INFEXP': 3.0, 'INFILD': 1.5,
          'DEEPFR': 0.0, 'BASETP': 0.0, 'AGWETP': 0.0, 'CEPSC': 0.1, 'UZSN': 1.3,
          'NSUR': 0.1, 'INTFW': 3.0, 'IRC': 0.5, 'LZETP': 0.7,
          'SNOWCF': 1.2, 'COVIND': 10.0, 'MWATER': 0.03, 'MGMELT': 0.01, 'TSNOW': 33.0,
          'SHADE': 0.3, 'RDCSN': 0.2, 'SNOEVP': 0.1, 'CCFACT': 1.0}


def raw_for(model, name, value):
    """Inverse of Hspf._scale + sigmoid: raw NN output that gives `value`."""
    lo, hi = model.parameter_bounds[name]
    value = np.asarray(value, dtype=np.float64)
    if name in model.log_scale:
        s = (np.log(value) - math.log(lo)) / (math.log(hi) - math.log(lo))
    else:
        s = (value - lo) / (hi - lo)
    s = np.clip(s, 1e-6, 1 - 1e-6)
    return np.log(s / (1 - s))


def metricas(obs, sim):
    m = np.isfinite(obs)
    o, s = obs[m], sim[m]
    if m.sum() < 30:
        return dict(n=int(m.sum()))
    nse = 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)
    r = np.corrcoef(o, s)[0, 1]
    alpha, beta = s.std() / o.std(), s.mean() / o.mean()
    kge = 1 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    nse_log = 1 - (np.sum((np.log(s + 0.01) - np.log(o + 0.01)) ** 2)
                   / np.sum((np.log(o + 0.01) - np.log(o + 0.01).mean()) ** 2))
    return dict(n=int(m.sum()), NSE=nse, KGE=kge, r=r, alpha=alpha, beta=beta,
                vies_pct=100 * (beta - 1), NSE_log=nse_log)


def main():
    d = np.load(PASTA / 'bacias_teste.npz', allow_pickle=False)
    attr = pd.read_csv(PASTA / 'bacias_teste.csv')
    x = torch.tensor(d['x']).permute(1, 0, 2).contiguous()       # [dia, bacia, var]
    variaveis = [str(v) for v in d['variaveis']]
    ids = [str(v) for v in d['ids']]
    datas = pd.to_datetime(d['datas'])
    q_obs = d['q_obs'].T                                           # [dia, bacia]
    nt, ng, _ = x.shape
    assert list(attr['Gauge-ID']) == ids

    cfg = {'warmup': WARMUP, 'warmup_states': True, 'dy_drop': 0.0,
           'dynamic_params': {'Hspf': []}, 'variables': variaveis, 'routing': True,
           'nearzero': 1e-5, 'nmul': 1, 'cache_states': False,
           'hspf': {'snow': {'SNOPFG': 0}}}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Hspf: provisional')
        model = Hspf(cfg, device=torch.device('cpu'))

    vals = dict(PARAMS)
    vals['FOREST'] = np.clip(attr['TOT_FOREST_2011'].to_numpy() / 100.0, 0.0, 1.0)
    names = list(model.parameter_bounds)
    missing = [k for k in names if k not in vals]
    assert not missing, missing
    raw = np.zeros((ng, len(names) + 2))
    for i, k in enumerate(names):
        raw[:, i] = raw_for(model, k, np.broadcast_to(vals[k], (ng,)))
    params = torch.tensor(raw, dtype=torch.float32).unsqueeze(0).expand(nt, -1, -1).contiguous()

    basin = {'MELEV': torch.tensor(attr['TOT_ELEV_MEAN'].to_numpy() * 3.2808, dtype=torch.float32),
             'SLSUR': torch.tensor(np.clip(attr['TOT_BASIN_SLOPE'].to_numpy() / 100.0, 1e-6, 10.0),
                                   dtype=torch.float32)}
    summer = torch.tensor(np.asarray((datas.month >= 4) & (datas.month <= 9)))

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model({'x_phy': x, 'summer': summer, 'basin_params': basin}, params)
    dt = time.perf_counter() - t0
    print(f'{ng} bacias x {nt} dias: {dt:.1f} s (CPU, sem gradiente)')

    # conferencia dos parametros efetivos
    phy, _ = model._unpack_parameters(params[-1:])
    eff = model._descale_phy_parameters(phy, [])
    dif = {k: float((eff[k][0, :, 0].numpy() - np.broadcast_to(vals[k], (ng,))).__abs__().max())
           for k in names}
    print('maior desvio parametro efetivo - alvo:', max(dif.values()))
    print('roteamento:', {k: v.flatten()[:1].tolist() for k, v in model.routing_param_dict.items()})

    ev = datas[WARMUP:]
    S = {k: out[k][:, :, 0].numpy() for k in ('streamflow', 'srflow', 'ssflow', 'gwflow',
                                             'AET_hydro', 'PET_hydro', 'SWE', 'deep_loss')}
    qo = q_obs[WARMUP:]
    prec = x[WARMUP:, :, variaveis.index('PREC')].numpy()
    anos = len(ev) / 365.25
    linhas = []
    for j, gid in enumerate(ids):
        m = metricas(qo[:, j], S['streamflow'][:, j])
        ok = np.isfinite(qo[:, j])
        linhas.append(dict(
            **{'Gauge-ID': gid, 'estado': attr['State'][j], 'area_km2': attr['WSHDBDSqKM'][j],
               'neve_wbm': attr['TOT_WBM_SNW'][j]}, **m,
            P_mm_ano=prec[:, j].sum() / anos,
            Qobs_mm_ano=np.nanmean(qo[:, j]) * 365.25, Qsim_mm_ano=S['streamflow'][ok, j].mean() * 365.25,
            AET_mm_ano=S['AET_hydro'][:, j].sum() / anos, PET_mm_ano=S['PET_hydro'][:, j].sum() / anos,
            frac_superficial=S['srflow'][:, j].sum() / max(S['streamflow'][:, j].sum(), 1e-9),
            frac_interfluxo=S['ssflow'][:, j].sum() / max(S['streamflow'][:, j].sum(), 1e-9),
            BFI_sim_pct=100 * S['gwflow'][:, j].sum() / max(S['streamflow'][:, j].sum(), 1e-9),
            BFI_atributo=attr['TOT_BFI'][j],
            SWE_max_medio_mm=pd.Series(S['SWE'][:, j], index=ev).groupby(ev.year).max().mean(),
            Qobs_wbm_mm_ano=attr['TOT_WBM_RUN'][j]))
    tab = pd.DataFrame(linhas)
    tab.to_csv(PASTA / 'metricas_primeira_simulacao.csv', index=False, encoding='utf-8')
    pd.set_option('display.width', 220)
    cols = ['Gauge-ID', 'n', 'NSE', 'KGE', 'r', 'vies_pct', 'NSE_log', 'P_mm_ano', 'Qobs_mm_ano',
            'Qsim_mm_ano', 'AET_mm_ano', 'BFI_sim_pct', 'BFI_atributo', 'SWE_max_medio_mm']
    print(tab[cols].round(2).to_string(index=False))
    print('\nmedianas: NSE {:.2f} | KGE {:.2f} | vies {:.1f}%'.format(
        tab['NSE'].median(), tab['KGE'].median(), tab['vies_pct'].median()))
    for k, v in S.items():
        assert np.isfinite(v).all(), k

    serie = pd.DataFrame({'data': np.repeat(ev, ng), 'Gauge-ID': np.tile(ids, len(ev)),
                          'q_obs': qo.ravel(), 'q_sim': S['streamflow'].ravel(),
                          'superficial': S['srflow'].ravel(), 'interfluxo': S['ssflow'].ravel(),
                          'base': S['gwflow'].ravel(), 'SWE': S['SWE'].ravel(),
                          'AET': S['AET_hydro'].ravel()})
    serie.to_csv(PASTA / 'series_primeira_simulacao.csv.gz', index=False, float_format='%.4f')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        sel = (ev >= '2015-10-01') & (ev < '2018-10-01')
        fig, axs = plt.subplots(int(math.ceil(ng / 3)), 3, figsize=(15, 2.6 * math.ceil(ng / 3)),
                                sharex=True)
        for j, ax in enumerate(axs.ravel()):
            if j >= ng:
                ax.axis('off'); continue
            ax.plot(ev[sel], qo[sel, j], color='0.2', lw=0.8, label='observada')
            ax.plot(ev[sel], S['streamflow'][sel, j], color='tab:blue', lw=0.8, label='dHSPF')
            r = tab.iloc[j]
            ax.set_title(f"{ids[j]} ({r['estado']})  NSE {r.get('NSE', np.nan):.2f}  "
                         f"KGE {r.get('KGE', np.nan):.2f}", fontsize=8)
            ax.set_yscale('symlog', linthresh=0.1)
            ax.tick_params(labelsize=7)
        axs.ravel()[0].legend(fontsize=7)
        fig.supylabel('vazao (mm/dia)')
        fig.tight_layout()
        fig.savefig(PASTA / 'hidrogramas_2016_2018.png', dpi=130)
        print('figura: hidrogramas_2016_2018.png')
    except ImportError:
        print('matplotlib ausente: figura nao gerada')
    print(f'resultados em {PASTA}')


if __name__ == '__main__':
    main()
