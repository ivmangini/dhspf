"""
an_comum.py — funções comuns às análises de NO3-N do modelo HspfQobs (frente vo_).

Projeto: dHSPF (HSPF diferenciável + dPL) — nitrato fluvial nas bacias IWAND.
Usado por: an_01_temporal.py, an_02_pub.py.

Entradas (caminhos relativos à raiz do projeto, que pode ser trocada por --raiz):
  modelo/saidas/n_vazao_obs/vo_09_climatologia/no3_mgNL.npy        NO3-N observado [911, dias] (mg-N/L, NaN sem amostra)
  modelo/saidas/n_vazao_obs/vo_09_climatologia/r0_media_treino.npy média de treino (1981–2007) por bacia (NaN = sem NO3 no treino)
  dados/02_modelo_input/folds.npy                                   fold espacial de cada bacia (0–4)
  scripts/analise/bacias_911.csv                                    Gauge-ID, lat, lon e marca do Chesapeake, na ordem do pickle
  modelo/saidas/n_vazao_obs/<experimento>/teste_ep100_*/sim/        simulações salvas pelo vo_08 (no3_conc.npy etc.)

Convenções (iguais às dos resultados já apresentados):
  - período de teste 2008-01-01 a 2017-12-31; série diária começando em 1980-01-01;
  - métricas só nos dias com amostra; bacia avaliada se tiver >= 20 amostras e variância > 0;
  - log NSE = NSE de log10(C), só dias com C simulada e observada > 0;
  - carga (kg-N/ha/dia) = C (mg/L) x Q (mm/dia) x 0,01, com Q = quickflow + baseflow salvos pela simulação
    do A2_nse (partição da vazão USGS observada; a mesma Q dos dois lados da comparação).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_PADRAO = Path(__file__).resolve().parents[2]          # scripts/analise/ -> raiz do projeto
SAIDAS = Path('modelo/saidas/n_vazao_obs')
INICIO_SERIE = '1980-01-01'
TESTE = ('2008-01-01', '2017-12-31')
MIN_AMOSTRAS = 20
EXP_VAZAO = 'vo_07_A2_nse'                                   # simulação de onde vem a Q da carga


def argumentos(descricao: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=descricao)
    p.add_argument('--raiz', type=Path, default=RAIZ_PADRAO, help='raiz do projeto (padrão: dois níveis acima deste script)')
    p.add_argument('--saida', type=Path, default=None, help='pasta das tabelas (padrão: <raiz>/modelo/saidas/n_vazao_obs/analise)')
    a = p.parse_args()
    a.saida = a.saida or a.raiz / SAIDAS / 'analise'
    a.saida.mkdir(parents=True, exist_ok=True)
    return a


def achar_sim(raiz: Path, exp: str, arquivo: str = 'no3_conc') -> Path:
    """Arquivo <arquivo>.npy da simulação teste_ep100 do experimento (aceita a cópia *_copia.npy)."""
    base = raiz / SAIDAS / exp
    for nome in (f'{arquivo}.npy', f'{arquivo}_copia.npy'):
        f = sorted(glob.glob(str(base / 'teste_ep100_*' / 'sim' / nome)))
        if len(f) == 1:
            return Path(f[0])
        if len(f) > 1:
            raise RuntimeError(f'mais de uma simulação teste_ep100 em {base}: {f}')
    raise FileNotFoundError(f'{arquivo}.npy não encontrado em {base}/teste_ep100_*/sim/')


def carregar_sim(raiz: Path, exp: str, arquivo: str = 'no3_conc') -> np.ndarray:
    """Simulação [dias de teste, 911] (último eixo de nmul/variável descartado)."""
    return np.load(achar_sim(raiz, exp, arquivo))[..., 0]


def carregar_base(raiz: Path) -> dict:
    clim = raiz / SAIDAS / 'vo_09_climatologia'
    no3 = np.load(clim / 'no3_mgNL.npy')
    r0 = np.load(clim / 'r0_media_treino.npy')
    datas = pd.date_range(INICIO_SERIE, periods=no3.shape[1])
    it = (datas >= TESTE[0]) & (datas <= TESTE[1])
    meta = pd.read_csv(raiz / 'scripts' / 'analise' / 'bacias_911.csv')
    q = carregar_sim(raiz, EXP_VAZAO, 'quickflow') + carregar_sim(raiz, EXP_VAZAO, 'baseflow')
    obs = no3[:, it].T
    assert q.shape == obs.shape, (q.shape, obs.shape)
    return dict(obs=obs, r0=r0, visto=np.isfinite(r0), q=q, meta=meta,
                ches=meta['chesapeake'].values.astype(bool),
                folds=np.load(raiz / 'dados' / '02_modelo_input' / 'folds.npy'))


def nse(sim: np.ndarray, obs: np.ndarray) -> float:
    return 1.0 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)


def metricas(sim: np.ndarray, obs: np.ndarray, q: np.ndarray) -> dict:
    """NSE, log NSE, NSE da carga e |viés relativo| por bacia; NaN onde a bacia não é avaliável."""
    n = obs.shape[1]
    r = {k: np.full(n, np.nan) for k in ('nse', 'lognse', 'carga_nse', 'vies_abs')}
    for j in range(n):
        m = np.isfinite(obs[:, j]) & np.isfinite(sim[:, j])
        if m.sum() < MIN_AMOSTRAS or np.std(obs[m, j]) == 0:
            continue
        s, o = sim[m, j], obs[m, j]
        r['nse'][j] = nse(s, o)
        r['vies_abs'][j] = abs(s.mean() / o.mean() - 1)
        p = (s > 0) & (o > 0)
        if p.sum() >= MIN_AMOSTRAS:
            r['lognse'][j] = nse(np.log10(s[p]), np.log10(o[p]))
        lo = o * q[m, j] * 0.01
        if np.std(lo) > 0:
            r['carga_nse'][j] = nse(s * q[m, j] * 0.01, lo)
    return r


def resumo(nome: str, r: dict, sel: np.ndarray, ches: np.ndarray) -> dict:
    """Medianas por bacia num subconjunto de bacias."""
    g = sel & np.isfinite(r['nse'])
    return {'modelo': nome, 'n_bacias': int(g.sum()),
            'NSE': np.nanmedian(r['nse'][g]), 'NSE>0': np.mean(r['nse'][g] > 0),
            'logNSE': np.nanmedian(r['lognse'][g]), 'cargaNSE': np.nanmedian(r['carga_nse'][g]),
            '|viés|': np.nanmedian(r['vies_abs'][g]),
            'Chesapeake NSE': np.nanmedian(r['nse'][g & ches]),
            'Chesapeake cargaNSE': np.nanmedian(r['carga_nse'][g & ches])}
