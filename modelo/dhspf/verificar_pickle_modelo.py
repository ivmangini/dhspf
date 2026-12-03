"""Verificacao independente (lado do modelo) do pickle da E7, antes de usa-lo.

Roda no ambiente dhspf-dados. So LE HSPF\\dados\\; grava o relatorio em
HSPF\\modelo\\saidas\\verificacao_pickle\\relatorio.txt.

Motivo (2026-11-11): o metadados_pickle.json e o e7_01_resumo.txt mostram
  (1) nomes das 8 forcantes de N (FERT_N, MANURE_N, DEP_NH4, DEP_NO3, BNF,
      SURPLUS, DETRENDED_SURPLUS, FERTAG) diferentes das variaveis da E3
      (DEP_N, FERTAG_N, FERTDEV_N, FIX_N, HUMAN_N, LVST_N, UPTAKE_N, SURPLUS_N),
      e a ultima coluna ("FERTAG") com minimo negativo (so SURPLUS_N tem
      negativos na E3);
  (2) NO3 no alvo com max 960 e min 0 mg-N/L, mas o NO3_limpo da E4 tem
      max 98,0 e zeros/negativos/extremos > 100 viraram NaN.
Este script compara o pickle com os arquivos de origem.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HSPF = Path(__file__).resolve().parents[2]
D = HSPF / 'dados'
PKL = D / '02_modelo_input' / 'iwand_nitrogen.pkl'
SAIDA = HSPF / 'modelo' / 'saidas' / 'verificacao_pickle'
linhas = []


def log(s=''):
    print(s)
    linhas.append(str(s))


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    with open(PKL, 'rb') as f:
        obj = pickle.load(f)
    log(f'tipo do pickle: {type(obj).__name__}, {len(obj)} elementos')
    forc, targ, attr = [np.asarray(o) for o in obj]
    log(f'forcings {forc.shape} {forc.dtype} | target {targ.shape} | attributes {attr.shape}')
    meta = json.loads((D / '02_modelo_input' / 'metadados_pickle.json').read_text(encoding='utf-8'))
    g = np.load(D / '02_modelo_input' / 'gage_id.npy', allow_pickle=True)
    log(f'gage_id.npy: dtype {g.dtype}, primeiros {g[:3].tolist()} (o log da E7 diz Gauge-ID string)')
    mp = pd.read_csv(D / '02_modelo_input' / 'mapeamento_indice.csv').sort_values('idx')
    assert (mp['idx'].to_numpy() == np.arange(len(mp))).all()
    ids = mp['Gauge-ID'].astype(str).tolist()
    bl = (D / '02_modelo_input' / 'basin_list.txt').read_text(encoding='utf-8').split()
    log(f'basin_list.txt igual ao mapeamento_indice.csv: {bl == ids} ({len(bl)} x {len(ids)})')
    log(f'gage_id.npy igual ao mapeamento_indice.csv: {[str(x) for x in g] == ids}')
    per = json.loads((D / '02_modelo_input' / 'periodos.json').read_text(encoding='utf-8'))
    log(f'periodos.json: {per}')
    datas = pd.date_range('1980-01-01', '2023-12-31', freq='D')
    assert forc.shape[1] == len(datas)

    # ---------------- (1) forcantes de N ----------------
    log('\n=== (1) forcantes de N: pickle x e3_02_n_diario_uniforme.npy ===')
    e3m = json.loads((D / '01_intermediarios' / 'e3_nitrogenio' / 'e3_02_metadados.json')
                     .read_text(encoding='utf-8'))
    e3 = np.load(D / '01_intermediarios' / 'e3_nitrogenio' / 'e3_02_n_diario_uniforme.npy',
                 mmap_mode='r')
    postos = pd.read_csv(D / '01_intermediarios' / 'e2_clima' / 'e2_03_postos.csv')
    pos = postos.set_index('Gauge-ID')['indice']
    rng = np.random.default_rng(0)
    amostra = np.sort(rng.choice(len(ids), size=min(60, len(ids)), replace=False))
    idx_e3 = pos.loc[[ids[i] for i in amostra]].to_numpy()
    E3 = np.stack([np.asarray(e3[k]) for k in idx_e3])            # [b, dia, 8]
    nomes_pkl = meta['forcings']['variaveis']
    log(f'nomes no pickle (6..13): {nomes_pkl[6:]}')
    log(f'nomes na E3:             {e3m["variaveis"]}')
    for c in range(6, forc.shape[2]):
        P = forc[amostra, :, c]
        difs = [float(np.nanmax(np.abs(P - E3[:, :, j]))) for j in range(E3.shape[2])]
        j = int(np.argmin(difs))
        log(f'  coluna {c:2d} rotulada {nomes_pkl[c]:18s} -> igual a E3 {e3m["variaveis"][j]:10s} '
            f'(max |dif| {difs[j]:.2e}; min da coluna {float(forc[:, :, c].min()):.4f})')

    # clima: confere com a E2
    log('\n=== clima: pickle x e2_03_forcantes_hspf.npy (60 bacias) ===')
    e2 = np.load(D / '01_intermediarios' / 'e2_clima' / 'e2_03_forcantes_hspf.npy', mmap_mode='r')
    E2 = np.stack([np.asarray(e2[k]) for k in idx_e3])
    for c in range(6):
        log(f'  {nomes_pkl[c]:7s} max |dif| {float(np.abs(forc[amostra, :, c] - E2[:, :, c]).max()):.2e}')

    # ---------------- (2) nitrato ----------------
    log('\n=== (2) NO3 no alvo x WQP_US_NO3_limpo.csv (todas as bacias) ===')
    no3 = pd.read_csv(D / '01_intermediarios' / 'e4_nitrato' / 'WQP_US_NO3_limpo.csv',
                      usecols=['Gauge-ID', 'Date', 'Nitrate(mg-N/l)', 'valor_original',
                               'NO3_limpo', 'motivo_nan'])
    no3 = no3[no3['Gauge-ID'].isin(ids)].copy()
    no3['d'] = (pd.to_datetime(no3['Date']) - datas[0]).dt.days
    b = pd.Series(range(len(ids)), index=ids).loc[no3['Gauge-ID']].to_numpy()
    tv = targ[b, no3['d'].to_numpy(), 1]
    T = targ[:, :, 1]
    log(f'  alvo: {int(np.isfinite(T).sum())} valores; min {np.nanmin(T):.4g}; max {np.nanmax(T):.4g}; '
        f'zeros {int((T == 0).sum())}; >100 {int((T > 100).sum())}; negativos {int((T < 0).sum())}')
    log(f'  CSV (911 bacias): {len(no3)} linhas; NO3_limpo validos {int(no3["NO3_limpo"].notna().sum())}')
    for col in ('NO3_limpo', 'Nitrate(mg-N/l)', 'valor_original'):
        v = no3[col].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(tv)
        igual = np.isclose(tv[ok], v[ok], rtol=1e-5, atol=1e-6).mean() if ok.any() else np.nan
        log(f'  alvo x {col:16s}: dias com os dois {int(ok.sum())}; fracao iguais {igual:.4f}; '
            f'alvo finito onde {col} e NaN: {int((np.isfinite(tv) & ~np.isfinite(v)).sum())}')
    for nome, (i0, i1) in {'treino D16-rev 1980-2007': ('1980-01-01', '2007-12-31'),
                           'teste D16-rev 2008-2017': ('2008-01-01', '2017-12-31'),
                           'N congelado 2018-2023': ('2018-01-01', '2023-12-31'),
                           'treino D16 1980-2014': ('1980-01-01', '2014-12-31'),
                           'teste D16 2015-2023': ('2015-01-01', '2023-12-31')}.items():
        m = np.asarray((datas >= i0) & (datas <= i1))
        n_b = np.isfinite(T[:, m]).sum(1)
        log(f'  NO3 {nome:26s}: {int(n_b.sum()):7d} amostras; bacias com >= 10: {int((n_b >= 10).sum())}; '
            f'mediana por bacia {int(np.median(n_b))}')
    fora = int(np.isfinite(T).sum()) - int(np.isfinite(tv).sum())
    log(f'  valores de NO3 no alvo em dias sem linha no CSV: {fora}')

    # ---------------- (3) vazao ----------------
    log('\n=== (3) vazao no alvo x e1_07_vazao_diaria.parquet (30 bacias) ===')
    sel = [ids[i] for i in amostra[:30]]
    q = pd.read_parquet(D / '01_intermediarios' / 'e1_vazao' / 'e1_07_vazao_diaria.parquet',
                        columns=['Gauge-ID', 'data', 'q_mm_dia'], filters=[('Gauge-ID', 'in', sel)])
    q['data'] = pd.to_datetime(q['data'])
    Qp = q.pivot(index='data', columns='Gauge-ID', values='q_mm_dia').reindex(index=datas,
                                                                               columns=sel).to_numpy().T
    Qt = targ[amostra[:30], :, 0]
    both = np.isfinite(Qp) & np.isfinite(Qt)
    log(f'  dias com os dois {int(both.sum())}; max |dif| {float(np.abs(Qp[both] - Qt[both]).max()):.2e}; '
        f'NaN diferente {int((np.isfinite(Qp) != np.isfinite(Qt)).sum())}')
    log(f'  alvo inteiro: fracao com vazao {np.isfinite(targ[:, :, 0]).mean():.4f}; '
        f'negativos {int((targ[:, :, 0] < 0).sum())}')

    # ---------------- (4) atributos ----------------
    log('\n=== (4) atributos ===')
    an = meta['attributes']['variaveis']
    qe = [a for a in an if a.startswith('STR_QE')]
    log(f'  {len(an)} atributos; derivados de vazao de posto (nao usar como entrada da rede): {qe}')
    log(f'  NaN/Inf: {int((~np.isfinite(attr)).sum())}')
    (SAIDA / 'relatorio.txt').write_text('\n'.join(linhas), encoding='utf-8')
    print(f'\nrelatorio em {SAIDA / "relatorio.txt"}')


if __name__ == '__main__':
    main()
