"""Prepara um pequeno conjunto de bacias reais para a primeira simulacao do dHSPF.

Roda no ambiente dhspf-dados (tem pyarrow para ler o parquet da E1).
Somente LE HSPF\\dados\\ e grava em HSPF\\modelo\\saidas\\primeira_simulacao\\.

Selecao (escolha do assistente, para um teste de funcionamento, nao para avaliacao):
  - postos da lista final da E1 (incluir = True) com vazao no proprio posto;
  - >= 95% do calendario com vazao; sem marca de vazao negativa;
  - area da bacia (IWAND, WSHDBDSqKM) entre 100 e 5.000 km2;
  - 12 bacias: 3 em cada quartil de TOT_WBM_SNW (neve), sorteio com semente 0.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HSPF = Path(__file__).resolve().parents[2]          # ...\HSPF
DADOS = HSPF / 'dados'
E1 = DADOS / '01_intermediarios' / 'e1_vazao'
E2 = DADOS / '01_intermediarios' / 'e2_clima'
ATTR = DADOS / '00_brutos' / 'iwand' / 'IWAND-Nitrogen-CSV' / 'attributes' / 'Basin_Attributes.csv'
SAIDA = HSPF / 'modelo' / 'saidas' / 'primeira_simulacao'
N_POR_QUARTIL = 3
ATRIBUTOS = ['Gauge-ID', 'Name', 'Lat', 'Lon', 'State', 'WSHDBDSqKM', 'TOT_ELEV_MEAN',
             'TOT_BASIN_SLOPE', 'TOT_FOREST_2011', 'TOT_DEVELOPED_2011', 'TOT_WBM_SNW',
             'TOT_WBM_PPT', 'TOT_WBM_RUN', 'TOT_WBM_PET', 'TOT_BFI']


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    lista = pd.read_csv(E1 / 'e1_08_lista_final_vazao.csv')
    attr = pd.read_csv(ATTR)
    cand = lista[(lista['incluir'] == True)  # noqa: E712
                 & lista['fonte'].astype(str).str.startswith('mesmo posto')
                 & (lista['frac_calendario'] >= 0.95)
                 & (lista['marcar_revisao_negativos'] != True)]  # noqa: E712
    cand = cand.merge(attr[ATRIBUTOS], on='Gauge-ID')
    cand = cand[(cand['WSHDBDSqKM'] >= 100) & (cand['WSHDBDSqKM'] <= 5000)].copy()
    print(f'candidatas: {len(cand)}')
    cand['quartil_neve'] = pd.qcut(cand['TOT_WBM_SNW'].rank(method='first'), 4, labels=False)
    sel = pd.concat([g.sample(min(N_POR_QUARTIL, len(g)), random_state=0)
                     for _, g in cand.groupby('quartil_neve')], ignore_index=True)

    postos = pd.read_csv(E2 / 'e2_03_postos.csv')
    meta = json.loads((E2 / 'e2_03_metadados.json').read_text(encoding='utf-8'))
    idx = postos.set_index('Gauge-ID').loc[sel['Gauge-ID'], 'indice'].to_numpy()
    forc = np.load(E2 / 'e2_03_forcantes_hspf.npy', mmap_mode='r')
    x = np.ascontiguousarray(forc[idx]).astype(np.float32)          # [bacia, dia, var]
    datas = pd.date_range(meta['data_inicio'], meta['data_fim'], freq='D')
    assert x.shape[1] == len(datas) == meta['n_dias']
    assert np.isfinite(x).all()

    ids = sel['Gauge-ID'].tolist()
    q = pd.read_parquet(E1 / 'e1_07_vazao_diaria.parquet',
                        columns=['Gauge-ID', 'data', 'q_mm_dia', 'estimado'],
                        filters=[('Gauge-ID', 'in', ids)])
    q['data'] = pd.to_datetime(q['data'])
    qmat = (q.pivot(index='data', columns='Gauge-ID', values='q_mm_dia')
             .reindex(index=datas, columns=ids).to_numpy(np.float32).T)   # [bacia, dia]
    est = (q.pivot(index='data', columns='Gauge-ID', values='estimado')
            .reindex(index=datas, columns=ids).fillna(0).to_numpy(np.int8).T)

    np.savez_compressed(SAIDA / 'bacias_teste.npz', x=x, q_obs=qmat, estimado=est,
                        variaveis=np.array(meta['variaveis']), ids=np.array(ids),
                        datas=np.array(datas.strftime('%Y-%m-%d'), dtype='U10'))
    sel[ATRIBUTOS + ['quartil_neve', 'dias_com_vazao']].to_csv(
        SAIDA / 'bacias_teste.csv', index=False, encoding='utf-8')
    print('variaveis:', meta['variaveis'], meta['unidades'])
    print(sel[['Gauge-ID', 'State', 'WSHDBDSqKM', 'TOT_ELEV_MEAN', 'TOT_WBM_SNW',
               'TOT_FOREST_2011']].to_string(index=False))
    print('dias com vazao por bacia:', np.isfinite(qmat).sum(1).tolist())
    print(f'gravado em {SAIDA}')


if __name__ == '__main__':
    main()
