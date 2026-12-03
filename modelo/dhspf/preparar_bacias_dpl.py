"""Prepara o conjunto de bacias para o primeiro treino dPL (vazao) do dHSPF.

Roda no ambiente dhspf-dados (pyarrow). So LE HSPF\\dados\\; grava em
HSPF\\modelo\\saidas\\dpl_vazao\\dados_dpl.npz e bacias_dpl.csv.

Selecao (escolha do assistente, primeiro teste de regionalizacao):
  - lista final da E1 (incluir = True), sem marca de vazao negativa;
  - area IWAND (WSHDBDSqKM) entre 50 e 10.000 km2 (bacia lumped com HU gama);
  - >= 70% dos dias com vazao em 1980-10-01..2002-09-30 (treino) e
    >= 70% em 2003-10-01..2023-09-30 (validacao temporal);
  - sorteio de ate N_BACIAS (semente 0); divisao espacial 75% treino /
    25% teste (bacias nunca vistas no treino), semente 1.
Atributos de entrada da rede: os TOT_* (bacia inteira) + Lat, Lon, area.
Excluidos: identificadores, Group, atributos do trecho (CAT_*, STR_*) e,
em particular, STR_QE_* (vazao media do EROM ajustada com dados de posto:
vazamento do alvo). Atributos muito assimetricos entram como log10(x + 1).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HSPF = Path(__file__).resolve().parents[2]
DADOS = HSPF / 'dados'
E1 = DADOS / '01_intermediarios' / 'e1_vazao'
E2 = DADOS / '01_intermediarios' / 'e2_clima'
ATTR = DADOS / '00_brutos' / 'iwand' / 'IWAND-Nitrogen-CSV' / 'attributes' / 'Basin_Attributes.csv'
SAIDA = HSPF / 'modelo' / 'saidas' / 'dpl_vazao'
N_BACIAS = 200
FRAC_TESTE = 0.25
CAL = ('1980-10-01', '2002-09-30')
VAL = ('2003-10-01', '2023-09-30')
ATRIB = ['Lat', 'Lon', 'WSHDBDSqKM', 'TOT_BASIN_SLOPE', 'TOT_ELEV_MEAN',
         'TOT_WBM_AET', 'TOT_WBM_PET', 'TOT_WBM_PPT', 'TOT_WBM_STO', 'TOT_WBM_SNW',
         'TOT_WBM_RUN', 'TOT_WBM_TAV', 'TOT_CONTACT', 'TOT_BFI', 'TOT_TWI',
         'TOT_NDAMS2010', 'TOT_NID_STORAGE2010', 'TOT_NORM_STORAGE2010', 'TOT_TILES_Early90s',
         'TOT_DEVELOPED_2011', 'TOT_FOREST_2011', 'TOT_AGRICULTURE_2011', 'TOT_WETLANDS_2011',
         'TOT_CORN_2023', 'TOT_SOYBEANS_2023', 'TOT_WINTERWHEAT_2023', 'TOT_ALFALFA_2023',
         'TOT_NONALFALFA_2023', 'TOT_EVI_JAS_2012', 'TOT_POPDENS10', 'TOT_CLAYAVE',
         'TOT_SANDAVE', 'TOT_SILTAVE', 'TOT_KFACT', 'TOT_OM', 'TOT_PERMAVE', 'TOT_ROCKDEP',
         'TOT_AWCAVE', 'TOT_SALINAVE', 'TOT_pH']
LOG10 = ['WSHDBDSqKM', 'TOT_NDAMS2010', 'TOT_NID_STORAGE2010', 'TOT_NORM_STORAGE2010',
         'TOT_POPDENS10', 'TOT_CONTACT']


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    lista = pd.read_csv(E1 / 'e1_08_lista_final_vazao.csv')
    attr = pd.read_csv(ATTR)
    cand = lista[(lista['incluir'] == True)  # noqa: E712
                 & (lista['marcar_revisao_negativos'] != True)][['Gauge-ID', 'fonte']]  # noqa: E712
    cand = cand.merge(attr, on='Gauge-ID')
    cand = cand[(cand['WSHDBDSqKM'] >= 50) & (cand['WSHDBDSqKM'] <= 10000)]
    print(f'apos area: {len(cand)}')

    meta = json.loads((E2 / 'e2_03_metadados.json').read_text(encoding='utf-8'))
    datas = pd.date_range(meta['data_inicio'], meta['data_fim'], freq='D')
    ids = cand['Gauge-ID'].tolist()
    q = pd.read_parquet(E1 / 'e1_07_vazao_diaria.parquet',
                        columns=['Gauge-ID', 'data', 'q_mm_dia'],
                        filters=[('Gauge-ID', 'in', ids)])
    q['data'] = pd.to_datetime(q['data'])
    qmat = (q.pivot(index='data', columns='Gauge-ID', values='q_mm_dia')
             .reindex(index=datas, columns=ids).to_numpy(np.float32).T)
    c = np.asarray((datas >= CAL[0]) & (datas <= CAL[1]))
    v = np.asarray((datas >= VAL[0]) & (datas <= VAL[1]))
    fc = np.isfinite(qmat[:, c]).mean(1)
    fv = np.isfinite(qmat[:, v]).mean(1)
    ok = (fc >= 0.7) & (fv >= 0.7)
    print(f'com >= 70% de vazao nos dois periodos: {ok.sum()}')
    cand = cand[ok].reset_index(drop=True)
    qmat = qmat[ok]
    rng = np.random.default_rng(0)
    n = min(N_BACIAS, len(cand))
    pick = np.sort(rng.choice(len(cand), size=n, replace=False))
    cand = cand.iloc[pick].reset_index(drop=True)
    qmat = qmat[pick]
    rng2 = np.random.default_rng(1)
    teste = np.zeros(n, bool)
    teste[rng2.choice(n, size=int(round(FRAC_TESTE * n)), replace=False)] = True
    cand['conjunto'] = np.where(teste, 'teste', 'treino')

    postos = pd.read_csv(E2 / 'e2_03_postos.csv')
    idx = postos.set_index('Gauge-ID').loc[cand['Gauge-ID'], 'indice'].to_numpy()
    forc = np.load(E2 / 'e2_03_forcantes_hspf.npy', mmap_mode='r')
    x = np.ascontiguousarray(forc[np.sort(idx)]).astype(np.float32)
    x = x[np.argsort(np.argsort(idx))]                      # volta a ordem de cand
    assert np.isfinite(x).all() and x.shape[1] == len(datas)

    A = cand[ATRIB].to_numpy(np.float64)
    for k in LOG10:
        j = ATRIB.index(k)
        A[:, j] = np.log10(np.clip(A[:, j], 0, None) + 1.0)
    falt = np.isnan(A).sum(0)
    if falt.any():
        print('atributos com NaN (preenchidos pela media):',
              {ATRIB[j]: int(falt[j]) for j in np.where(falt)[0]})
    np.savez_compressed(
        SAIDA / 'dados_dpl.npz', x=x, q_obs=qmat, atributos=A.astype(np.float32),
        nomes_atributos=np.array(ATRIB), ids=np.array(cand['Gauge-ID'].tolist()),
        teste=teste, variaveis=np.array(meta['variaveis']),
        datas=np.array(datas.strftime('%Y-%m-%d'), dtype='U10'),
        elev_m=cand['TOT_ELEV_MEAN'].to_numpy(np.float32),
        slope_pct=cand['TOT_BASIN_SLOPE'].to_numpy(np.float32),
        forest_pct=cand['TOT_FOREST_2011'].to_numpy(np.float32))
    cols = ['Gauge-ID', 'conjunto', 'fonte', 'State', 'WSHDBDSqKM', 'Lat', 'Lon',
            'TOT_ELEV_MEAN', 'TOT_WBM_SNW', 'TOT_BFI']
    cand[cols].to_csv(SAIDA / 'bacias_dpl.csv', index=False, encoding='utf-8')
    print(cand.groupby('conjunto').size().to_dict())
    print('estados (FIPS) distintos:', cand['State'].nunique(),
          '| area mediana km2:', round(float(cand['WSHDBDSqKM'].median()), 1))
    print(f'gravado em {SAIDA}')


if __name__ == '__main__':
    main()
