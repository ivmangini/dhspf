"""
vo_18_exportar_vazao.py — exporta a vazão diária usada no modelo de NO3 (frente vo_) num .npz fácil de abrir.

Projeto: dHSPF — frente vo_ (HspfQobs com vazão USGS observada).
Lê o pickle derivado do vo_06 (tupla forcings, target, attributes) e grava, para as 911 bacias:
  gauge_id   [911]           Gauge-ID na ordem do pickle (scripts/analise/bacias_911.csv)
  datas      [16071]         datas diárias 1980-01-01 a 2023-12-31 (texto AAAA-MM-DD)
  q_tot      [911, 16071]    vazão usada pelo modelo (mm/dia): observada, com lacunas preenchidas
  q_marca    [911, 16071]    origem de cada dia: 0 observada, 1 interpolada, 2 LSTM, 3 sem valor
  q_obs      [911, 16071]    vazão observada sem preenchimento (mm/dia; NaN sem dado) = alvo do pickle
Carga de NO3-N (kg-N/ha/dia) = C (mg/L) x Q (mm/dia) x 0,01. Para avaliar carga observada, use só q_marca == 0.

Uso:
  python scripts/vo_18_exportar_vazao.py [--pkl <pickle>] [--saida <arquivo .npz>]
Padrões: pickle em modelo/saidas/n_vazao_obs/vo_06_pickle/iwand_nitrogen_vo.pkl;
         saída em modelo/saidas/n_vazao_obs/vo_18_vazao/vazao_iwand_911.npz.
Conferência: se a simulação do A2_nse existir, compara q_tot no teste (2008–2017) com quickflow + baseflow
salvos por ela (devem ser iguais: o modelo particiona a mesma vazão).
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

RAIZ = os.environ.get('HSPF_RAIZ', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NOMES = ['PREC', 'GATMP', 'DTMPG', 'WINMOV', 'SOLRAD', 'PETINP', 'DEP_N', 'FERTAG_N', 'FERTDEV_N',
         'FIX_N', 'HUMAN_N', 'LVST_N', 'UPTAKE_N', 'SURPLUS_N',
         'Q_TOT', 'Q_RAP_LH', 'Q_BAS_LH', 'Q_RAP_IH', 'Q_BAS_IH', 'Q_MARCA', 'NLOAD']   # ordem do vo_06
INICIO = '1980-01-01'


def main():
    p = argparse.ArgumentParser(description='Exporta a vazão do pickle vo_06 para .npz')
    p.add_argument('--pkl', default=os.path.join(RAIZ, 'modelo', 'saidas', 'n_vazao_obs', 'vo_06_pickle', 'iwand_nitrogen_vo.pkl'))
    p.add_argument('--saida', default=os.path.join(RAIZ, 'modelo', 'saidas', 'n_vazao_obs', 'vo_18_vazao', 'vazao_iwand_911.npz'))
    a = p.parse_args()

    with open(a.pkl, 'rb') as f:
        forc, tgt, _ = pickle.load(f)
    assert forc.shape[2] == len(NOMES), f'pickle com {forc.shape[2]} forçantes; esperado {len(NOMES)}'
    q_tot = forc[:, :, NOMES.index('Q_TOT')].astype(np.float32)
    q_marca = forc[:, :, NOMES.index('Q_MARCA')].astype(np.int8)
    q_obs = tgt[:, :, 0].astype(np.float32)
    datas = pd.date_range(INICIO, periods=forc.shape[1])
    gid = pd.read_csv(os.path.join(RAIZ, 'scripts', 'analise', 'bacias_911.csv'))['Gauge-ID'].values
    assert len(gid) == forc.shape[0]

    print(f'bacias {forc.shape[0]}, dias {forc.shape[1]} ({datas[0].date()} a {datas[-1].date()})')
    print('dias por origem (marca: n):', {int(k): int(v) for k, v in zip(*np.unique(q_marca, return_counts=True))})
    ok = q_marca == 0
    print(f'q_tot = q_obs nos dias observados: dif. máx {np.nanmax(np.abs(q_tot[ok] - q_obs[ok])):.3g} mm/dia')

    sim = glob.glob(os.path.join(RAIZ, 'modelo', 'saidas', 'n_vazao_obs', 'vo_07_A2_nse', 'teste_ep100_*', 'sim'))
    if sim:
        qs = (np.load(os.path.join(sim[0], 'quickflow.npy'))[..., 0] + np.load(os.path.join(sim[0], 'baseflow.npy'))[..., 0]).T
        it = (datas >= '2008-01-01') & (datas <= '2017-12-31')
        print(f'conferência com a simulação A2_nse (teste): dif. máx {np.nanmax(np.abs(q_tot[:, it] - qs)):.3g} mm/dia')

    os.makedirs(os.path.dirname(a.saida), exist_ok=True)
    np.savez_compressed(a.saida, gauge_id=np.array(gid, dtype=str), datas=np.array(datas.strftime('%Y-%m-%d'), dtype='U10'),
                        q_tot=q_tot, q_marca=q_marca, q_obs=q_obs,
                        unidades=np.array('q_tot, q_obs: mm/dia; q_marca: 0 obs, 1 interp, 2 LSTM, 3 sem valor'))
    print(f'gravado {a.saida} ({os.path.getsize(a.saida) / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
