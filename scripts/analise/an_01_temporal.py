"""
an_01_temporal.py — métricas de NO3-N no teste temporal (treino 1981–2007, teste 2008–2017).

Projeto: dHSPF — frente vo_ (HspfQobs com vazão USGS observada).
Compara o dHSPF A2 (perda NSE) com a LSTM pura (perda NSE) e com duas referências de concentração constante:
  - média de treino da própria bacia (supõe o nível da bacia conhecido);
  - mediana global das médias de treino (mesmo valor em todas as bacias).
Bacias: as que têm NO3 no período de treino (r0 finito) e >= 20 amostras no teste.

Uso:
  python scripts/analise/an_01_temporal.py [--raiz <raiz do projeto>] [--saida <pasta>]
Saídas (em --saida):
  an_01_temporal_tabela.csv     medianas por bacia de cada modelo
  an_01_temporal_por_bacia.csv  métricas de cada bacia
Detalhes das entradas e das convenções em an_comum.py.
"""
import numpy as np
import pandas as pd

from an_comum import argumentos, carregar_base, carregar_sim, metricas, resumo

EXPERIMENTOS = {                     # nome na tabela -> pasta em modelo/saidas/n_vazao_obs/
    'dHSPF A2 (perda NSE)': 'vo_07_A2_nse',
    'LSTM (perda NSE)': 'vo_07_LSTM_nse',
}


def main():
    a = argumentos(__doc__.splitlines()[1])
    b = carregar_base(a.raiz)
    obs, q, r0, visto, ches = b['obs'], b['q'], b['r0'], b['visto'], b['ches']

    sims = {nome: carregar_sim(a.raiz, exp) for nome, exp in EXPERIMENTOS.items()}
    sims['Ref.: média de treino da bacia'] = np.tile(r0, (obs.shape[0], 1))
    c_glob = np.nanmedian(r0)
    sims[f'Ref.: constante global ({c_glob:.2f} mg/L)'] = np.full(obs.shape, c_glob)

    linhas, por_bacia = [], {'Gauge-ID': b['meta']['Gauge-ID']}
    for nome, s in sims.items():
        r = metricas(s, obs, q)
        lin = resumo(nome, r, visto, ches)
        lin['dias com amostra e C sim <= 0'] = int((s[np.isfinite(obs)] <= 0).sum())
        linhas.append(lin)
        por_bacia.update({f'{k} | {nome}': v for k, v in r.items()})

    t = pd.DataFrame(linhas)
    pd.set_option('display.width', 220)
    print(t.round(3).to_string(index=False))
    t.to_csv(a.saida / 'an_01_temporal_tabela.csv', index=False)
    pd.DataFrame(por_bacia).to_csv(a.saida / 'an_01_temporal_por_bacia.csv', index=False)
    print('tabelas gravadas em', a.saida)


if __name__ == '__main__':
    main()
