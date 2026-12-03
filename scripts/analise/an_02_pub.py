"""
an_02_pub.py — métricas de NO3-N no teste espacial (PUB, 5 folds, 3 sementes por modelo).

Projeto: dHSPF — frente vo_ (HspfQobs com vazão USGS observada).
Cada bacia é avaliada com a simulação do fold em que ela foi escondida no treino (folds de
dados/02_modelo_input/folds.npy). Para cada modelo (dHSPF A2 e LSTM, ambos com perda NSE):
  - semente 1, 2 e 3;
  - média por bacia das 3 sementes (média das métricas);
  - conjunto: métricas da simulação média das 3 sementes.
Referência: concentração constante = mediana das médias de treino das bacias dos OUTROS folds.
Bacias: >= 20 amostras no teste 2008–2017 (o NO3 da própria bacia não foi usado no treino).

Uso:
  python scripts/analise/an_02_pub.py [--raiz <raiz do projeto>] [--saida <pasta>]
Saídas (em --saida):
  an_02_pub_tabela.csv     medianas por bacia
  an_02_pub_por_bacia.csv  métricas de cada bacia
Detalhes das entradas e das convenções em an_comum.py.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from an_comum import argumentos, carregar_base, carregar_sim, metricas, resumo

# prefixo das pastas por semente; a pasta de cada fold é vo_07_<prefixo><fold> (fold = 0..4)
SEMENTES = {
    'dHSPF A2': ['A2_nse_f', 'A2v_s2_f', 'A2v_s3_f'],     # s1 laço no tempo; s2, s3 PQUAL vetorizado
    'LSTM': ['LSTM_nse_f', 'LSTMn_s2_f', 'LSTMn_s3_f'],
}


def sim_pub(raiz, prefixo, folds, forma):
    s = np.full(forma, np.nan, dtype=np.float32)
    for k in range(5):
        s[:, folds == k] = carregar_sim(raiz, f'vo_07_{prefixo}{k}')[:, folds == k]
    return s


def main():
    a = argumentos(__doc__.splitlines()[1])
    b = carregar_base(a.raiz)
    obs, q, r0, folds, ches = b['obs'], b['q'], b['r0'], b['folds'], b['ches']
    todas = np.ones(obs.shape[1], dtype=bool)

    linhas, por_bacia = [], {'Gauge-ID': b['meta']['Gauge-ID'], 'fold': folds, 'chesapeake': ches}
    medias = {}
    for modelo, prefixos in SEMENTES.items():
        sims = [sim_pub(a.raiz, p, folds, obs.shape) for p in prefixos]
        ms = [metricas(s, obs, q) for s in sims]
        res = [resumo(f'{modelo} semente {i + 1}', r, todas, ches) for i, r in enumerate(ms)]
        linhas += res
        for i, r in enumerate(ms):
            por_bacia.update({f'{k} | {modelo} s{i + 1}': v for k, v in r.items()})
        # linha "média das 3 sementes" = média das MEDIANAS de cada semente (como na tabela apresentada),
        # com a faixa mín–máx do NSE entre as sementes
        num = [k for k in res[0] if k not in ('modelo', 'n_bacias')]
        lin = {'modelo': f'{modelo} média das medianas das 3 sementes', 'n_bacias': res[0]['n_bacias'],
               **{k: np.mean([r_[k] for r_ in res]) for k in num}}
        lin['NSE mín–máx entre sementes'] = f"{min(r_['NSE'] for r_ in res):.2f} a {max(r_['NSE'] for r_ in res):.2f}"
        linhas.append(lin)
        media = {k: np.nanmean(np.stack([r[k] for r in ms]), 0) for k in ms[0]}   # média por bacia (para o Wilcoxon)
        conj = metricas(np.nanmean(np.stack(sims), 0), obs, q)
        linhas.append(resumo(f'{modelo} conjunto (sim. média)', conj, todas, ches))
        por_bacia.update({f'{k} | {modelo} conjunto': v for k, v in conj.items()})
        linhas[-1]['dias com amostra e C sim <= 0 (por semente)'] = str([int((s[np.isfinite(obs)] <= 0).sum()) for s in sims])
        medias[modelo] = media

    c = np.array([np.nanmedian(r0[folds != folds[j]]) for j in range(obs.shape[1])])
    linhas.append(resumo('Ref.: constante global (outros folds)', metricas(np.tile(c, (obs.shape[0], 1)), obs, q), todas, ches))

    t = pd.DataFrame(linhas)
    pd.set_option('display.width', 220)
    print(t.round(3).to_string(index=False))
    x, y = medias['dHSPF A2']['nse'], medias['LSTM']['nse']
    v = np.isfinite(x) & np.isfinite(y)
    print(f'Wilcoxon (NSE médio das sementes, A2 x LSTM, {v.sum()} bacias): p = {wilcoxon(x[v], y[v]).pvalue:.2f}')
    t.to_csv(a.saida / 'an_02_pub_tabela.csv', index=False)
    pd.DataFrame(por_bacia).to_csv(a.saida / 'an_02_pub_por_bacia.csv', index=False)
    print('tabelas gravadas em', a.saida)


if __name__ == '__main__':
    main()
