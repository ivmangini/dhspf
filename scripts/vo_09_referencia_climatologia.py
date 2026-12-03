r"""
vo_09_referencia_climatologia.py — Projeto dHSPF, frente "vazão observada como entrada"
(diagnóstico do M3, 2026-11-28; claude/dhspf_log_n_vazao_obs.md)

Referências simples para o NO3 no teste (2008-01-01..2017-12-31), calculadas SÓ com o
período de treino (1981-01-01..2007-12-31), para julgar o M3, o A2 e a LSTM de NO3:
  R0  média do treino de cada bacia (constante)
  R1  climatologia mensal do treino de cada bacia (média por mês do ano; mês sem
      amostra no treino -> média da bacia)
Métricas no teste, nos dias com amostra (todas as amostras, e só dias com vazão
observada, Q_MARCA = 0, avaliação principal da D30): pares, RMSE, Pearson global,
NSE por bacia (bacias com >= 20 amostras no teste), mediana.

Também grava, para as análises seguintes (sem reler o pickle de 1,35 GB):
  no3_mgNL.npy [911, 16071] float32 (NaN sem amostra; mesmo alvo do pickle vo_06)
  q_marca.npy  [911, 16071] uint8  (0 obs., 1 interp., 2 LSTM, 3 sem valor; 255 = NaN)
  r0_media_treino.npy [911], r1_clim_mensal_treino.npy [911, 12]

SOMENTE LEITURA do pickle; saída numa pasta nova (recusa sobrescrever).
Entrada: modelo/saidas/n_vazao_obs/vo_06_pickle/iwand_nitrogen_vo.pkl
Saída:   modelo/saidas/n_vazao_obs/vo_09_climatologia/

Rodar no PC (~3 GB de RAM livre):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\vo_09_referencia_climatologia.py
"""

import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos e períodos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PICKLE = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_06_pickle", "iwand_nitrogen_vo.pkl")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_09_climatologia")
INICIO_DADOS = "1980-01-01"
TREINO = ("1981-01-01", "2007-12-31")
TESTE = ("2008-01-01", "2017-12-31")
I_NO3 = 1          # coluna do NO3 no alvo [q_mm_dia, NO3_mgNL]
I_MARCA = 19       # Q_MARCA nas forçantes (vo_06)
MIN_AMOSTRAS = 20
# -------------------------------------------------------------------


def nse_por_bacia(sim, obs, mask):
    out = []
    for j in range(obs.shape[1]):
        k = mask[:, j]
        if k.sum() >= MIN_AMOSTRAS and obs[k, j].std() > 0:
            o = obs[k, j]
            out.append(1 - np.sum((sim[k, j] - o) ** 2) / np.sum((o - o.mean()) ** 2))
    return np.array(out)


def resumo(nome, sim, obs, mask):
    m = mask & np.isfinite(sim) & np.isfinite(obs)
    nse = nse_por_bacia(sim, obs, m)
    d = {"pares": int(m.sum()),
         "rmse_mgL": float(np.sqrt(np.mean((sim[m] - obs[m]) ** 2))),
         "pearson": float(np.corrcoef(sim[m], obs[m])[0, 1]),
         "bacias_nse": int(nse.size),
         "nse_mediana": float(np.median(nse)),
         "nse_p25": float(np.percentile(nse, 25)),
         "nse_p75": float(np.percentile(nse, 75))}
    print(f"{nome:40s} pares {d['pares']:>7,}  RMSE {d['rmse_mgL']:.3f}  Pearson {d['pearson']:.3f}  "
          f"NSE mediano {d['nse_mediana']:.3f} ({d['bacias_nse']} bacias)")
    return d


def main():
    if os.path.exists(SAIDA):
        sys.exit(f"ERRO: pasta de saída já existe (não sobrescrevo): {SAIDA}")
    with open(PICKLE, "rb") as f:
        forc, tgt, _ = pickle.load(f)
    nb, nt = tgt.shape[0], tgt.shape[1]
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")
    no3 = tgt[:, :, I_NO3].astype(np.float32)            # [bacia, dia]
    marca_f = forc[:, :, I_MARCA]
    marca = np.where(np.isfinite(marca_f), marca_f, 255).astype(np.uint8)
    del forc, tgt
    print(f"pickle: {nb} bacias x {nt} dias ({datas[0].date()}..{datas[-1].date()}); "
          f"NO3 com valor: {int(np.isfinite(no3).sum()):,}")

    it = (datas >= TREINO[0]) & (datas <= TREINO[1])
    iv = (datas >= TESTE[0]) & (datas <= TESTE[1])
    mes = datas.month.values
    tr = no3[:, it]
    r0 = np.nanmean(np.where(np.isfinite(tr), tr, np.nan), axis=1)    # [bacia]
    r1 = np.full((nb, 12), np.nan, dtype=np.float64)
    for m in range(1, 13):
        sel = tr[:, mes[it] == m]
        with np.errstate(all="ignore"):
            r1[:, m - 1] = np.nanmean(sel, axis=1)
    n_vazio = int((~np.isfinite(r1) & np.isfinite(r0)[:, None]).sum())
    r1 = np.where(np.isfinite(r1), r1, r0[:, None])
    print(f"bacias sem NO3 no treino: {int((~np.isfinite(r0)).sum())}; "
          f"bacia-mês sem amostra no treino (preenchido com a média da bacia): {n_vazio}")

    obs = no3[:, iv].T                                    # [dia, bacia]
    mk_all = np.isfinite(obs)
    mk_obs = mk_all & (marca[:, iv].T == 0)
    sim0 = np.repeat(r0[None, :], obs.shape[0], axis=0)
    sim1 = r1[:, mes[iv] - 1].T
    res = {}
    for rot, mk in [("todas as amostras", mk_all), ("só vazão observada (marca 0)", mk_obs)]:
        print(f"--- {rot}")
        res[rot] = {"R0_media_treino": resumo("R0 média do treino", sim0, obs, mk),
                    "R1_clim_mensal_treino": resumo("R1 climatologia mensal do treino", sim1, obs, mk)}

    os.makedirs(SAIDA)
    np.save(os.path.join(SAIDA, "no3_mgNL.npy"), no3)
    np.save(os.path.join(SAIDA, "q_marca.npy"), marca)
    np.save(os.path.join(SAIDA, "r0_media_treino.npy"), r0)
    np.save(os.path.join(SAIDA, "r1_clim_mensal_treino.npy"), r1)
    meta = {"criado": datetime.now().isoformat(timespec="seconds"), "pickle": PICKLE,
            "treino": TREINO, "teste": TESTE, "min_amostras_nse": MIN_AMOSTRAS,
            "inicio_dados": INICIO_DADOS, "resultados": res}
    with open(os.path.join(SAIDA, "vo_09_resumo.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"CONCLUIDO: {SAIDA}")


if __name__ == "__main__":
    main()
