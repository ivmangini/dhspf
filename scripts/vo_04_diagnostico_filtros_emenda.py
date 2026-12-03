r"""
vo_04_diagnostico_filtros_emenda.py — Projeto dHSPF, frente "vazão observada como entrada"
(passo 3, diagnóstico; decisão "opção 1: medir antes de corrigir"; 2026-11-23)

Perguntas:
  (a) Que BFI dois filtros de referência dão sobre a vazão do IWAND e como se comparam ao
      atributo TOT_BFI (grid de Wolock 2003, método do Institute of Hydrology)?
  (b) Quanto as emendas observada↔LSTM distorcem a partição? Teste CONTROLADO: em cada bacia
      com um trecho longo todo observado, um bloco de BLOCO_ANOS no meio do trecho é trocado
      pela LSTM (vo_02) e os filtros rodam nas duas versões (O = observada; S = com bloco LSTM).
      Mede-se: BFI dentro do bloco (S × O) e BFI nos DEPOIS_ANOS seguintes ao bloco (S × O),
      que é o efeito propagado da emenda.

Filtros (fórmulas conferidas em fonte; ver claude/dhspf_avaliacao_vazao_obs.md):
  IH  — Institute of Hydrology (1980), como no programa BFI (Wahl e Wahl 1988; base do TOT_BFI):
        mínimos de blocos contínuos de N=5 dias; ponto de virada se f·mín ≤ mínimos vizinhos
        (f=0,9); interpolação log-linear entre pontos de virada (como no bfi() do USGS DVstats);
        base = min(interpolada, Q); NaN antes do 1º e depois do último ponto de virada.
        Zeros: piso Q_PISO antes do log (escolha deste script; o DVstats usa 10^-2,5 em ft³/s).
  LH  — Lyne e Hollick (1979): q_k = a·q_{k-1} + (1+a)/2·(y_k − y_{k-1}), a=0,925, 3 passadas
        (ida, volta, ida; Nathan e McMahon 1990); em cada passada o rápido é limitado a [0, y].
        Implementação desta versão (a verificar contra Ladson et al. 2013): sem reflexão das pontas;
        valor inicial do rápido = 0.

SOMENTE LEITURA das entradas; saídas numa pasta nova.
Entradas:
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/q_preenchida_mm_dia.npy, q_marca.npy
  modelo/saidas/n_vazao_obs/vo_02_sim_lstm_ep300/sim/streamflow.npy    (início 1980-12-31)
  dados/02_modelo_input/iwand_nitrogen.pkl (só attributes: TOT_BFI); metadados_pickle.json
Saídas:
  modelo/saidas/n_vazao_obs/vo_04_diagnostico_filtros/vo_04_por_bacia.csv, vo_04_resumo.txt

Rodar no PC:  cd C:\Users\Ivan\Desktop\HSPF  &&  python scripts\vo_04_diagnostico_filtros_emenda.py
"""

import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos e parâmetros (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VO3 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_03_vazao_preenchida")
LSTM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_02_sim_lstm_ep300", "sim",
                    "streamflow.npy")
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
META = os.path.join(RAIZ, "dados", "02_modelo_input", "metadados_pickle.json")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_04_diagnostico_filtros")
INICIO_DADOS = "1980-01-01"
INICIO_LSTM = "1980-12-31"
IH_N, IH_F, Q_PISO = 5, 0.9, 1e-4        # mm/dia
LH_A, LH_PASSADAS = 0.925, 3
ANTES_ANOS, BLOCO_ANOS, DEPOIS_ANOS = 2, 2, 2   # trecho observado mínimo = 6 anos
# ---------------------------------------------------------------------


def filtro_ih(q, n=IH_N, f=IH_F, piso=Q_PISO):
    """q: 1-D sem NaN. Devolve base (NaN fora dos pontos de virada)."""
    nt = q.size
    nb = nt // n
    blocos = q[:nb * n].reshape(nb, n)
    pos = np.argmin(blocos, axis=1) + np.arange(nb) * n
    mins = q[pos]
    tp = np.zeros(nb, dtype=bool)
    if nb >= 3:
        viz = np.minimum(mins[:-2], mins[2:])
        tp[1:-1] = f * mins[1:-1] <= viz
    base = np.full(nt, np.nan)
    pt = pos[tp]
    if pt.size >= 2:
        lv = np.log(np.maximum(q[pt], piso))
        x = np.arange(pt[0], pt[-1] + 1)
        base[x] = np.minimum(np.exp(np.interp(x, pt, lv)), q[x])
    return base


def filtro_lh(Q, a=LH_A, passadas=LH_PASSADAS):
    """Q: [bacia, dia] sem NaN. Devolve base [bacia, dia]. Vetorizado nas bacias."""
    y = Q.astype(np.float64).copy()
    for p in range(passadas):
        if p % 2 == 1:
            y = y[:, ::-1]
        quick = np.zeros(y.shape[0])
        base = np.empty_like(y)
        base[:, 0] = y[:, 0]
        for k in range(1, y.shape[1]):
            quick = a * quick + 0.5 * (1 + a) * (y[:, k] - y[:, k - 1])
            quick = np.clip(quick, 0.0, y[:, k])
            base[:, k] = y[:, k] - quick
        y = base[:, ::-1] if p % 2 == 1 else base
    return y


def bfi(base, q, sel):
    m = sel & np.isfinite(base)
    s = q[m].sum()
    return float(base[m].sum() / s) if m.any() and s > 0 else np.nan


def trecho_teste(marca, i0, n_antes, n_bloco, n_depois):
    """Primeiro trecho contínuo (marca 0/1) com n_antes+n_bloco+n_depois dias. Devolve (início do bloco) ou None."""
    ok = np.isin(marca, (0, 1))
    ok[:i0] = False
    L = n_antes + n_bloco + n_depois
    d = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
    ini, fim = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for a, b in zip(ini, fim):
        if b - a >= L:
            meio = a + (b - a - L) // 2          # centra o teste no trecho
            return meio + n_antes
    return None


def main():
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"[ERRO] Pasta de saída já existe e não está vazia: {SAIDA}")
    for p in (os.path.join(VO3, "q_preenchida_mm_dia.npy"), os.path.join(VO3, "q_marca.npy"),
              LSTM, PICKLE, META):
        if not os.path.exists(p):
            sys.exit(f"[ERRO] Arquivo não encontrado: {p}")
    os.makedirs(SAIDA, exist_ok=True)
    log = []

    def p(m=""):
        print(m, flush=True)
        log.append(m)

    p(f"vo_04_diagnostico_filtros_emenda.py — {datetime.now().isoformat(timespec='seconds')}")
    q = np.load(os.path.join(VO3, "q_preenchida_mm_dia.npy")).astype(np.float64)
    marca = np.load(os.path.join(VO3, "q_marca.npy"))
    nb, nt = q.shape
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")
    i0 = datas.get_loc(pd.Timestamp(INICIO_LSTM))
    if not np.all(np.isfinite(q[:, i0:])):
        sys.exit("[ERRO] série preenchida com NaN depois de 1980-12-31.")
    lstm = np.load(LSTM)
    lstm = lstm[..., 0] if lstm.ndim == 3 else lstm
    ql = np.full((nb, nt), np.nan)
    ql[:, i0:] = np.clip(lstm.T, 0, None)

    with open(META, encoding="utf-8") as f:
        nomes = json.load(f)["attributes"]["variaveis"]
    with open(PICKLE, "rb") as f:
        _fo, _tg, attr = pickle.load(f)
    del _fo, _tg
    tot_bfi = attr[:, nomes.index("TOT_BFI")].astype(np.float64) / 100.0   # % -> fração
    p(f"TOT_BFI (fração): mediana {np.median(tot_bfi):.3f}; p10 {np.percentile(tot_bfi, 10):.3f}; "
      f"p90 {np.percentile(tot_bfi, 90):.3f}")

    # versão S: bloco LSTM no meio de um trecho observado
    na, nbk, nd = int(365.25 * ANTES_ANOS), int(365.25 * BLOCO_ANOS), int(365.25 * DEPOIS_ANOS)
    ini_bloco = np.array([trecho_teste(marca[i], i0, na, nbk, nd) or -1 for i in range(nb)])
    tem = ini_bloco >= 0
    p(f"Bacias com trecho observado ≥ {ANTES_ANOS + BLOCO_ANOS + DEPOIS_ANOS} anos (teste de emenda): "
      f"{int(tem.sum())}")
    qS = q.copy()
    for i in np.flatnonzero(tem):
        s = slice(ini_bloco[i], ini_bloco[i] + nbk)
        qS[i, s] = ql[i, s]

    Q, QS = q[:, i0:], qS[:, i0:]
    obs = marca[:, i0:] == 0
    p("Rodando LH (vetorizado)...")
    bLH, bLHs = filtro_lh(Q), filtro_lh(QS)
    p("Rodando IH...")
    bIH = np.vstack([filtro_ih(Q[i]) for i in range(nb)])
    bIHs = np.vstack([filtro_ih(QS[i]) for i in range(nb)])

    linhas = []
    for i in range(nb):
        lin = {"idx": i, "TOT_BFI": tot_bfi[i],
               "frac_lstm": float((marca[i, i0:] == 2).mean())}
        tudo = np.ones(Q.shape[1], dtype=bool)
        for nome, b in (("IH", bIH), ("LH", bLH)):
            lin[f"BFI_{nome}_tudo"] = bfi(b[i], Q[i], tudo)
            lin[f"BFI_{nome}_obs"] = bfi(b[i], Q[i], obs[i])
        if tem[i]:
            k = ini_bloco[i] - i0
            blo = np.zeros(Q.shape[1], dtype=bool); blo[k:k + nbk] = True
            dep = np.zeros(Q.shape[1], dtype=bool); dep[k + nbk:k + nbk + nd] = True
            lin["bloco_inicio"] = str(datas[ini_bloco[i]].date())
            for nome, b, bs in (("IH", bIH, bIHs), ("LH", bLH, bLHs)):
                lin[f"{nome}_bloco_O"] = bfi(b[i], Q[i], blo)
                lin[f"{nome}_bloco_S"] = bfi(bs[i], QS[i], blo)
                lin[f"{nome}_depois_O"] = bfi(b[i], Q[i], dep)
                lin[f"{nome}_depois_S"] = bfi(bs[i], QS[i], dep)
                # erro diário relativo da base nos 90 dias após a emenda de saída
                d90 = slice(k + nbk, k + nbk + 90)
                bo, bsv = b[i, d90], bs[i, d90]
                mm = np.isfinite(bo) & np.isfinite(bsv) & (bo > 0)
                lin[f"{nome}_d90_erro_rel_med"] = float(np.median(np.abs(bsv[mm] - bo[mm]) / bo[mm])) if mm.any() else np.nan
        linhas.append(lin)
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(SAIDA, "vo_04_por_bacia.csv"), index=False)

    def q3(x):
        x = pd.Series(x).dropna()
        return f"mediana {x.median():.3f} (p10 {x.quantile(.1):.3f}; p90 {x.quantile(.9):.3f}; n={len(x)})"

    p("")
    p("=== (a) BFI dos filtros × TOT_BFI (série preenchida desde 1980-12-31) ===")
    for nome in ("IH", "LH"):
        p(f"BFI_{nome} (todos os dias): {q3(df[f'BFI_{nome}_tudo'])}")
        p(f"BFI_{nome} (só dias observados): {q3(df[f'BFI_{nome}_obs'])}")
        d = df[f"BFI_{nome}_obs"] - df["TOT_BFI"]
        r = df[[f"BFI_{nome}_obs", "TOT_BFI"]].dropna().corr(method="spearman").iloc[0, 1]
        p(f"   BFI_{nome}_obs − TOT_BFI: {q3(d)}; Spearman {r:.3f}")
    p(f"Referência dHSPF v2 (D28): BFI mediano 0,755")

    p("")
    p(f"=== (b) Teste de emenda: bloco de {BLOCO_ANOS} anos trocado pela LSTM ===")
    s = df[df["bloco_inicio"].notna()] if "bloco_inicio" in df else df.iloc[0:0]
    for nome in ("IH", "LH"):
        if len(s) == 0:
            break
        p(f"[{nome}] BFI no bloco: O {q3(s[f'{nome}_bloco_O'])}")
        p(f"[{nome}] BFI no bloco: S {q3(s[f'{nome}_bloco_S'])}")
        p(f"[{nome}] S − O no bloco: {q3(s[f'{nome}_bloco_S'] - s[f'{nome}_bloco_O'])}")
        p(f"[{nome}] S − O nos {DEPOIS_ANOS} anos seguintes (dias observados): "
          f"{q3(s[f'{nome}_depois_S'] - s[f'{nome}_depois_O'])}")
        p(f"[{nome}] erro relativo mediano da base nos 90 d após a emenda: {q3(s[f'{nome}_d90_erro_rel_med'])}")
    p("")
    p(f"Saídas em: {SAIDA}")
    with open(os.path.join(SAIDA, "vo_04_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    p("CONCLUIDO")


if __name__ == "__main__":
    main()
