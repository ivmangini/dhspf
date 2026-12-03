r"""
vo_01_diagnostico_lacunas_vazao.py — Projeto dHSPF, frente "vazão observada como entrada"
(passo 1 do plano em claude/dhspf_avaliacao_vazao_obs.md; 2026-11-23)

Objetivo: medir, por bacia e por período (D16-rev), quanto falta na série de vazão observada
do IWAND para que ela possa entrar como forçante de um modelo de nitrato e de um filtro de
vazão de base (que exige série contínua).

SOMENTE LEITURA. Não altera o pickle nem nenhum arquivo de dados.

Entradas:
  dados/02_modelo_input/iwand_nitrogen.pkl      (forcings, target, attributes); target[...,0] = q mm/dia,
                                                 target[...,1] = NO3-N mg/L
  dados/02_modelo_input/mapeamento_indice.csv    idx ↔ Gauge-ID
  dados/02_modelo_input/periodos.json            D16-rev
  dados/01_intermediarios/e7_verificacao_mhpi/e7_01_verificacao_postos_20261123.csv
                                                 tipo (E1a/E1b) e no_produto_MHPI (s/n), por Gauge-ID
Saídas (pasta nova; o script recusa sobrescrever):
  modelo/saidas/n_vazao_obs/vo_01_diagnostico/vo_01_por_bacia_periodo.csv
  modelo/saidas/n_vazao_obs/vo_01_diagnostico/vo_01_lacunas.csv   (uma linha por lacuna interna)
  modelo/saidas/n_vazao_obs/vo_01_diagnostico/vo_01_resumo.txt

Definições (escolhas do script, a validar):
  - "dia com vazão" = target[...,0] finito.
  - Dentro de cada período, a série vai do 1º ao último dia com vazão; NaN antes do 1º = "cabeça",
    depois do último = "cauda", e sequências de NaN entre os dois = "lacunas internas".
  - Classes de lacuna interna (dias): 1, 2–7, 8–30, 31–365, >365.
  - Amostra de NO3 "coberta" = dia com NO3 e com vazão observada no mesmo dia.

Rodar no PC (env dmgb_cuda ou dhspf-dados; precisa de numpy e pandas):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\vo_01_diagnostico_lacunas_vazao.py
Variável de ambiente opcional: HSPF_RAIZ (raiz do projeto; padrão = pasta acima de scripts\).
"""

import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
MAPA = os.path.join(RAIZ, "dados", "02_modelo_input", "mapeamento_indice.csv")
PERIODOS = os.path.join(RAIZ, "dados", "02_modelo_input", "periodos.json")
MHPI = os.path.join(RAIZ, "dados", "01_intermediarios", "e7_verificacao_mhpi",
                    "e7_01_verificacao_postos_20261123.csv")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_01_diagnostico")
INICIO_DADOS = "1980-01-01"
CLASSES = [(1, 1, "1"), (2, 7, "2-7"), (8, 30, "8-30"), (31, 365, "31-365"), (366, 10**9, ">365")]
# ---------------------------------------------------------


def corridas_nan(mask_nan):
    """Devolve lista de (inicio, comprimento) das sequências True em mask_nan (1-D bool)."""
    if mask_nan.size == 0:
        return []
    d = np.diff(np.concatenate(([0], mask_nan.astype(np.int8), [0])))
    ini = np.flatnonzero(d == 1)
    fim = np.flatnonzero(d == -1)
    return list(zip(ini, fim - ini))


def classe(n):
    for lo, hi, nome in CLASSES:
        if lo <= n <= hi:
            return nome
    return "?"


def diagnostico_serie(q, no3, datas):
    """q, no3: 1-D float; datas: DatetimeIndex do mesmo tamanho. Devolve (dict, lista de lacunas)."""
    tem_q = np.isfinite(q)
    tem_n = np.isfinite(no3)
    r = {
        "n_dias": q.size,
        "n_q": int(tem_q.sum()),
        "frac_q": float(tem_q.mean()) if q.size else np.nan,
        "n_q_neg": int((q[tem_q] < 0).sum()),
        "n_q_zero": int((q[tem_q] == 0).sum()),
        "n_no3": int(tem_n.sum()),
        "n_no3_com_q": int((tem_n & tem_q).sum()),
    }
    lac = []
    for nome in [c[2] for c in CLASSES]:
        r[f"lac_n_{nome}"] = 0
        r[f"lac_dias_{nome}"] = 0
        r[f"no3_em_lac_{nome}"] = 0
    if r["n_q"] == 0:
        r.update(primeiro_q="", ultimo_q="", cabeca=q.size, cauda=0, lac_n=0, lac_dias=0,
                 lac_max=0, no3_cabeca=r["n_no3"], no3_cauda=0)
        return r, lac
    idx_q = np.flatnonzero(tem_q)
    i0, i1 = idx_q[0], idx_q[-1]
    r["primeiro_q"] = str(datas[i0].date())
    r["ultimo_q"] = str(datas[i1].date())
    r["cabeca"] = int(i0)
    r["cauda"] = int(q.size - 1 - i1)
    r["no3_cabeca"] = int(tem_n[:i0].sum())
    r["no3_cauda"] = int(tem_n[i1 + 1:].sum())
    interno = ~tem_q[i0:i1 + 1]
    corr = corridas_nan(interno)
    r["lac_n"] = len(corr)
    r["lac_dias"] = int(sum(c for _, c in corr))
    r["lac_max"] = int(max([c for _, c in corr], default=0))
    for ini, comp in corr:
        a = i0 + ini
        nome = classe(comp)
        n_n = int(tem_n[a:a + comp].sum())
        r[f"lac_n_{nome}"] += 1
        r[f"lac_dias_{nome}"] += int(comp)
        r[f"no3_em_lac_{nome}"] += n_n
        lac.append({"inicio": str(datas[a].date()), "dias": int(comp), "classe": nome, "n_no3": n_n})
    return r, lac


def main():
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"[ERRO] A pasta de saída já existe e não está vazia: {SAIDA}\n"
                 "       Renomeie/mova a pasta antiga ou mude SAIDA no script.")
    for p in (PICKLE, MAPA, PERIODOS, MHPI):
        if not os.path.exists(p):
            sys.exit(f"[ERRO] Arquivo de entrada não encontrado: {p}")
    os.makedirs(SAIDA, exist_ok=True)
    log = []

    def p(msg=""):
        print(msg)
        log.append(msg)

    p(f"vo_01_diagnostico_lacunas_vazao.py — {datetime.now().isoformat(timespec='seconds')}")
    p(f"Pickle: {PICKLE} ({os.path.getsize(PICKLE):,} bytes)")

    with open(PICKLE, "rb") as f:
        _forc, target, _attr = pickle.load(f)
    del _forc, _attr
    nb, nt, nv = target.shape
    p(f"target: {target.shape} {target.dtype}")
    if nv < 2:
        sys.exit("[ERRO] target com menos de 2 variáveis (esperado: vazão, NO3).")
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")

    mapa = pd.read_csv(MAPA)
    if len(mapa) != nb or not (mapa["idx"].values == np.arange(nb)).all():
        sys.exit("[ERRO] mapeamento_indice.csv não bate com o número/ordem de bacias do pickle.")
    mhpi = pd.read_csv(MHPI, dtype=str)[["Gauge-ID", "tipo", "no_produto_MHPI"]]
    mapa = mapa.merge(mhpi, on="Gauge-ID", how="left")
    n_sem = int(mapa["tipo"].isna().sum())
    p(f"Bacias: {nb}; sem linha na tabela MHPI: {n_sem}")

    with open(PERIODOS, encoding="utf-8") as f:
        per = json.load(f)
    periodos = {"total": (datas[0], datas[-1])}
    for k in ("treino", "teste", "n_congelado"):
        periodos[k] = (pd.Timestamp(per[k]["inicio"]), pd.Timestamp(per[k]["fim"]))

    linhas, lacunas = [], []
    for nome, (a, b) in periodos.items():
        sel = (datas >= a) & (datas <= b)
        dsel = datas[sel]
        for i in range(nb):
            r, lac = diagnostico_serie(target[i, sel, 0].astype(np.float64),
                                       target[i, sel, 1].astype(np.float64), dsel)
            base = {"idx": i, "Gauge-ID": mapa.at[i, "Gauge-ID"], "tipo": mapa.at[i, "tipo"],
                    "no_produto_MHPI": mapa.at[i, "no_produto_MHPI"], "periodo": nome}
            linhas.append({**base, **r})
            for L in lac:
                lacunas.append({**base, **L})

    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(SAIDA, "vo_01_por_bacia_periodo.csv"), index=False)
    pd.DataFrame(lacunas).to_csv(os.path.join(SAIDA, "vo_01_lacunas.csv"), index=False)

    # ---------------- resumo ----------------
    nomes_c = [c[2] for c in CLASSES]
    for nome in periodos:
        d = df[df["periodo"] == nome]
        p("")
        p(f"=== Período {nome} ({periodos[nome][0].date()} a {periodos[nome][1].date()}) ===")
        for grupo, g in [("todas", d), ("E1a", d[d["tipo"] == "E1a"]), ("E1b", d[d["tipo"] == "E1b"])]:
            if len(g) == 0:
                continue
            fq = g["frac_q"]
            p(f"[{grupo}] n={len(g)}  frac_q mediana {fq.median():.3f} (p10 {fq.quantile(.1):.3f}, "
              f"p90 {fq.quantile(.9):.3f}); sem vazão {int((g['n_q'] == 0).sum())}; "
              f"frac_q ≥0,9 {int((fq >= .9).sum())}; ≥0,5 {int((fq >= .5).sum())}")
            n3 = g["n_no3"].sum()
            if n3 > 0:
                p(f"   NO3: {n3:,} amostras; com vazão no mesmo dia {g['n_no3_com_q'].sum():,} "
                  f"({g['n_no3_com_q'].sum() / n3:.1%}); na cabeça {g['no3_cabeca'].sum():,}; "
                  f"na cauda {g['no3_cauda'].sum():,}")
                partes = [f"{c}: {g[f'no3_em_lac_{c}'].sum():,}" for c in nomes_c]
                p("   NO3 em lacunas internas por classe (dias) — " + "; ".join(partes))
            partes = [f"{c}: {g[f'lac_n_{c}'].sum():,} lac./{g[f'lac_dias_{c}'].sum():,} d"
                      for c in nomes_c]
            p("   Lacunas internas — " + "; ".join(partes))
            p(f"   Bacias com alguma lacuna interna > 30 d: {int((g['lac_max'] > 30).sum())}; "
              f"> 365 d: {int((g['lac_max'] > 365).sum())}")
            p(f"   Dias com vazão negativa: {g['n_q_neg'].sum():,}; zero: {g['n_q_zero'].sum():,} "
              f"(em {int((g['n_q_zero'] > 0).sum())} bacias)")
        if nome != "total":
            d2 = d[d["no_produto_MHPI"].notna()]
            for flag in ("s", "n"):
                g = d2[d2["no_produto_MHPI"] == flag]
                if len(g):
                    p(f"[MHPI={flag}] n={len(g)}  frac_q mediana {g['frac_q'].median():.3f}; "
                      f"NO3 com vazão {g['n_no3_com_q'].sum():,}/{g['n_no3'].sum():,}")

    p("")
    p(f"Saídas em: {SAIDA}")
    with open(os.path.join(SAIDA, "vo_01_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    p("CONCLUIDO")


if __name__ == "__main__":
    main()
