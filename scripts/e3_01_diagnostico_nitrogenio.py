"""
e3_01_diagnostico_nitrogenio.py — Etapa E3 (forçantes de N), passo 1 (diagnóstico; não altera nada).

O QUE FAZ
  Lê as 8 forçantes anuais de N do IWAND (gTREND-Nitrogen, média na bacia, kg-N/ha/ano
  segundo a Tabela 4 de Chang et al. 2026) para os 1.877 postos e:
    1. confere o calendário (44 anos, 1980–2023, datados em 1º de janeiro) e NaN;
    2. estatísticas por variável: min, percentis, max, nº de negativos e de zeros;
    3. detalha os valores negativos: posto, variável, anos e tamanho;
    4. testa o balanço: SURPLUS_N = DEP + FERTAG + FERTDEV + FIX + HUMAN + LVST − UPTAKE
       (relação observada num posto de teste; aqui conferida em todos); mostra o resíduo;
    5. confere se 2018–2023 repetem exatamente 2017 (o artigo diz que sim);
    6. por posto: entrada total média, SURPLUS médio e tendência 1980–2017.
  Unidades: o script NÃO converte nada; só mostra valores.

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/nitrogen_forcings/Nitrogen_<ID>.csv
SAÍDA    dados/01_intermediarios/e3_nitrogenio/e3_01_estatisticas_variaveis.csv
         dados/01_intermediarios/e3_nitrogenio/e3_01_negativos.csv
         dados/01_intermediarios/e3_nitrogenio/e3_01_resumo_por_posto.csv
         docs/logs/e3_01_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e3_01_diagnostico_nitrogenio.py
"""
from datetime import datetime

import numpy as np
import pandas as pd

import config

VARS = ["DEP_N", "FERTAG_N", "FERTDEV_N", "FIX_N", "HUMAN_N", "LVST_N", "UPTAKE_N", "SURPLUS_N"]
ENTRADAS = ["DEP_N", "FERTAG_N", "FERTDEV_N", "FIX_N", "HUMAN_N", "LVST_N"]
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def main():
    msg(f"e3_01_diagnostico_nitrogenio.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    arqs = sorted((config.IWAND_CSV / "nitrogen_forcings").glob("Nitrogen_*.csv"))
    msg(f"Arquivos de N (.csv): {len(arqs)}")
    anos_esperados = pd.date_range("1980-01-01", "2023-01-01", freq="YS")

    tudo, neg, resumo, problemas = [], [], [], []
    for i, arq in enumerate(arqs, 1):
        gid = arq.stem[len("Nitrogen_"):]
        df = pd.read_csv(arq, parse_dates=["Date"])
        if list(df.columns) != ["Date"] + VARS:
            problemas.append(f"{gid}: colunas {list(df.columns)}")
            continue
        if not df["Date"].reset_index(drop=True).equals(pd.Series(anos_esperados)):
            problemas.append(f"{gid}: calendário diferente ({len(df)} linhas)")
        if df[VARS].isna().any().any():
            problemas.append(f"{gid}: NaN")
        df["ano"] = df["Date"].dt.year
        df.insert(0, "Gauge-ID", gid)
        tudo.append(df)
        for v in VARS:
            m = df[v] < 0
            for _, r in df[m].iterrows():
                neg.append({"Gauge-ID": gid, "variavel": v, "ano": int(r["ano"]), "valor": r[v]})
        residuo = df[ENTRADAS].sum(axis=1) - df["UPTAKE_N"] - df["SURPLUS_N"]
        pos = df[df["ano"] <= 2017]
        tend = np.polyfit(pos["ano"], pos[ENTRADAS].sum(axis=1), 1)[0] if len(pos) > 2 else np.nan
        base = df.loc[df["ano"] == 2017, VARS].to_numpy()
        depois = df.loc[df["ano"] > 2017, VARS].to_numpy()
        resumo.append({
            "Gauge-ID": gid,
            "entrada_total_media": df[ENTRADAS].sum(axis=1).mean(),
            "uptake_medio": df["UPTAKE_N"].mean(), "surplus_medio": df["SURPLUS_N"].mean(),
            "tendencia_entrada_1980_2017_por_ano": tend,
            "residuo_balanco_max_abs": residuo.abs().max(),
            "anos_com_negativo": int((df[VARS] < 0).any(axis=1).sum()),
            "2018_2023_iguais_a_2017": bool(len(base) == 1 and np.array_equal(depois, np.repeat(base, len(depois), 0))),
        })
        if i % 200 == 0 or i == len(arqs):
            print(f"\r  lidos {i}/{len(arqs)}", end="", flush=True)
    print()

    msg(f"\n[1] CALENDÁRIO E FORMATO: problemas em {len(problemas)} arquivos")
    for p in problemas[:20]:
        msg(f"  {p}")

    T = pd.concat(tudo, ignore_index=True)
    E = pd.DataFrame([{
        "variavel": v, "min": T[v].min(), "p1": T[v].quantile(.01), "p50": T[v].median(),
        "p99": T[v].quantile(.99), "max": T[v].max(), "media": T[v].mean(),
        "n_negativos": int((T[v] < 0).sum()), "n_zeros": int((T[v] == 0).sum()),
        "postos_com_negativo": int(T.loc[T[v] < 0, "Gauge-ID"].nunique()),
    } for v in VARS])
    pd.set_option("display.width", 220)
    msg(f"\n[2] ESTATÍSTICAS POR VARIÁVEL ({T['Gauge-ID'].nunique()} postos × {T['ano'].nunique()} anos; "
        f"unidade declarada: kg-N/ha/ano)")
    msg(E.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    N = pd.DataFrame(neg)
    msg(f"\n[3] VALORES NEGATIVOS: {len(N)} (posto, variável, ano) em "
        f"{N['Gauge-ID'].nunique() if len(N) else 0} postos")
    if len(N):
        g = N.groupby(["Gauge-ID", "variavel"]).agg(anos=("ano", lambda s: f"{s.min()}–{s.max()} ({len(s)})"),
                                                   min=("valor", "min"), max=("valor", "max"))
        msg(g.to_string(float_format=lambda x: f"{x:.4g}"))

    R = pd.DataFrame(resumo)
    msg("\n[4] BALANÇO SURPLUS = soma das 6 entradas − UPTAKE")
    q = R["residuo_balanco_max_abs"]
    msg(f"  resíduo máximo por posto: mediana {q.median():.4f} | p99 {q.quantile(.99):.4f} | max {q.max():.4f}")
    msg(f"  postos com resíduo ≤ 0,005 (arredondamento de 3 casas): {int((q <= 0.005).sum())} de {len(R)}")
    if (q > 0.005).any():
        msg("  maiores resíduos:")
        msg(R.nlargest(10, "residuo_balanco_max_abs")[["Gauge-ID", "residuo_balanco_max_abs"]].to_string(index=False))

    msg("\n[5] 2018–2023 IGUAIS A 2017")
    msg(f"  sim: {int(R['2018_2023_iguais_a_2017'].sum())} de {len(R)} postos")

    msg("\n[6] POR POSTO (média 1980–2023, kg-N/ha/ano)")
    for c in ["entrada_total_media", "uptake_medio", "surplus_medio", "tendencia_entrada_1980_2017_por_ano"]:
        s = R[c]
        msg(f"  {c}: p1 {s.quantile(.01):.2f} | p50 {s.median():.2f} | p99 {s.quantile(.99):.2f} | max {s.max():.2f}")
    msg(f"  postos com SURPLUS médio < 0: {int((R['surplus_medio'] < 0).sum())}")

    saida = config.INTERMEDIARIOS / "e3_nitrogenio"
    saida.mkdir(parents=True, exist_ok=True)
    E.to_csv(saida / "e3_01_estatisticas_variaveis.csv", index=False)
    (N if len(N) else pd.DataFrame(columns=["Gauge-ID", "variavel", "ano", "valor"])).to_csv(
        saida / "e3_01_negativos.csv", index=False)
    R.to_csv(saida / "e3_01_resumo_por_posto.csv", index=False)
    msg(f"\nTabelas em {saida}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e3_01_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
