"""
e1_08_lista_final_vazao.py — Etapa E1, passo final (lista de postos com vazão).

O QUE FAZ  (só cálculo local)
  Aplica as últimas regras da E1 sobre o resumo do e1_07 e grava a lista final de
  postos de nitrato com vazão utilizável, com o motivo de cada exclusão:
    - regra de área também para os postos com vazão no PRÓPRIO local (decisão do
      usuário, 2026-11-07): |A_estação − A_IWAND| / A_IWAND ≤ 10%, a mesma regra
      (e a mesma definição de erro) usada no pareamento;
    - posto sem nenhum dia com vazão após a limpeza -> sai.
  Postos com vazão própria cuja estação não tem área no USGS não podem ser
  conferidos: ficam, marcados (coluna 'area_nao_conferida').
  A marca de revisão por vazão negativa (> 1% dos dias) é mantida para a E6.
  A tabela de vazão (e1_07_vazao_diaria.parquet) NÃO é alterada; as etapas
  seguintes usam esta lista para filtrar.

ENTRADA  dados/01_intermediarios/e1_vazao/e1_07_resumo_por_posto.csv
SAÍDA    dados/01_intermediarios/e1_vazao/e1_08_lista_final_vazao.csv
         docs/logs/e1_08_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_08_lista_final_vazao.py
"""
from datetime import datetime

import numpy as np
import pandas as pd

import config

TOL_AREA = 0.10
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def main():
    msg(f"e1_08_lista_final_vazao.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    E1 = config.INTERMEDIARIOS / "e1_vazao"
    R = pd.read_csv(E1 / "e1_07_resumo_por_posto.csv", dtype={"Gauge-ID": str, "estacao": str})
    R["tipo"] = np.where(R["fonte"].str.startswith("mesmo posto"), "vazão própria (E1a)", "pareado (E1b)")
    # mesma definição do pareamento (e1_03): |A_estação − A_IWAND| / A_IWAND
    R["erro_area_rel"] = (R["area_estacao_km2"] - R["area_iwand_km2"]).abs() / R["area_iwand_km2"]
    R["area_nao_conferida"] = R["area_usada"] != "USGS"

    motivo = pd.Series("", index=R.index)
    sem_vazao = R["dias_com_vazao"] == 0
    motivo[sem_vazao] = "sem nenhum dia com vazão"
    area_ruim = (R["tipo"] == "vazão própria (E1a)") & ~R["area_nao_conferida"] & (R["erro_area_rel"] > TOL_AREA)
    motivo[area_ruim & (motivo == "")] = f"área IWAND × USGS difere > {TOL_AREA:.0%}"
    R["motivo_exclusao"] = motivo
    R["incluir"] = motivo == ""

    msg(f"Postos na entrada: {len(R)} (vazão própria {int((R['tipo'] == 'vazão própria (E1a)').sum())}, "
        f"pareados {int((R['tipo'] == 'pareado (E1b)').sum())})")
    msg("Excluídos por motivo:")
    for m, n in R.loc[~R["incluir"], "motivo_exclusao"].value_counts().items():
        msg(f"  {m}: {n}")
    msg(f"  (postos de vazão própria excluídos por área: {int(area_ruim.sum())}; "
        f"erro máx. entre eles {100 * R.loc[area_ruim, 'erro_area_rel'].max():.0f}%)")
    F = R[R["incluir"]]
    msg(f"\nLISTA FINAL DA E1: {len(F)} postos de nitrato com vazão "
        f"({int((F['tipo'] == 'vazão própria (E1a)').sum())} com vazão própria + "
        f"{int((F['tipo'] == 'pareado (E1b)').sum())} pareados) | {F['estacao'].nunique()} estações")
    msg(f"  área não conferida (estação sem área no USGS): {int(F['area_nao_conferida'].sum())} postos")
    msg(f"  marcados p/ revisão na E6 por vazão negativa: {int(F['marcar_revisao_negativos'].sum())} postos")
    msg(f"  erro de área na lista final: mediana {100 * F['erro_area_rel'].median():.2f}%, "
        f"máx {100 * F['erro_area_rel'].max():.1f}%")
    msg("  amostras de nitrato com vazão no mesmo dia:")
    for lim in (50, 100, 200):
        msg(f"    ≥ {lim:>3}: {int((F['no3_com_vazao_mesmo_dia'] >= lim).sum()):>4} postos | "
            f"só dias medidos: {int((F['no3_com_vazao_medida_mesmo_dia'] >= lim).sum()):>4}")

    out = E1 / "e1_08_lista_final_vazao.csv"
    R.to_csv(out, index=False)
    msg(f"\nLista (todos os postos, com 'incluir' e 'motivo_exclusao'): {out}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_08_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
