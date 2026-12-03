"""
e6_01_diagnostico_selecao.py — Diagnóstico para seleção final de bacias (E6).

Cruza todas as fontes (E1 lista final, E4 nitrato limpo, E3 marcas de N,
E0 inventário) e apresenta tabelas com números para cada pendência.

Decisões já tomadas (recomendações do assistente, aprovadas):
  - Corte mínimo: ≥ 50 amostras de nitrato com vazão no mesmo dia.
  - Só postos com vazão (lista E1, incluir=True); postos sem vazão ficam
    para fase posterior do modelo.

Saídas:
  - e6_01_diagnostico_selecao.csv — tabela por posto com todos os flags
  - e6_01_resumo_pendencias.txt — relatório legível com tabelas
  - e6_01_comid_compartilhado.csv — grupos de postos no mesmo COMID

Requer: ambiente dhspf-dados. Não altera dados anteriores.
"""
import sys
from pathlib import Path

# ── Caminhos ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import INTERMEDIARIOS, LOGS

import numpy as np
import pandas as pd
from datetime import datetime

# Pastas de entrada
E0 = INTERMEDIARIOS / "e0_inventario"
E1 = INTERMEDIARIOS / "e1_vazao"
E3 = INTERMEDIARIOS / "e3_nitrogenio"
E4 = INTERMEDIARIOS / "e4_nitrato"

# Pasta de saída
E6 = INTERMEDIARIOS / "e6_selecao"
E6.mkdir(parents=True, exist_ok=True)

# ── Parâmetros ────────────────────────────────────────────────────────
MIN_AMOSTRAS_COM_VAZAO = 50   # corte mínimo de amostras NO3 com vazão

# ── Leitura ───────────────────────────────────────────────────────────
print("Lendo fontes...")

# E0 — inventário (1.877 postos)
inv = pd.read_csv(E0 / "inventario_postos.csv", dtype={"Gauge-ID": str, "COMID": str})
print(f"  Inventário: {len(inv)} postos")

# E1 — lista final de vazão (951 postos, com coluna 'incluir')
e1 = pd.read_csv(E1 / "e1_08_lista_final_vazao.csv", dtype={"Gauge-ID": str})
print(f"  E1 lista: {len(e1)} postos ({e1['incluir'].sum()} incluídos)")

# E3 — marcas de N por posto (1.877 postos)
e3 = pd.read_csv(E3 / "e3_02_marcas_por_posto.csv", dtype={"Gauge-ID": str})
print(f"  E3 marcas: {len(e3)} postos")

# E4 — resumo de limpeza do nitrato (1.877 postos)
e4 = pd.read_csv(E4 / "e4_05_resumo_limpeza.csv", dtype={"Gauge-ID": str})
print(f"  E4 resumo: {len(e4)} postos")

# E4 — nitrato limpo (para contar amostras com vazão no mesmo dia)
print("  Lendo nitrato limpo (pode demorar)...")
no3 = pd.read_csv(E4 / "WQP_US_NO3_limpo.csv",
                   dtype={"Gauge-ID": str},
                   usecols=["Gauge-ID", "Date", "NO3_limpo"],
                   parse_dates=["Date"])
# Só registros válidos (não NaN)
no3_valido = no3.dropna(subset=["NO3_limpo"])
print(f"  Nitrato limpo: {len(no3_valido)} registros válidos de {len(no3)} totais")

# E1 — vazão diária (para cruzar com nitrato)
print("  Lendo vazão diária (pode demorar)...")
vazao = pd.read_parquet(E1 / "e1_07_vazao_diaria.parquet",
                        columns=["Gauge-ID", "data", "q_mm_dia"])
vazao["data"] = pd.to_datetime(vazao["data"])
print(f"  Vazão: {len(vazao)} registros")

# ── Cruzamento: amostras de NO3 limpo com vazão no mesmo dia ─────────
print("\nCruzando nitrato limpo × vazão...")

# Merge: nitrato limpo com vazão no mesmo dia
no3_vazao = no3_valido.merge(
    vazao[["Gauge-ID", "data", "q_mm_dia"]],
    left_on=["Gauge-ID", "Date"],
    right_on=["Gauge-ID", "data"],
    how="inner"
)
# Só dias com vazão medida (não NaN)
no3_com_vazao = no3_vazao.dropna(subset=["q_mm_dia"])
print(f"  Amostras de NO3 limpo com vazão no mesmo dia: {len(no3_com_vazao)}")

# Contagem por posto
contagem = no3_com_vazao.groupby("Gauge-ID").size().reset_index(name="no3_limpo_com_vazao")

# ── Montagem da tabela principal ──────────────────────────────────────
print("\nMontando tabela de diagnóstico...")

# Base: postos da E1 com incluir=True (929)
base = e1[e1["incluir"] == True][["Gauge-ID", "estacao", "tipo", "dias_com_vazao",
                                   "no3_com_vazao_mesmo_dia",
                                   "marcar_revisao_negativos",
                                   "area_nao_conferida",
                                   "erro_area_rel"]].copy()

# Adicionar contagem de NO3 limpo com vazão
base = base.merge(contagem, on="Gauge-ID", how="left")
base["no3_limpo_com_vazao"] = base["no3_limpo_com_vazao"].fillna(0).astype(int)

# Adicionar COMID e Group do inventário
base = base.merge(inv[["Gauge-ID", "COMID", "Group", "WSHDBDSqKM"]],
                  on="Gauge-ID", how="left")

# Adicionar marcas de N (E3)
base = base.merge(e3[["Gauge-ID", "anos_surplus_negativo", "residuo_balanco_max",
                       "balanco_nao_fecha", "fertag_max", "surplus_max"]],
                  on="Gauge-ID", how="left")

# Adicionar resumo de limpeza do nitrato (E4)
base = base.merge(e4[["Gauge-ID", "n_validos", "mediana_limpa", "grupo"]],
                  on="Gauge-ID", how="left")
base.rename(columns={"grupo": "grupo_correcao"}, inplace=True)

# ── Flags ─────────────────────────────────────────────────────────────
# F1: abaixo do corte mínimo
base["flag_poucas_amostras"] = base["no3_limpo_com_vazao"] < MIN_AMOSTRAS_COM_VAZAO

# F2: vazão negativa > 1%
base["flag_vazao_negativa"] = base["marcar_revisao_negativos"].astype(bool)

# F3: área não conferida
base["flag_area_nao_conferida"] = base["area_nao_conferida"].astype(bool)

# F4: COMID compartilhado (mais de um posto no mesmo COMID, entre os 929)
comid_counts = base["COMID"].value_counts()
comids_compartilhados = comid_counts[comid_counts > 1].index
base["flag_comid_compartilhado"] = base["COMID"].isin(comids_compartilhados)

# F5: SURPLUS negativo
base["flag_surplus_negativo"] = base["anos_surplus_negativo"] > 0

# F6: balanço de N não fecha (resíduo > 0.005)
base["flag_balanco_n"] = base["balanco_nao_fecha"].astype(bool)

# F7: FERTAG extremo (> 200 kg-N/ha/ano — p99 é 93.7)
LIMIAR_FERTAG = 200
base["flag_fertag_extremo"] = base["fertag_max"] > LIMIAR_FERTAG

# Contagem de flags
flag_cols = [c for c in base.columns if c.startswith("flag_")]
base["n_flags"] = base[flag_cols].sum(axis=1)

# ── Análise do COMID compartilhado ────────────────────────────────────
print("\nAnalisando COMID compartilhado...")
comid_df = base[base["flag_comid_compartilhado"]].sort_values("COMID")
grupos_comid = []
for comid, grp in comid_df.groupby("COMID"):
    n_postos = len(grp)
    gauge_ids = "; ".join(grp["Gauge-ID"].tolist())
    estacoes = "; ".join(grp["estacao"].astype(str).unique())
    medianas = "; ".join([f"{v:.3f}" for v in grp["mediana_limpa"]])
    grupos_comid.append({
        "COMID": comid,
        "n_postos": n_postos,
        "Gauge-IDs": gauge_ids,
        "estacoes_vazao": estacoes,
        "medianas_NO3": medianas,
        "mesma_estacao": len(grp["estacao"].unique()) == 1
    })
comid_grupos = pd.DataFrame(grupos_comid)

# ── Relatório ─────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("E6-01 — DIAGNÓSTICO DE SELEÇÃO")
print("=" * 70)

lines = []
def p(text=""):
    print(text)
    lines.append(text)

p(f"\nBase: {len(base)} postos (E1 incluir=True)")
p(f"Corte aplicado: ≥ {MIN_AMOSTRAS_COM_VAZAO} amostras de NO3 limpo com vazão")
p()

# Tabela de corte de amostras
p("─── Impacto do corte de amostras (NO3 limpo com vazão no mesmo dia) ───")
for limiar in [10, 30, 50, 100, 150, 200, 300]:
    n = (base["no3_limpo_com_vazao"] >= limiar).sum()
    p(f"  ≥ {limiar:>4d} amostras: {n:>4d} postos")
p()

# F1: poucas amostras
n_poucas = base["flag_poucas_amostras"].sum()
p(f"─── F1: Postos com < {MIN_AMOSTRAS_COM_VAZAO} amostras: {n_poucas} ───")
if n_poucas > 0:
    poucas = base[base["flag_poucas_amostras"]].sort_values("no3_limpo_com_vazao")
    p(f"  Amostras: min {poucas['no3_limpo_com_vazao'].min()}, "
      f"max {poucas['no3_limpo_com_vazao'].max()}, "
      f"mediana {poucas['no3_limpo_com_vazao'].median():.0f}")
    # Top 10 com menos amostras
    p("  Postos com menos amostras (top 10):")
    for _, row in poucas.head(10).iterrows():
        p(f"    {row['Gauge-ID']:40s}  {int(row['no3_limpo_com_vazao']):>4d} amostras  "
          f"(total limpo: {int(row['n_validos'])})")
p()

# F2: vazão negativa
n_neg = base["flag_vazao_negativa"].sum()
p(f"─── F2: Postos marcados por vazão negativa (>1% dos dias): {n_neg} ───")
if n_neg > 0:
    neg = base[base["flag_vazao_negativa"]]
    for _, row in neg.iterrows():
        p(f"  {row['Gauge-ID']:40s}  estação {row['estacao']}  "
          f"amostras={int(row['no3_limpo_com_vazao'])}")
p()

# F3: área não conferida
n_area = base["flag_area_nao_conferida"].sum()
p(f"─── F3: Postos com área não conferida no USGS: {n_area} ───")
if n_area > 0:
    area = base[base["flag_area_nao_conferida"]]
    for _, row in area.iterrows():
        p(f"  {row['Gauge-ID']:40s}  area IWAND={row['WSHDBDSqKM']:.1f} km²  "
          f"amostras={int(row['no3_limpo_com_vazao'])}")
p()

# F4: COMID compartilhado
n_comid = base["flag_comid_compartilhado"].sum()
n_grupos = len(comid_grupos)
mesma_est = comid_grupos["mesma_estacao"].sum()
p(f"─── F4: COMID compartilhado: {n_comid} postos em {n_grupos} COMIDs ───")
p(f"  Destes, {mesma_est} COMIDs usam a mesma estação de vazão")
p(f"  (= postos de nitrato diferentes no mesmo trecho, mesma série de vazão)")
if n_grupos > 0:
    p(f"\n  Distribuição do tamanho dos grupos:")
    for sz, cnt in comid_grupos["n_postos"].value_counts().sort_index().items():
        p(f"    {sz} postos por COMID: {cnt} grupos ({cnt * sz} postos)")
p()

# F5: SURPLUS negativo
n_surp = base["flag_surplus_negativo"].sum()
p(f"─── F5: SURPLUS negativo (algum ano): {n_surp} postos ───")
if n_surp > 0:
    surp = base[base["flag_surplus_negativo"]]
    p(f"  Anos com surplus negativo: min {surp['anos_surplus_negativo'].min()}, "
      f"max {surp['anos_surplus_negativo'].max()}")
p()

# F6: balanço de N não fecha
n_bal = base["flag_balanco_n"].sum()
p(f"─── F6: Balanço de N não fecha (resíduo > 0.005): {n_bal} de {len(base)} postos ───")
p(f"  (Este flag afeta {n_bal/len(base)*100:.0f}% dos postos; não é motivo de exclusão,")
p(f"   pois o SURPLUS é dado independente; registrado para referência.)")
p()

# F7: FERTAG extremo
n_fert = base["flag_fertag_extremo"].sum()
p(f"─── F7: FERTAG máximo > {LIMIAR_FERTAG} kg-N/ha/ano: {n_fert} postos ───")
if n_fert > 0:
    fert = base[base["flag_fertag_extremo"]].sort_values("fertag_max", ascending=False)
    p(f"  Valores: min {fert['fertag_max'].min():.1f}, max {fert['fertag_max'].max():.1f}")
    p("  Top 10:")
    for _, row in fert.head(10).iterrows():
        p(f"    {row['Gauge-ID']:40s}  FERTAG_max={row['fertag_max']:.1f}  "
          f"SURPLUS_max={row['surplus_max']:.1f}")
p()

# Resumo cruzado
p("─── RESUMO CRUZADO ───")
passam = base[~base["flag_poucas_amostras"]]
p(f"  Postos que passam o corte de {MIN_AMOSTRAS_COM_VAZAO} amostras: {len(passam)}")
p(f"  Destes, com flag de vazão negativa: "
  f"{passam['flag_vazao_negativa'].sum()}")
p(f"  Destes, com área não conferida: "
  f"{passam['flag_area_nao_conferida'].sum()}")
p(f"  Destes, com COMID compartilhado: "
  f"{passam['flag_comid_compartilhado'].sum()}")
p(f"  Destes, com SURPLUS negativo: "
  f"{passam['flag_surplus_negativo'].sum()}")
p(f"  Destes, com FERTAG > {LIMIAR_FERTAG}: "
  f"{passam['flag_fertag_extremo'].sum()}")
p()

# Postos sem nenhum flag (exceto F6 que é informativo)
flags_exclusao = ["flag_poucas_amostras", "flag_vazao_negativa",
                  "flag_area_nao_conferida", "flag_comid_compartilhado",
                  "flag_surplus_negativo", "flag_fertag_extremo"]
n_limpos = (~base[flags_exclusao].any(axis=1)).sum()
p(f"  Postos sem NENHUM flag (exceto F6 balanço): {n_limpos}")
p()

# Por grupo do inventário
p("─── POR GRUPO (método de delimitação) ───")
for g in sorted(base["Group"].unique()):
    sub = base[base["Group"] == g]
    passa = sub[~sub["flag_poucas_amostras"]]
    p(f"  Grupo {g}: {len(sub)} na E1 → {len(passa)} passam corte "
      f"(excluídos: {len(sub)-len(passa)})")
p()

# ── Salvar ────────────────────────────────────────────────────────────
# Tabela principal
base.to_csv(E6 / "e6_01_diagnostico_selecao.csv", index=False)
print(f"\nSalvo: {E6 / 'e6_01_diagnostico_selecao.csv'} ({len(base)} postos)")

# COMID compartilhado
comid_grupos.to_csv(E6 / "e6_01_comid_compartilhado.csv", index=False)
print(f"Salvo: {E6 / 'e6_01_comid_compartilhado.csv'} ({len(comid_grupos)} COMIDs)")

# Relatório
with open(E6 / "e6_01_resumo_pendencias.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Salvo: {E6 / 'e6_01_resumo_pendencias.txt'}")

# Log
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
with open(LOGS / f"e6_01_diagnostico_selecao_{ts}.log", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Log salvo em {LOGS}")

print("\n✓ E6-01 concluído.")
