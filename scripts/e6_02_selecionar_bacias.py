"""
e6_02_selecionar_bacias.py — Seleção final de bacias e índice numérico (E6).

Aplica as decisões D11–D15 (aprovadas em 2026-11-11):
  D11: excluir postos com < 50 amostras de NO3 limpo com vazão.
  D12: manter postos com vazão negativa >1% (marca).
  D13: manter postos com área não conferida (marca).
  D14: manter postos com COMID compartilhado; mesmo fold no k-fold.
  D15: manter postos com marcas de N (informativo).

Entradas:
  - e6_01_diagnostico_selecao.csv (929 postos)
  - e6_01_comid_compartilhado.csv (77 COMIDs)

Saídas:
  - e6_02_lista_final.csv — 911 postos com índice numérico e todos os flags
  - e6_02_mapeamento_indice.csv — índice ↔ Gauge-ID (para o pickle)
  - e6_02_grupos_comid.csv — grupos de COMID para restrição do k-fold
  - e6_02_resumo.txt — resumo legível

Requer: ambiente dhspf-dados. Não altera dados anteriores.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import INTERMEDIARIOS, LOGS

import pandas as pd
from datetime import datetime

# ── Caminhos ──────────────────────────────────────────────────────────
E6 = INTERMEDIARIOS / "e6_selecao"

# ── Parâmetros ────────────────────────────────────────────────────────
MIN_AMOSTRAS = 50

# ── Leitura ───────────────────────────────────────────────────────────
print("Lendo diagnóstico E6-01...")
diag = pd.read_csv(E6 / "e6_01_diagnostico_selecao.csv",
                   dtype={"Gauge-ID": str, "COMID": str})
print(f"  {len(diag)} postos na E6-01")

comid_raw = pd.read_csv(E6 / "e6_01_comid_compartilhado.csv",
                        dtype={"COMID": str})
print(f"  {len(comid_raw)} COMIDs compartilhados")

# ── Seleção ───────────────────────────────────────────────────────────
print(f"\nAplicando corte: ≥ {MIN_AMOSTRAS} amostras de NO3 limpo com vazão...")

# Excluir F1 (poucas amostras)
selecionados = diag[~diag["flag_poucas_amostras"]].copy()
excluidos = diag[diag["flag_poucas_amostras"]].copy()

print(f"  Selecionados: {len(selecionados)}")
print(f"  Excluídos: {len(excluidos)}")

# ── Índice numérico ──────────────────────────────────────────────────
# Ordem alfabética por Gauge-ID (consistente com e5_atributos.npy)
selecionados = selecionados.sort_values("Gauge-ID").reset_index(drop=True)
selecionados.insert(0, "idx", range(len(selecionados)))

print(f"\n  Índice numérico: 0 a {len(selecionados) - 1}")
print(f"  Primeiro: idx=0 → {selecionados.iloc[0]['Gauge-ID']}")
print(f"  Último:  idx={len(selecionados)-1} → {selecionados.iloc[-1]['Gauge-ID']}")

# ── Verificações ─────────────────────────────────────────────────────
print("\nVerificações...")

# V1: sem duplicatas de Gauge-ID
assert selecionados["Gauge-ID"].is_unique, "Gauge-ID duplicado!"
print("  V1: Gauge-ID únicos ✓")

# V2: todos têm >= MIN_AMOSTRAS
assert (selecionados["no3_limpo_com_vazao"] >= MIN_AMOSTRAS).all(), \
    "Algum posto com poucas amostras!"
print(f"  V2: Todos ≥ {MIN_AMOSTRAS} amostras ✓")

# V3: ordem alfabética
assert (selecionados["Gauge-ID"] == selecionados["Gauge-ID"].sort_values().values).all(), \
    "Ordem não é alfabética!"
print("  V3: Ordem alfabética ✓")

# V4: índice contínuo
assert list(selecionados["idx"]) == list(range(len(selecionados))), \
    "Índice não é contínuo!"
print("  V4: Índice contínuo 0..N-1 ✓")

# ── Grupos de COMID para k-fold ──────────────────────────────────────
# Filtrar apenas COMIDs que ainda têm >1 posto nos selecionados
comid_counts = selecionados["COMID"].value_counts()
comids_multi = comid_counts[comid_counts > 1].index
comid_sel = selecionados[selecionados["COMID"].isin(comids_multi)]

grupos_kfold = []
grupo_id = 0
# Cada COMID compartilhado gera um grupo
for comid in sorted(comids_multi):
    postos = selecionados[selecionados["COMID"] == comid]
    for _, row in postos.iterrows():
        grupos_kfold.append({
            "grupo_comid": grupo_id,
            "COMID": comid,
            "idx": row["idx"],
            "Gauge-ID": row["Gauge-ID"]
        })
    grupo_id += 1

# Postos sem COMID compartilhado: cada um é seu próprio grupo
for _, row in selecionados[~selecionados["COMID"].isin(comids_multi)].iterrows():
    grupos_kfold.append({
        "grupo_comid": grupo_id,
        "COMID": row["COMID"],
        "idx": row["idx"],
        "Gauge-ID": row["Gauge-ID"]
    })
    grupo_id += 1

grupos_df = pd.DataFrame(grupos_kfold)
n_grupos = grupos_df["grupo_comid"].nunique()

print(f"\n  Grupos para k-fold: {n_grupos}")
print(f"  Postos com COMID compartilhado: {len(comid_sel)} em {len(comids_multi)} COMIDs")
print(f"  Postos sem COMID compartilhado: {len(selecionados) - len(comid_sel)} (1 grupo cada)")

# ── Mapeamento índice ↔ Gauge-ID ────────────────────────────────────
mapeamento = selecionados[["idx", "Gauge-ID"]].copy()

# ── Resumo ────────────────────────────────────────────────────────────
lines = []
def p(text=""):
    print(text)
    lines.append(text)

p("\n" + "=" * 60)
p("E6-02 — SELEÇÃO FINAL")
p("=" * 60)
p(f"\nEntrada: {len(diag)} postos (E6-01)")
p(f"Excluídos (< {MIN_AMOSTRAS} amostras): {len(excluidos)}")
p(f"Selecionados: {len(selecionados)}")
p(f"Índice numérico: 0 a {len(selecionados) - 1}")
p()

# Flags nos selecionados
p("─── FLAGS NOS SELECIONADOS ───")
flag_cols = [c for c in selecionados.columns if c.startswith("flag_")]
for fc in flag_cols:
    n = selecionados[fc].sum()
    if n > 0:
        p(f"  {fc}: {n} postos")
p()

# Amostras
p("─── AMOSTRAS DE NO3 LIMPO COM VAZÃO ───")
col = selecionados["no3_limpo_com_vazao"]
p(f"  min={col.min()}, p25={col.quantile(0.25):.0f}, "
  f"mediana={col.median():.0f}, p75={col.quantile(0.75):.0f}, max={col.max()}")
p(f"  Total de amostras: {col.sum()}")
p()

# Por grupo
p("─── POR GRUPO ───")
for g in sorted(selecionados["Group"].unique()):
    sub = selecionados[selecionados["Group"] == g]
    p(f"  Grupo {g}: {len(sub)} postos")
p()

# Por tipo de vazão
p("─── POR TIPO DE VAZÃO ───")
for t in sorted(selecionados["tipo"].unique()):
    sub = selecionados[selecionados["tipo"] == t]
    p(f"  {t}: {len(sub)} postos")
p()

# k-fold
p(f"─── GRUPOS PARA K-FOLD ESPACIAL ───")
p(f"  Total de grupos: {n_grupos}")
p(f"  COMIDs com >1 posto: {len(comids_multi)}")
p(f"  Postos em COMIDs compartilhados: {len(comid_sel)}")
p(f"  (Estes postos devem ir para o mesmo fold)")

# ── Salvar ────────────────────────────────────────────────────────────
selecionados.to_csv(E6 / "e6_02_lista_final.csv", index=False)
print(f"\nSalvo: {E6 / 'e6_02_lista_final.csv'} ({len(selecionados)} postos)")

mapeamento.to_csv(E6 / "e6_02_mapeamento_indice.csv", index=False)
print(f"Salvo: {E6 / 'e6_02_mapeamento_indice.csv'}")

grupos_df.to_csv(E6 / "e6_02_grupos_comid.csv", index=False)
print(f"Salvo: {E6 / 'e6_02_grupos_comid.csv'} ({n_grupos} grupos)")

with open(E6 / "e6_02_resumo.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Salvo: {E6 / 'e6_02_resumo.txt'}")

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
with open(LOGS / f"e6_02_selecionar_bacias_{ts}.log", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Log salvo em {LOGS}")

print("\n✓ E6-02 concluído.")
