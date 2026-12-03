"""
e6_03_dividir_treino_teste.py — Divisão temporal e k-fold espacial (E6).

Decisões aplicadas:
  D16: treino 1980-01-01 a 2014-12-31, teste 2015-01-01 a 2023-12-31.
  D17: 5 folds espaciais com restrição de COMID (grupos compartilhados
       vão para o mesmo fold). Semente fixa para reprodutibilidade.

Entradas:
  - e6_02_lista_final.csv (911 postos)
  - e6_02_grupos_comid.csv (825 grupos)

Saídas:
  - e6_03_folds.csv — atribuição de fold por posto (idx, Gauge-ID, fold)
  - e6_03_periodos.csv — definição dos períodos treino/teste
  - e6_03_resumo.txt — resumo legível

Requer: ambiente dhspf-dados. Não altera dados anteriores.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import INTERMEDIARIOS, LOGS

import pandas as pd
import numpy as np
from datetime import datetime

# ── Caminhos ──────────────────────────────────────────────────────────
E6 = INTERMEDIARIOS / "e6_selecao"

# ── Parâmetros ────────────────────────────────────────────────────────
# D16 — Divisão temporal
TRAIN_START = "1980-01-01"
TRAIN_END   = "2014-12-31"
TEST_START  = "2015-01-01"
TEST_END    = "2023-12-31"

# D17 — K-fold espacial
N_FOLDS = 5
SEED = 42  # semente para reprodutibilidade

# ── Leitura ───────────────────────────────────────────────────────────
print("Lendo E6-02...")
lista = pd.read_csv(E6 / "e6_02_lista_final.csv",
                    dtype={"Gauge-ID": str, "COMID": str})
grupos = pd.read_csv(E6 / "e6_02_grupos_comid.csv",
                     dtype={"Gauge-ID": str, "COMID": str})
print(f"  {len(lista)} postos, {grupos['grupo_comid'].nunique()} grupos")

# ── Divisão temporal ──────────────────────────────────────────────────
print(f"\nDivisão temporal:")
print(f"  Treino: {TRAIN_START} a {TRAIN_END}")
print(f"  Teste:  {TEST_START} a {TEST_END}")

# Calcular dias
train_days = (pd.Timestamp(TRAIN_END) - pd.Timestamp(TRAIN_START)).days + 1
test_days  = (pd.Timestamp(TEST_END) - pd.Timestamp(TEST_START)).days + 1
total_days = train_days + test_days
print(f"  Dias treino: {train_days} ({train_days/total_days*100:.1f}%)")
print(f"  Dias teste:  {test_days} ({test_days/total_days*100:.1f}%)")

periodos = pd.DataFrame([
    {"periodo": "treino", "inicio": TRAIN_START, "fim": TRAIN_END, "dias": train_days},
    {"periodo": "teste",  "inicio": TEST_START,  "fim": TEST_END,  "dias": test_days},
])

# ── K-fold espacial com restrição de COMID ────────────────────────────
print(f"\nK-fold espacial: {N_FOLDS} folds, semente={SEED}")

# Identificar grupos únicos
grupo_ids = sorted(grupos["grupo_comid"].unique())
n_grupos = len(grupo_ids)
print(f"  {n_grupos} grupos a distribuir em {N_FOLDS} folds")

# Contar postos por grupo (para balancear)
postos_por_grupo = grupos.groupby("grupo_comid").size().to_dict()

# Embaralhar grupos com semente fixa
rng = np.random.default_rng(SEED)
grupo_ids_shuffled = np.array(grupo_ids)
rng.shuffle(grupo_ids_shuffled)

# Atribuir grupos a folds de forma balanceada (greedy por tamanho)
# Estratégia: ordenar grupos por tamanho decrescente, atribuir ao fold
# com menos postos acumulados (bin-packing guloso)
grupo_tamanhos = [(g, postos_por_grupo[g]) for g in grupo_ids_shuffled]
# Ordenar por tamanho decrescente para melhor balanceamento
grupo_tamanhos.sort(key=lambda x: -x[1])

fold_counts = [0] * N_FOLDS
grupo_to_fold = {}

for grupo_id, tamanho in grupo_tamanhos:
    # Atribuir ao fold com menos postos
    fold_min = int(np.argmin(fold_counts))
    grupo_to_fold[grupo_id] = fold_min
    fold_counts[fold_min] += tamanho

print(f"\n  Postos por fold:")
for i in range(N_FOLDS):
    print(f"    Fold {i}: {fold_counts[i]} postos")

# Verificar balanceamento
max_fold = max(fold_counts)
min_fold = min(fold_counts)
print(f"  Desbalanceamento: max={max_fold}, min={min_fold}, "
      f"razão={max_fold/min_fold:.3f}")

# Mapear fold para cada posto
fold_map = {}
for _, row in grupos.iterrows():
    fold_map[row["idx"]] = grupo_to_fold[row["grupo_comid"]]

# Criar DataFrame de folds
folds_df = lista[["idx", "Gauge-ID"]].copy()
folds_df["fold"] = folds_df["idx"].map(fold_map)

# Verificar que todos os postos têm fold atribuído
assert folds_df["fold"].notna().all(), "Postos sem fold atribuído!"
folds_df["fold"] = folds_df["fold"].astype(int)

# ── Verificações ─────────────────────────────────────────────────────
print("\nVerificações...")

# V1: todos os postos têm fold
assert len(folds_df) == len(lista), "Número de postos diverge!"
print(f"  V1: {len(folds_df)} postos com fold atribuído ✓")

# V2: N_FOLDS folds distintos
assert folds_df["fold"].nunique() == N_FOLDS, \
    f"Esperado {N_FOLDS} folds, encontrado {folds_df['fold'].nunique()}!"
print(f"  V2: {N_FOLDS} folds distintos ✓")

# V3: restrição de COMID — postos com mesmo grupo_comid estão no mesmo fold
for gid in grupos["grupo_comid"].unique():
    postos_grupo = grupos[grupos["grupo_comid"] == gid]["idx"].values
    if len(postos_grupo) > 1:
        folds_grupo = folds_df[folds_df["idx"].isin(postos_grupo)]["fold"].unique()
        assert len(folds_grupo) == 1, \
            f"Grupo {gid} tem postos em folds diferentes: {folds_grupo}"
print(f"  V3: Restrição COMID satisfeita — todos os grupos no mesmo fold ✓")

# V4: sem sobreposição temporal
assert pd.Timestamp(TRAIN_END) < pd.Timestamp(TEST_START), \
    "Sobreposição treino/teste!"
print(f"  V4: Sem sobreposição temporal ✓")

# ── Resumo ────────────────────────────────────────────────────────────
lines = []
def p(text=""):
    print(text)
    lines.append(text)

p("\n" + "=" * 60)
p("E6-03 — DIVISÃO TREINO/TESTE E K-FOLD ESPACIAL")
p("=" * 60)

p(f"\n─── DIVISÃO TEMPORAL (D16) ───")
p(f"  Treino: {TRAIN_START} a {TRAIN_END} ({train_days} dias, "
  f"{train_days/total_days*100:.1f}%)")
p(f"  Teste:  {TEST_START} a {TEST_END} ({test_days} dias, "
  f"{test_days/total_days*100:.1f}%)")

p(f"\n─── K-FOLD ESPACIAL (D17) ───")
p(f"  Folds: {N_FOLDS}")
p(f"  Grupos: {n_grupos}")
p(f"  Semente: {SEED}")
p(f"\n  Postos por fold:")
for i in range(N_FOLDS):
    n_grupos_fold = sum(1 for g, f in grupo_to_fold.items() if f == i)
    p(f"    Fold {i}: {fold_counts[i]} postos ({n_grupos_fold} grupos)")
p(f"\n  Desbalanceamento: max/min = {max_fold/min_fold:.3f}")

# COMIDs compartilhados por fold
p(f"\n─── COMIDS COMPARTILHADOS POR FOLD ───")
comid_multi = grupos[grupos.duplicated("grupo_comid", keep=False)]
for i in range(N_FOLDS):
    postos_fold = folds_df[folds_df["fold"] == i]["idx"].values
    comid_fold = comid_multi[comid_multi["idx"].isin(postos_fold)]
    n_comid = comid_fold["grupo_comid"].nunique()
    n_postos_comid = len(comid_fold)
    p(f"  Fold {i}: {n_comid} COMIDs compartilhados ({n_postos_comid} postos)")

# Distribuição por grupo IWAND
p(f"\n─── DISTRIBUIÇÃO POR GRUPO IWAND ───")
merged = folds_df.merge(lista[["idx", "Group"]], on="idx")
for g in sorted(merged["Group"].unique()):
    p(f"  Grupo {g}:")
    sub = merged[merged["Group"] == g]
    for i in range(N_FOLDS):
        n = len(sub[sub["fold"] == i])
        p(f"    Fold {i}: {n}")

# ── Salvar ────────────────────────────────────────────────────────────
folds_df.to_csv(E6 / "e6_03_folds.csv", index=False)
print(f"\nSalvo: {E6 / 'e6_03_folds.csv'} ({len(folds_df)} postos × {N_FOLDS} folds)")

periodos.to_csv(E6 / "e6_03_periodos.csv", index=False)
print(f"Salvo: {E6 / 'e6_03_periodos.csv'}")

with open(E6 / "e6_03_resumo.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Salvo: {E6 / 'e6_03_resumo.txt'}")

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
with open(LOGS / f"e6_03_dividir_treino_teste_{ts}.log", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"Log salvo em {LOGS}")

print("\n✓ E6-03 concluído.")
