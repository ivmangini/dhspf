"""
e8_01_verificar_pickle.py — Verificação cruzada do pickle final (E8).

Verifica:
  V1. Formas, dtypes e tamanho do pickle
  V2. Amostra de forcings contra arrays originais (E2, E3)
  V3. Amostra de target (vazão) contra parquet E1
  V4. Amostra de target (NO3) contra CSV limpo E4
  V5. Amostra de attributes contra .npy original E5
  V6. Consistência com folds, períodos e mapeamento
  V7. Estatísticas descritivas para sanidade
  V8. Balanço: todas as bacias do pickle estão na lista final

Requer: ambiente dhspf-dados. Não altera dados.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DADOS, INTERMEDIARIOS, LOGS

import numpy as np
import pandas as pd
import pickle
import json
from datetime import datetime

# ── Caminhos ──────────────────────────────────────────────────────────
OUT = DADOS / "02_modelo_input"
E6 = INTERMEDIARIOS / "e6_selecao"
E2 = INTERMEDIARIOS / "e2_clima"
E3 = INTERMEDIARIOS / "e3_nitrogenio"
E5 = INTERMEDIARIOS / "e5_atributos"
E1 = INTERMEDIARIOS / "e1_vazao"
E4 = INTERMEDIARIOS / "e4_nitrato"

DATA_INICIO = "1980-01-01"
DATA_FIM = "2023-12-31"
datas = pd.date_range(DATA_INICIO, DATA_FIM, freq="D")
N_DIAS = len(datas)

erros = []
avisos = []

def ok(msg):
    print(f"  ✓ {msg}")

def erro(msg):
    print(f"  ✗ ERRO: {msg}")
    erros.append(msg)

def aviso(msg):
    print(f"  ⚠ AVISO: {msg}")
    avisos.append(msg)

# ── V1. Carregar pickle e verificar formas ────────────────────────────
print("V1. Carregando pickle...")
with open(OUT / "iwand_nitrogen.pkl", "rb") as f:
    data = pickle.load(f)

assert isinstance(data, tuple) and len(data) == 3, \
    "Pickle deve ser uma tupla de 3 elementos!"
forcings, target, attributes = data

if forcings.shape == (911, 16071, 14):
    ok(f"forcings: {forcings.shape}")
else:
    erro(f"forcings: esperado (911, 16071, 14), obtido {forcings.shape}")

if target.shape == (911, 16071, 2):
    ok(f"target: {target.shape}")
else:
    erro(f"target: esperado (911, 16071, 2), obtido {target.shape}")

if attributes.shape == (911, 90):
    ok(f"attributes: {attributes.shape}")
else:
    erro(f"attributes: esperado (911, 90), obtido {attributes.shape}")

for name, arr in [("forcings", forcings), ("target", target),
                   ("attributes", attributes)]:
    if arr.dtype == np.float32:
        ok(f"{name} dtype: float32")
    else:
        erro(f"{name} dtype: esperado float32, obtido {arr.dtype}")

# ── V2. Forcings contra originais ────────────────────────────────────
print("\nV2. Verificando forcings contra originais...")
mapeamento = pd.read_csv(OUT / "mapeamento_indice.csv",
                          dtype={"Gauge-ID": str})
postos_orig = pd.read_csv(E2 / "e2_03_postos.csv", dtype={"Gauge-ID": str})
gaugeid_to_pos_orig = {gid: i for i, gid in enumerate(postos_orig["Gauge-ID"])}

# Carregar originais
clima_orig = np.load(E2 / "e2_03_forcantes_hspf.npy")
n_orig = np.load(E3 / "e3_02_n_diario_uniforme.npy")

# Testar 20 bacias aleatórias, 100 dias cada
rng = np.random.default_rng(123)
test_basins = rng.choice(911, size=min(20, 911), replace=False)
test_days = rng.choice(N_DIAS, size=100, replace=False)

n_checks_clima = 0
n_checks_n = 0
n_erros_clima = 0
n_erros_n = 0

for new_idx in test_basins:
    gid = mapeamento.iloc[new_idx]["Gauge-ID"]
    orig_idx = gaugeid_to_pos_orig[gid]

    for day in test_days:
        # Clima (6 vars)
        esperado_clima = clima_orig[orig_idx, day, :]
        obtido_clima = forcings[new_idx, day, :6]
        if not np.allclose(esperado_clima, obtido_clima, atol=1e-6):
            n_erros_clima += 1
        n_checks_clima += 1

        # N (8 vars)
        esperado_n = n_orig[orig_idx, day, :]
        obtido_n = forcings[new_idx, day, 6:]
        if not np.allclose(esperado_n, obtido_n, atol=1e-6):
            n_erros_n += 1
        n_checks_n += 1

if n_erros_clima == 0:
    ok(f"Clima: {n_checks_clima} comparações, 0 erros")
else:
    erro(f"Clima: {n_erros_clima}/{n_checks_clima} erros!")

if n_erros_n == 0:
    ok(f"N diário: {n_checks_n} comparações, 0 erros")
else:
    erro(f"N diário: {n_erros_n}/{n_checks_n} erros!")

del clima_orig, n_orig

# ── V3. Target (vazão) contra parquet ─────────────────────────────────
print("\nV3. Verificando vazão contra parquet E1...")
vazao = pd.read_parquet(E1 / "e1_07_vazao_diaria.parquet")
vazao["data"] = pd.to_datetime(vazao["data"])
data_to_idx = {d: i for i, d in enumerate(datas)}

n_checks_vazao = 0
n_erros_vazao = 0
n_nan_match = 0

for new_idx in test_basins[:10]:  # 10 bacias
    gid = mapeamento.iloc[new_idx]["Gauge-ID"]
    sub = vazao[vazao["Gauge-ID"] == gid].copy()
    sub_dict = {row["data"]: row["q_mm_dia"] for _, row in sub.iterrows()
                if pd.notna(row["q_mm_dia"])}

    for day in test_days[:50]:  # 50 dias
        d = datas[day]
        val_pickle = target[new_idx, day, 0]

        if d in sub_dict:
            val_orig = sub_dict[d]
            if np.isnan(val_pickle):
                n_erros_vazao += 1
            elif not np.isclose(val_pickle, val_orig, atol=1e-4):
                n_erros_vazao += 1
        else:
            if np.isnan(val_pickle):
                n_nan_match += 1
            # Pode ser NaN no pickle se não há dado — OK
        n_checks_vazao += 1

if n_erros_vazao == 0:
    ok(f"Vazão: {n_checks_vazao} comparações, 0 erros "
       f"({n_nan_match} NaN correspondentes)")
else:
    erro(f"Vazão: {n_erros_vazao}/{n_checks_vazao} erros!")

del vazao

# ── V4. Target (NO3) contra CSV limpo ────────────────────────────────
print("\nV4. Verificando NO3 contra CSV limpo E4...")
no3 = pd.read_csv(E4 / "WQP_US_NO3_limpo.csv",
                   dtype={"Gauge-ID": str, "motivo_nan": str},
                   parse_dates=["Date"])

n_checks_no3 = 0
n_erros_no3 = 0

# Para cada bacia de teste, verificar todas as observações de NO3
for new_idx in test_basins[:10]:
    gid = mapeamento.iloc[new_idx]["Gauge-ID"]
    sub = no3[no3["Gauge-ID"] == gid]

    for _, row in sub.iterrows():
        d = row["Date"]
        if d not in data_to_idx:
            continue
        day_idx = data_to_idx[d]
        val_pickle = target[new_idx, day_idx, 1]
        val_orig = row["Nitrate(mg-N/l)"]

        if np.isnan(val_pickle):
            n_erros_no3 += 1  # deveria ter valor
        else:
            # Pickle pode ter clipado negativos a 0
            val_esperado = max(0.0, val_orig)
            if not np.isclose(val_pickle, val_esperado, atol=1e-4):
                n_erros_no3 += 1
        n_checks_no3 += 1

if n_erros_no3 == 0:
    ok(f"NO3: {n_checks_no3} comparações, 0 erros")
else:
    erro(f"NO3: {n_erros_no3}/{n_checks_no3} erros!")

del no3

# ── V5. Attributes contra original ───────────────────────────────────
print("\nV5. Verificando attributes contra e5_atributos.npy...")
attr_orig = np.load(E5 / "e5_atributos.npy")

n_checks_attr = 0
n_erros_attr = 0

for new_idx in test_basins:
    gid = mapeamento.iloc[new_idx]["Gauge-ID"]
    orig_idx = gaugeid_to_pos_orig[gid]

    esperado = attr_orig[orig_idx, :]
    obtido = attributes[new_idx, :]

    if not np.allclose(esperado, obtido, atol=1e-6):
        n_erros_attr += 1
    n_checks_attr += 1

if n_erros_attr == 0:
    ok(f"Attributes: {n_checks_attr} comparações, 0 erros")
else:
    erro(f"Attributes: {n_erros_attr}/{n_checks_attr} erros!")

del attr_orig

# ── V6. Consistência com folds, períodos, mapeamento ─────────────────
print("\nV6. Verificando consistência com arquivos auxiliares...")

# gage_id.npy
gage_ids = np.load(OUT / "gage_id.npy")
if np.array_equal(gage_ids, np.arange(911)):
    ok("gage_id.npy: 0..910 contínuo")
else:
    erro("gage_id.npy: índices não contínuos!")

# basin_list.txt
with open(OUT / "basin_list.txt") as f:
    basin_list = [l.strip() for l in f if l.strip()]
if len(basin_list) == 911:
    ok(f"basin_list.txt: {len(basin_list)} linhas")
else:
    erro(f"basin_list.txt: esperado 911, obtido {len(basin_list)}")

# Ordem consistente com mapeamento
if basin_list == list(mapeamento["Gauge-ID"]):
    ok("basin_list.txt: ordem igual ao mapeamento")
else:
    erro("basin_list.txt: ordem difere do mapeamento!")

# folds.npy
folds = np.load(OUT / "folds.npy")
if len(folds) == 911 and len(np.unique(folds)) == 5:
    ok(f"folds.npy: {len(folds)} bacias, {len(np.unique(folds))} folds")
else:
    erro(f"folds.npy: tamanho ou folds inesperado")

# periodos.json
with open(OUT / "periodos.json") as f:
    periodos = json.load(f)
if periodos["treino"]["inicio"] == "1980-01-01" and \
   periodos["teste"]["fim"] == "2023-12-31":
    ok("periodos.json: datas corretas")
else:
    erro("periodos.json: datas incorretas")

# metadados_pickle.json
with open(OUT / "metadados_pickle.json") as f:
    meta = json.load(f)
if meta["forcings"]["forma"] == [911, 16071, 14]:
    ok("metadados_pickle.json: formas corretas")
else:
    erro("metadados_pickle.json: formas incorretas")

# ── V7. Estatísticas de sanidade ──────────────────────────────────────
print("\nV7. Estatísticas de sanidade...")

# Forcings sem NaN
if not np.any(np.isnan(forcings)):
    ok("Forcings: zero NaN")
else:
    erro("Forcings: contém NaN!")

# Forcings sem Inf
if not np.any(np.isinf(forcings)):
    ok("Forcings: zero Inf")
else:
    erro("Forcings: contém Inf!")

# Attributes sem NaN/Inf
if not np.any(np.isnan(attributes)) and not np.any(np.isinf(attributes)):
    ok("Attributes: zero NaN/Inf")
else:
    erro("Attributes: contém NaN ou Inf!")

# Target: proporção de NaN
vazao_nans = np.isnan(target[:, :, 0]).sum()
no3_nans = np.isnan(target[:, :, 1]).sum()
total = 911 * 16071
ok(f"Target vazão: {total - vazao_nans}/{total} obs "
   f"({(total - vazao_nans)/total*100:.1f}%)")
ok(f"Target NO3: {total - no3_nans}/{total} obs "
   f"({(total - no3_nans)/total*100:.1f}%)")

# Vazão: range razoável
vazao_valid = target[:, :, 0][~np.isnan(target[:, :, 0])]
if vazao_valid.min() >= 0:
    ok(f"Vazão min = {vazao_valid.min():.4f} ≥ 0")
else:
    aviso(f"Vazão min = {vazao_valid.min():.4f} < 0")

if vazao_valid.max() < 500:
    ok(f"Vazão max = {vazao_valid.max():.2f} mm/dia (razoável)")
else:
    aviso(f"Vazão max = {vazao_valid.max():.2f} mm/dia (alto — verificar)")

# NO3: range razoável
no3_valid = target[:, :, 1][~np.isnan(target[:, :, 1])]
if no3_valid.min() >= 0:
    ok(f"NO3 min = {no3_valid.min():.4f} ≥ 0 (após clipping)")
else:
    erro(f"NO3 min = {no3_valid.min():.4f} < 0!")

if no3_valid.max() < 1000:
    ok(f"NO3 max = {no3_valid.max():.2f} mg-N/L")
else:
    aviso(f"NO3 max = {no3_valid.max():.2f} mg-N/L (> 1000 — verificar)")

# ── V8. Todas as bacias na lista final ────────────────────────────────
print("\nV8. Verificando bacias na lista final...")
lista_final = pd.read_csv(E6 / "e6_02_lista_final.csv",
                           dtype={"Gauge-ID": str})
gauge_ids_lista = set(lista_final["Gauge-ID"])
gauge_ids_pickle = set(basin_list)

if gauge_ids_pickle == gauge_ids_lista:
    ok(f"Bacias no pickle = bacias na lista final ({len(gauge_ids_pickle)})")
else:
    faltam = gauge_ids_lista - gauge_ids_pickle
    sobram = gauge_ids_pickle - gauge_ids_lista
    if faltam:
        erro(f"{len(faltam)} bacias na lista final ausentes do pickle")
    if sobram:
        erro(f"{len(sobram)} bacias no pickle ausentes da lista final")

# ── Resumo final ──────────────────────────────────────────────────────
lines = []
def p(text=""):
    print(text)
    lines.append(text)

p("\n" + "=" * 60)
p("E8-01 — VERIFICAÇÃO DO PICKLE")
p("=" * 60)
p(f"\n  Erros:  {len(erros)}")
p(f"  Avisos: {len(avisos)}")

if erros:
    p("\n─── ERROS ───")
    for e in erros:
        p(f"  ✗ {e}")

if avisos:
    p("\n─── AVISOS ───")
    for a in avisos:
        p(f"  ⚠ {a}")

if not erros:
    p("\n✓ PICKLE VERIFICADO — pronto para uso no dMG.")
else:
    p("\n✗ PICKLE COM ERROS — corrigir antes de usar.")

# Salvar
with open(OUT / "e8_01_verificacao.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
with open(LOGS / f"e8_01_verificar_pickle_{ts}.log", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"\nLog salvo em {LOGS}")

print(f"\n{'✓' if not erros else '✗'} E8-01 concluído. "
      f"{len(erros)} erros, {len(avisos)} avisos.")
