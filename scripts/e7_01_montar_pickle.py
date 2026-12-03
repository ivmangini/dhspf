"""
e7_01_montar_pickle.py — Montagem do pickle e arquivos finais para o dMG (E7).

Formato do dMG (HydroLoader):
  pickle = (forcings, target, attributes)
  forcings: float32 [N_bacias, N_dias, N_forcantes]
  target:   float32 [N_bacias, N_dias, N_alvos]    (NaN onde não há obs)
  attributes: float32 [N_bacias, N_features]

Variáveis de forçantes (14):
  [0..5]  clima E2: PREC, GATMP, DTMPG, WINMOV, SOLRAD, PETINP
  [6..13] N diário E3: DEP_N, FERTAG_N, FERTDEV_N, FIX_N,
                        HUMAN_N, LVST_N, UPTAKE_N, SURPLUS_N

Variáveis-alvo (2):
  [0] vazão em mm/dia (q_mm_dia, E1)
  [1] NO3-N em mg-N/L (WQP limpo, E4)

Ambos os alvos são esparsos (NaN onde não há observação).

Entradas:
  - e6_02_lista_final.csv (911 postos selecionados)
  - e6_02_mapeamento_indice.csv (idx ↔ Gauge-ID)
  - e6_03_folds.csv (atribuição de fold)
  - e6_03_periodos.csv (treino/teste)
  - e2_03_forcantes_hspf.npy [1877, 16071, 6]
  - e2_03_postos.csv (ordem original 1877)
  - e2_03_metadados.json
  - e3_02_n_diario_uniforme.npy [1877, 16071, 8]
  - e3_02_metadados.json (nomes das variáveis N)
  - e5_atributos.npy [1877, 90]
  - e5_atributos_selecionados.csv (nomes das features)
  - e1_07_vazao_diaria.parquet
  - WQP_US_NO3_limpo.csv

Saídas (em dados/02_modelo_input/):
  - iwand_nitrogen.pkl — pickle (forcings, target, attributes)
  - gage_id.npy — array de Gauge-ID (string), na ordem do mapeamento
  - basin_list.txt — lista de Gauge-ID (um por linha)
  - folds.npy — array de fold por bacia [911]
  - periodos.json — datas de treino/teste
  - metadados_pickle.json — nomes de variáveis, unidades, dimensões
  - e7_01_resumo.txt

Requer: ambiente dhspf-dados. Não altera dados anteriores.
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
E6 = INTERMEDIARIOS / "e6_selecao"
E2 = INTERMEDIARIOS / "e2_clima"
E3 = INTERMEDIARIOS / "e3_nitrogenio"
E5 = INTERMEDIARIOS / "e5_atributos"
E1 = INTERMEDIARIOS / "e1_vazao"
E4 = INTERMEDIARIOS / "e4_nitrato"

OUT = DADOS / "02_modelo_input"
OUT.mkdir(parents=True, exist_ok=True)

# ── Calendário ────────────────────────────────────────────────────────
DATA_INICIO = "1980-01-01"
DATA_FIM = "2023-12-31"
datas = pd.date_range(DATA_INICIO, DATA_FIM, freq="D")
N_DIAS = len(datas)
print(f"Calendário: {DATA_INICIO} a {DATA_FIM}, {N_DIAS} dias")

# ── 1. Ler seleção de bacias ─────────────────────────────────────────
print("\n1. Lendo seleção de bacias...")
lista = pd.read_csv(E6 / "e6_02_lista_final.csv",
                    dtype={"Gauge-ID": str, "COMID": str})
mapeamento = pd.read_csv(E6 / "e6_02_mapeamento_indice.csv",
                         dtype={"Gauge-ID": str})
folds_df = pd.read_csv(E6 / "e6_03_folds.csv",
                       dtype={"Gauge-ID": str})
N_BACIAS = len(lista)
print(f"  {N_BACIAS} bacias selecionadas")

# ── 2. Mapear idx selecionado → posição no array original (1877) ─────
print("\n2. Mapeando posições nos arrays originais...")

# Ordem original (1877 postos, mesma em e2, e3, e5)
postos_orig = pd.read_csv(E2 / "e2_03_postos.csv", dtype={"Gauge-ID": str})
print(f"  Array original: {len(postos_orig)} postos")

# Criar mapa: Gauge-ID → posição no array original
gaugeid_to_pos_orig = {gid: i for i, gid in enumerate(postos_orig["Gauge-ID"])}

# Para cada bacia selecionada (em ordem idx 0..910), encontrar posição original
pos_orig = []
for _, row in mapeamento.iterrows():
    gid = row["Gauge-ID"]
    if gid not in gaugeid_to_pos_orig:
        raise ValueError(f"Gauge-ID {gid} não encontrado no array original!")
    pos_orig.append(gaugeid_to_pos_orig[gid])

pos_orig = np.array(pos_orig, dtype=np.int64)
print(f"  Mapeamento OK: {len(pos_orig)} posições")

# ── 3. Montar forcings [911, 16071, 14] ──────────────────────────────
print("\n3. Montando forcings...")

# 3a. Clima (6 var)
print("  Carregando clima E2...")
clima_full = np.load(E2 / "e2_03_forcantes_hspf.npy")  # [1877, 16071, 6]
print(f"    Forma original: {clima_full.shape}")
clima_sel = clima_full[pos_orig]  # [911, 16071, 6]
print(f"    Forma selecionada: {clima_sel.shape}")

# Verificar NaN
n_nan_clima = np.isnan(clima_sel).sum()
print(f"    NaN no clima: {n_nan_clima}")
assert n_nan_clima == 0, "NaN nas forçantes climáticas!"

# Nomes das variáveis clima
with open(E2 / "e2_03_metadados.json", "r") as f:
    meta_clima = json.load(f)
vars_clima = meta_clima["variaveis"]
print(f"    Variáveis clima: {vars_clima}")

# Liberar memória
del clima_full

# 3b. N diário (8 var)
print("  Carregando N diário E3...")
n_full = np.load(E3 / "e3_02_n_diario_uniforme.npy")  # [1877, 16071, 8]
print(f"    Forma original: {n_full.shape}")
n_sel = n_full[pos_orig]  # [911, 16071, 8]
print(f"    Forma selecionada: {n_sel.shape}")

# Verificar NaN
n_nan_n = np.isnan(n_sel).sum()
print(f"    NaN no N: {n_nan_n}")
assert n_nan_n == 0, "NaN nas forçantes de N!"

# Nomes das variáveis N (ler do metadados da E3)
with open(E3 / "e3_02_metadados.json", "r") as f_meta:
    meta_n = json.load(f_meta)
vars_n = meta_n["variaveis"]
# Deve ser: DEP_N, FERTAG_N, FERTDEV_N, FIX_N, HUMAN_N, LVST_N, UPTAKE_N, SURPLUS_N
assert len(vars_n) == 8, f"Esperado 8 variáveis N, obtido {len(vars_n)}"
print(f"    Variáveis N: {vars_n}")

del n_full

# 3c. Concatenar
print("  Concatenando clima + N...")
forcings = np.concatenate([clima_sel, n_sel], axis=2)  # [911, 16071, 14]
print(f"    Forma final forcings: {forcings.shape}")
assert forcings.shape == (N_BACIAS, N_DIAS, 14), \
    f"Forma inesperada: {forcings.shape}"
assert forcings.dtype == np.float32

del clima_sel, n_sel

# ── 4. Montar target [911, 16071, 2] ─────────────────────────────────
print("\n4. Montando target...")
target = np.full((N_BACIAS, N_DIAS, 2), np.nan, dtype=np.float32)

# 4a. Vazão (mm/dia)
print("  Carregando vazão E1...")
vazao = pd.read_parquet(E1 / "e1_07_vazao_diaria.parquet")
vazao["data"] = pd.to_datetime(vazao["data"])
print(f"    {len(vazao)} registros de vazão")

# Mapa de data → índice no calendário
data_to_idx = {d: i for i, d in enumerate(datas)}

n_vazao_preenchidos = 0
for new_idx, row in mapeamento.iterrows():
    gid = row["Gauge-ID"]
    sub = vazao[vazao["Gauge-ID"] == gid]
    if len(sub) == 0:
        continue
    for _, r in sub.iterrows():
        d = r["data"]
        if d in data_to_idx:
            val = r["q_mm_dia"]
            if pd.notna(val):
                target[new_idx, data_to_idx[d], 0] = val
                n_vazao_preenchidos += 1

pct_vazao = n_vazao_preenchidos / (N_BACIAS * N_DIAS) * 100
print(f"    Preenchidos: {n_vazao_preenchidos} ({pct_vazao:.2f}%)")

del vazao

# 4b. NO3-N (mg-N/L)
print("  Carregando NO3 limpo E4...")
no3 = pd.read_csv(E4 / "WQP_US_NO3_limpo.csv",
                   dtype={"Gauge-ID": str},
                   parse_dates=["Date"])
print(f"    {len(no3)} registros de NO3")

# Filtrar apenas bacias selecionadas
gauge_ids_sel = set(mapeamento["Gauge-ID"].values)
no3_sel = no3[no3["Gauge-ID"].isin(gauge_ids_sel)]
print(f"    {len(no3_sel)} registros nas bacias selecionadas")

# Mapa Gauge-ID → idx selecionado
gaugeid_to_new_idx = {gid: idx for idx, gid in
                       zip(mapeamento["idx"], mapeamento["Gauge-ID"])}

n_no3_preenchidos = 0
n_no3_descartados = 0
for _, r in no3_sel.iterrows():
    gid = r["Gauge-ID"]
    d = r["Date"]
    if gid in gaugeid_to_new_idx and d in data_to_idx:
        val = r["NO3_limpo"]
        if pd.notna(val):
            new_idx = gaugeid_to_new_idx[gid]
            target[new_idx, data_to_idx[d], 1] = val
            n_no3_preenchidos += 1
        else:
            n_no3_descartados += 1
print(f"    Descartados (NaN em NO3_limpo): {n_no3_descartados}")

pct_no3 = n_no3_preenchidos / (N_BACIAS * N_DIAS) * 100
print(f"    Preenchidos: {n_no3_preenchidos} ({pct_no3:.2f}%)")

# Clipar NO3 < 0 a 0.0 (artefato analítico; concentração não pode ser negativa)
no3_vals_tmp = target[:, :, 1]
no3_neg_mask = (~np.isnan(no3_vals_tmp)) & (no3_vals_tmp < 0)
n_no3_neg = no3_neg_mask.sum()
if n_no3_neg > 0:
    neg_vals = no3_vals_tmp[no3_neg_mask]
    print(f"    AVISO: {n_no3_neg} valores de NO3 negativos "
          f"(min={neg_vals.min():.6f}). Clipados a 0.0.")
    target[:, :, 1] = np.where(no3_neg_mask, 0.0, no3_vals_tmp)

del no3, no3_sel

# Resumo do target
print(f"\n  Target forma: {target.shape}")
print(f"  Vazão: {n_vazao_preenchidos} obs, "
      f"NaN = {np.isnan(target[:,:,0]).sum()}/{N_BACIAS * N_DIAS}")
print(f"  NO3:   {n_no3_preenchidos} obs, "
      f"NaN = {np.isnan(target[:,:,1]).sum()}/{N_BACIAS * N_DIAS}")

# ── 5. Montar attributes [911, 90] ───────────────────────────────────
print("\n5. Montando attributes...")
attr_full = np.load(E5 / "e5_atributos.npy")  # [1877, 90]
print(f"  Forma original: {attr_full.shape}")
attributes = attr_full[pos_orig]  # [911, 90]
print(f"  Forma selecionada: {attributes.shape}")

n_nan_attr = np.isnan(attributes).sum()
print(f"  NaN nos atributos: {n_nan_attr}")
assert n_nan_attr == 0, "NaN nos atributos!"

# Nomes das features
feat_map = pd.read_csv(E5 / "e5_atributos_selecionados.csv")
vars_attr = feat_map["nome"].tolist()
print(f"  {len(vars_attr)} features")

del attr_full

# ── 6. Verificações finais ───────────────────────────────────────────
print("\n6. Verificações finais...")

# V1: dimensões
assert forcings.shape[0] == N_BACIAS
assert target.shape[0] == N_BACIAS
assert attributes.shape[0] == N_BACIAS
assert forcings.shape[1] == N_DIAS
assert target.shape[1] == N_DIAS
print(f"  V1: Dimensões consistentes ({N_BACIAS} bacias, {N_DIAS} dias) ✓")

# V2: dtype
assert forcings.dtype == np.float32
assert target.dtype == np.float32
assert attributes.dtype == np.float32
print(f"  V2: Todos float32 ✓")

# V3: sem NaN/Inf nas forcings e attributes
assert not np.any(np.isnan(forcings)), "NaN nas forcings!"
assert not np.any(np.isinf(forcings)), "Inf nas forcings!"
assert not np.any(np.isnan(attributes)), "NaN nos attributes!"
assert not np.any(np.isinf(attributes)), "Inf nos attributes!"
print(f"  V3: Sem NaN/Inf em forcings e attributes ✓")

# V4: target tem observações
assert n_vazao_preenchidos > 0, "Nenhuma observação de vazão!"
assert n_no3_preenchidos > 0, "Nenhuma observação de NO3!"
print(f"  V4: Target com observações (vazão={n_vazao_preenchidos}, "
      f"NO3={n_no3_preenchidos}) ✓")

# V5: vazão não-negativa onde presente (pode ter negativo por flag, mas checar)
vazao_vals = target[:, :, 0]
vazao_valid = vazao_vals[~np.isnan(vazao_vals)]
n_neg = (vazao_valid < 0).sum()
print(f"  V5: Vazão negativa: {n_neg} de {len(vazao_valid)} obs "
      f"({n_neg/len(vazao_valid)*100:.3f}%)")

# V6: NO3 não-negativo (após clipping)
no3_vals = target[:, :, 1]
no3_valid = no3_vals[~np.isnan(no3_vals)]
n_neg_no3 = (no3_valid < 0).sum()
print(f"  V6: NO3 negativo após clipping: {n_neg_no3} de {len(no3_valid)} obs")
assert n_neg_no3 == 0, "NO3 negativo após clipping!"

# ── 7. Salvar ─────────────────────────────────────────────────────────
print("\n7. Salvando...")

# 7a. Pickle
data_tuple = (forcings, target, attributes)
pkl_path = OUT / "iwand_nitrogen.pkl"
with open(pkl_path, "wb") as f:
    pickle.dump(data_tuple, f, protocol=4)
pkl_size = pkl_path.stat().st_size / (1024**3)
print(f"  Pickle: {pkl_path} ({pkl_size:.2f} GB)")

# 7b. gage_id.npy (Gauge-ID como string, na ordem do mapeamento)
gage_ids = mapeamento["Gauge-ID"].values.astype(str)
np.save(OUT / "gage_id.npy", gage_ids)
print(f"  gage_id.npy: {len(gage_ids)} bacias (dtype={gage_ids.dtype})")

# 7c. basin_list.txt
with open(OUT / "basin_list.txt", "w") as f:
    for gid in mapeamento["Gauge-ID"]:
        f.write(f"{gid}\n")
print(f"  basin_list.txt: {N_BACIAS} linhas")

# 7d. folds.npy
folds_arr = folds_df["fold"].values.astype(np.int32)
np.save(OUT / "folds.npy", folds_arr)
print(f"  folds.npy: {len(folds_arr)} bacias, {folds_df['fold'].nunique()} folds")

# 7e. periodos.json
periodos = pd.read_csv(E6 / "e6_03_periodos.csv")
periodos_dict = {
    "treino": {"inicio": periodos.iloc[0]["inicio"],
               "fim": periodos.iloc[0]["fim"],
               "dias": int(periodos.iloc[0]["dias"])},
    "teste":  {"inicio": periodos.iloc[1]["inicio"],
               "fim": periodos.iloc[1]["fim"],
               "dias": int(periodos.iloc[1]["dias"])},
}
with open(OUT / "periodos.json", "w") as f:
    json.dump(periodos_dict, f, indent=2)
print(f"  periodos.json salvo")

# 7f. metadados_pickle.json
vars_forcantes = vars_clima + vars_n
vars_alvo = ["q_mm_dia", "NO3_mgNL"]
metadados = {
    "descricao": "IWAND-Nitrogen para dMG/dHSPF",
    "data_geracao": datetime.now().isoformat(),
    "calendario": {"inicio": DATA_INICIO, "fim": DATA_FIM, "dias": N_DIAS},
    "bacias": {
        "total": N_BACIAS,
        "fonte": "e6_02_lista_final.csv",
        "ordem": "alfabética por Gauge-ID, idx 0..910"
    },
    "forcings": {
        "forma": [N_BACIAS, N_DIAS, len(vars_forcantes)],
        "dtype": "float32",
        "variaveis": vars_forcantes,
        "unidades": {
            "PREC": "mm/dia", "GATMP": "°C", "DTMPG": "°C",
            "WINMOV": "km/dia", "SOLRAD": "Ly/dia", "PETINP": "mm/dia",
            "DEP_N": "kg-N/ha/dia", "FERTAG_N": "kg-N/ha/dia",
            "FERTDEV_N": "kg-N/ha/dia", "FIX_N": "kg-N/ha/dia",
            "HUMAN_N": "kg-N/ha/dia", "LVST_N": "kg-N/ha/dia",
            "UPTAKE_N": "kg-N/ha/dia", "SURPLUS_N": "kg-N/ha/dia"
        }
    },
    "target": {
        "forma": [N_BACIAS, N_DIAS, len(vars_alvo)],
        "dtype": "float32",
        "variaveis": vars_alvo,
        "unidades": {"q_mm_dia": "mm/dia", "NO3_mgNL": "mg-N/L"},
        "obs_vazao": n_vazao_preenchidos,
        "obs_no3": n_no3_preenchidos,
        "esparsidade_vazao": f"{(1 - n_vazao_preenchidos/(N_BACIAS*N_DIAS))*100:.2f}%",
        "esparsidade_no3": f"{(1 - n_no3_preenchidos/(N_BACIAS*N_DIAS))*100:.2f}%"
    },
    "attributes": {
        "forma": [N_BACIAS, len(vars_attr)],
        "dtype": "float32",
        "variaveis": vars_attr
    },
    "folds": {"n_folds": 5, "semente": 42},
    "notas": [
        "Forcings sem NaN; target com NaN onde não há observação.",
        "Vazão pode ter valores negativos (D12: marcados, não excluídos).",
        "NO3 é esparso (amostras discretas do WQP).",
        "N diário = N anual / dias do ano (uniforme).",
        "Forçantes de N constantes após 2017 (limitação do gTREND)."
    ]
}
with open(OUT / "metadados_pickle.json", "w", encoding="utf-8") as f:
    json.dump(metadados, f, indent=2, ensure_ascii=False)
print(f"  metadados_pickle.json salvo")

# 7g. Copiar mapeamento de índice
mapeamento.to_csv(OUT / "mapeamento_indice.csv", index=False)
print(f"  mapeamento_indice.csv copiado")

# ── 8. Resumo ─────────────────────────────────────────────────────────
lines = []
def p(text=""):
    print(text)
    lines.append(text)

p("\n" + "=" * 60)
p("E7-01 — PICKLE E ARQUIVOS FINAIS PARA O dMG")
p("=" * 60)

p(f"\n─── PICKLE ───")
p(f"  Arquivo: {pkl_path}")
p(f"  Tamanho: {pkl_size:.2f} GB")
p(f"  forcings:   float32 {list(forcings.shape)}")
p(f"  target:     float32 {list(target.shape)}")
p(f"  attributes: float32 {list(attributes.shape)}")

p(f"\n─── FORÇANTES ({len(vars_forcantes)} var) ───")
for i, v in enumerate(vars_forcantes):
    vals = forcings[:, :, i]
    p(f"  [{i:2d}] {v:25s}  min={vals.min():.4f}  max={vals.max():.4f}  "
      f"mean={vals.mean():.4f}")

p(f"\n─── ALVOS ({len(vars_alvo)} var) ───")
for i, v in enumerate(vars_alvo):
    vals = target[:, :, i]
    valid = vals[~np.isnan(vals)]
    n_obs = len(valid)
    pct = n_obs / (N_BACIAS * N_DIAS) * 100
    if len(valid) > 0:
        p(f"  [{i}] {v:15s}  obs={n_obs} ({pct:.2f}%)  "
          f"min={valid.min():.4f}  max={valid.max():.4f}  "
          f"mean={valid.mean():.4f}")
    else:
        p(f"  [{i}] {v:15s}  obs=0")

p(f"\n─── ATRIBUTOS ({len(vars_attr)} features) ───")
p(f"  min global: {attributes.min():.4f}")
p(f"  max global: {attributes.max():.4f}")

p(f"\n─── ARQUIVOS GERADOS ───")
for f_path in sorted(OUT.glob("*")):
    size = f_path.stat().st_size
    if size > 1024**2:
        p(f"  {f_path.name}: {size/(1024**2):.1f} MB")
    else:
        p(f"  {f_path.name}: {size/1024:.1f} KB")

# Salvar resumo
with open(OUT / "e7_01_resumo.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
with open(LOGS / f"e7_01_montar_pickle_{ts}.log", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"\nLog salvo em {LOGS}")

print("\n✓ E7-01 concluído.")
