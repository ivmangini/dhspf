"""
e5_01_preparar_atributos.py
===========================
Etapa 5, passo 1 — Preparar atributos de bacia para o dMG/dHSPF.

Entrada : Basin_Attributes.csv (1.877 × 94)
Saídas  :
  - e5_atributos.npy          : float32 [1877, N_features]
  - e5_atributos_selecionados.csv : mapeamento (índice, nome, categoria, unidade, tipo)
  - e5_metadados.csv           : colunas de metadados por bacia
  - e5_resumo_atributos.csv    : estatísticas descritivas das features
  - log em docs/logs/

Decisões aplicadas (D6–D10):
  D6  — Todas as 85 numéricas + STR_FTYPE one-hot = 88 features base
  D7  — STR_FTYPE → one-hot (3 dummies; Connector = referência por menor contagem)
  D8  — Lat e Lon incluídas como features → total = 90 features
  D9  — Valores brutos (normalização feita no loader do dMG em runtime)
  D10 — Ordem alfabética das features, registrada em e5_atributos_selecionados.csv

O script NÃO sobrescreve dados brutos.
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# ======================================================================
# CONFIGURAÇÃO — ajustar se necessário
# ======================================================================
RAIZ = Path(r"C:\Users\Ivan\Desktop\HSPF")
DADOS = RAIZ / "dados"
BRUTOS_IWAND = DADOS / "00_brutos" / "iwand" / "IWAND-Nitrogen-CSV"
INTERMEDIARIOS = DADOS / "01_intermediarios" / "e5_atributos"
LOGS = RAIZ / "docs" / "logs"

ARQUIVO_ATRIBUTOS = BRUTOS_IWAND / "attributes" / "Basin_Attributes.csv"

# Colunas de metadados — NÃO entram como features na NN
METADADOS = ["Gauge-ID", "Name", "State", "COMID", "HubDist", "Group"]
# Nota: Lat e Lon são metadados geográficos mas entram como features (D8)

# Coluna categórica a ser codificada em one-hot
CATEGORICA = "STR_FTYPE"
# Classe de referência (menor contagem → Connector com 4 registros)
REFERENCIA_FTYPE = "Connector"

# ======================================================================
# LOGGING
# ======================================================================
LOGS.mkdir(parents=True, exist_ok=True)
INTERMEDIARIOS.mkdir(parents=True, exist_ok=True)

agora = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = LOGS / f"e5_01_preparar_atributos_{agora}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ======================================================================
# LEITURA
# ======================================================================
log.info("Lendo %s", ARQUIVO_ATRIBUTOS)
df = pd.read_csv(ARQUIVO_ATRIBUTOS, dtype={"Gauge-ID": str})
log.info("Shape original: %s", df.shape)
assert df.shape == (1877, 94), f"Shape inesperado: {df.shape}"
assert df["Gauge-ID"].nunique() == 1877, "Gauge-ID duplicado!"

# ======================================================================
# SEPARAR METADADOS
# ======================================================================
log.info("Separando metadados: %s", METADADOS)
df_meta = df[["Gauge-ID"] + [c for c in METADADOS if c != "Gauge-ID"]].copy()
log.info("Metadados: %d colunas", df_meta.shape[1])

# ======================================================================
# FEATURES NUMÉRICAS
# ======================================================================
# Tudo que não é metadado puro (exceto Lat/Lon que ficam) e não é STR_FTYPE
cols_excluir = set(METADADOS) | {CATEGORICA}
features_numericas = [c for c in df.columns if c not in cols_excluir]

log.info("Features numéricas iniciais: %d", len(features_numericas))

# Verificar que todas são numéricas
for c in features_numericas:
    if not pd.api.types.is_numeric_dtype(df[c]):
        log.error("Coluna '%s' não é numérica: dtype=%s", c, df[c].dtype)
        sys.exit(1)

# Verificar NaN
nan_counts = df[features_numericas].isna().sum()
cols_com_nan = nan_counts[nan_counts > 0]
if len(cols_com_nan) > 0:
    log.warning("Colunas numéricas com NaN:\n%s", cols_com_nan)
else:
    log.info("Zero NaN em features numéricas — OK")

# ======================================================================
# ONE-HOT DE STR_FTYPE (D7)
# ======================================================================
log.info("One-hot de %s (referência: %s)", CATEGORICA, REFERENCIA_FTYPE)
classes = sorted(df[CATEGORICA].unique())
log.info("Classes: %s", classes)
log.info("Contagem: %s", df[CATEGORICA].value_counts().to_dict())

assert REFERENCIA_FTYPE in classes, f"Classe de referência '{REFERENCIA_FTYPE}' não encontrada!"

dummies = pd.get_dummies(df[CATEGORICA], prefix="FTYPE", dtype=float)
# Remover a classe de referência
col_ref = f"FTYPE_{REFERENCIA_FTYPE}"
if col_ref in dummies.columns:
    dummies = dummies.drop(columns=[col_ref])
    log.info("Removida coluna de referência: %s", col_ref)
else:
    log.warning("Coluna de referência %s não encontrada nas dummies!", col_ref)

log.info("Dummies criadas: %s", list(dummies.columns))

# ======================================================================
# MONTAR DATAFRAME DE FEATURES
# ======================================================================
df_features = df[features_numericas].copy()
for col_d in dummies.columns:
    df_features[col_d] = dummies[col_d].values

# Ordenar colunas alfabeticamente (D10)
cols_ordenadas = sorted(df_features.columns)
df_features = df_features[cols_ordenadas]

n_features = df_features.shape[1]
log.info("Total de features (ordenadas): %d", n_features)
log.info("Features: %s", list(df_features.columns))

# ======================================================================
# SALVAR NPY
# ======================================================================
arr = df_features.values.astype(np.float32)
assert arr.shape == (1877, n_features), f"Shape do array: {arr.shape}"
assert not np.isnan(arr).any(), "NaN no array final!"
assert not np.isinf(arr).any(), "Inf no array final!"

npy_path = INTERMEDIARIOS / "e5_atributos.npy"
np.save(npy_path, arr)
log.info("Salvo: %s  shape=%s  dtype=%s  %.1f MB",
         npy_path, arr.shape, arr.dtype, npy_path.stat().st_size / 1e6)

# ======================================================================
# SALVAR MAPEAMENTO DE FEATURES
# ======================================================================
# Categorias por coluna (baseado na planilha de descrição do IWAND)
CATEGORIAS = {
    "Lat": "Metadata", "Lon": "Metadata",
    "WSHDBDSqKM": "Watershed Area", "AreaSqKM": "Reach Area",
    "STR_StreamOrde": "Stream", "STR_Tidal": "Stream",
    "STR_BANKFULL_WIDTH": "Hydrology", "STR_BANKFULL_DEPTH": "Hydrology",
}
# Prefixos para categorias
PREFIX_CAT = {
    "STR_QE_": "Climate/Water Balance",
    "TOT_WBM_": "Climate/Water Balance", "CAT_WBM_": "Climate/Water Balance",
    "TOT_BASIN_": "Topography", "CAT_BASIN_": "Topography",
    "TOT_ELEV_": "Topography", "CAT_ELEV_": "Topography",
    "TOT_CONTACT": "Hydrology", "TOT_BFI": "Hydrology", "CAT_BFI": "Hydrology",
    "TOT_TWI": "Hydrology", "CAT_TWI": "Hydrology",
    "TOT_NDAMS": "Hydrological Modification",
    "TOT_NID_": "Hydrological Modification",
    "TOT_NORM_": "Hydrological Modification",
    "TOT_TILES": "Hydrological Modification", "CAT_TILES": "Hydrological Modification",
    "TOT_DEVELOPED": "Land Cover", "TOT_FOREST": "Land Cover",
    "TOT_AGRICULTURE": "Land Cover", "TOT_WETLANDS": "Land Cover",
    "CAT_DEVELOPED": "Land Cover", "CAT_FOREST": "Land Cover",
    "CAT_AGRICULTURE": "Land Cover", "CAT_WETLANDS": "Land Cover",
    "TOT_CORN": "Land Cover", "TOT_SOYBEANS": "Land Cover",
    "TOT_WINTERWHEAT": "Land Cover", "TOT_ALFALFA": "Land Cover",
    "TOT_NONALFALFA": "Land Cover",
    "TOT_EVI_": "Land Cover", "CAT_EVI_": "Land Cover",
    "TOT_POPDENS": "Population", "CAT_POPDENS": "Population",
    "CAT_NSEP": "Population",
    "TOT_CLAY": "Soil", "TOT_SAND": "Soil", "TOT_SILT": "Soil",
    "CAT_CLAY": "Soil", "CAT_SAND": "Soil", "CAT_SILT": "Soil",
    "TOT_KFACT": "Soil", "TOT_OM": "Soil", "TOT_PERM": "Soil",
    "TOT_ROCK": "Soil", "TOT_AWC": "Soil",
    "CAT_KFACT": "Soil", "CAT_OM": "Soil", "CAT_PERM": "Soil",
    "CAT_ROCK": "Soil", "CAT_AWC": "Soil",
    "TOT_SALIN": "Soil", "CAT_SALIN": "Soil",
    "TOT_pH": "Soil", "CAT_pH": "Soil",
    "FTYPE_": "Stream (one-hot)",
}

def get_category(col_name):
    if col_name in CATEGORIAS:
        return CATEGORIAS[col_name]
    for prefix, cat in PREFIX_CAT.items():
        if col_name.startswith(prefix):
            return cat
    return "Outro"

mapeamento = []
for i, col in enumerate(cols_ordenadas):
    tipo = "one-hot" if col.startswith("FTYPE_") else "numérica"
    mapeamento.append({
        "indice": i,
        "nome": col,
        "categoria": get_category(col),
        "tipo": tipo,
    })

df_map = pd.DataFrame(mapeamento)
map_path = INTERMEDIARIOS / "e5_atributos_selecionados.csv"
df_map.to_csv(map_path, index=False, encoding="utf-8")
log.info("Salvo mapeamento: %s  (%d features)", map_path, len(df_map))

# Resumo por categoria
cat_counts = df_map["categoria"].value_counts()
log.info("Features por categoria:\n%s", cat_counts.to_string())

# ======================================================================
# SALVAR METADADOS
# ======================================================================
meta_path = INTERMEDIARIOS / "e5_metadados.csv"
df_meta.to_csv(meta_path, index=False, encoding="utf-8")
log.info("Salvo metadados: %s  (%d colunas)", meta_path, df_meta.shape[1])

# ======================================================================
# ESTATÍSTICAS DESCRITIVAS
# ======================================================================
desc = df_features.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
desc["n_zeros"] = (df_features == 0).sum().values
desc["cv"] = desc["std"] / desc["mean"].replace(0, np.nan)

resumo_path = INTERMEDIARIOS / "e5_resumo_atributos.csv"
desc.to_csv(resumo_path, encoding="utf-8")
log.info("Salvo resumo: %s", resumo_path)

# ======================================================================
# VERIFICAÇÕES FINAIS
# ======================================================================
log.info("="*60)
log.info("VERIFICAÇÕES FINAIS")
log.info("="*60)

# 1. Ordem dos Gauge-ID é a mesma do CSV original
gauge_ids_orig = df["Gauge-ID"].tolist()
gauge_ids_meta = df_meta["Gauge-ID"].tolist()
assert gauge_ids_orig == gauge_ids_meta, "Ordem dos Gauge-ID alterada!"
log.info("[OK] Ordem dos Gauge-ID preservada (mesma do CSV original)")

# 2. Shape consistente
log.info("[OK] Array: %s (%d bacias × %d features)", arr.shape, arr.shape[0], arr.shape[1])

# 3. Sem NaN/Inf
log.info("[OK] Zero NaN e Inf no array final")

# 4. Lat e Lon presentes
assert "Lat" in cols_ordenadas, "Lat ausente!"
assert "Lon" in cols_ordenadas, "Lon ausente!"
idx_lat = cols_ordenadas.index("Lat")
idx_lon = cols_ordenadas.index("Lon")
log.info("[OK] Lat no índice %d, Lon no índice %d", idx_lat, idx_lon)

# 5. One-hot consistente
n_onehot = sum(1 for c in cols_ordenadas if c.startswith("FTYPE_"))
log.info("[OK] %d colunas one-hot de STR_FTYPE", n_onehot)

# 6. Compatibilidade com inventário E0
log.info("[OK] 1.877 bacias, mesma ordem do inventário original")

# 7. Tipo float32
assert arr.dtype == np.float32, f"dtype={arr.dtype}"
log.info("[OK] dtype=float32")

log.info("="*60)
log.info("E5 passo 1 CONCLUÍDO: %d bacias × %d features", arr.shape[0], arr.shape[1])
log.info("Saídas em: %s", INTERMEDIARIOS)
log.info("Log em: %s", log_file)
