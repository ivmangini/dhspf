"""
E4 passo 5 — Limpeza do nitrato (valores corrigidos)
=====================================================
Entrada : WQP_US_NO3_corrigido.csv  (saída de e4_03)
          e4_04_limites_deteccao.csv (saída de e4_04)
          e4_04_outliers_mad.csv     (saída de e4_04)

Decisões aplicadas (2026-11-10):
  D1. Negativos (21 reg)  → NaN
  D2. Zeros (22 reg)      → NaN  (perda em log possível)
  D3. Extremos > 100      → NaN  + coluna 'extremo'
  D4. Limites de detecção  → coluna 'censurado' (frac_no_minimo ≥ 10%)
  D5. Outliers MAD         → coluna 'z_mad' (|z| > 4 calculado em log10)

Saídas (01_intermediarios/e4_nitrato/):
  - WQP_US_NO3_limpo.csv  (todas as colunas originais + marcas + NO3 limpo)
  - e4_05_resumo_limpeza.csv
  - log em docs/logs/

Não altera os arquivos de entrada.
"""
# ── Configuração ────────────────────────────────────────────────────
from pathlib import Path
import pandas as pd
import numpy as np
import datetime, sys, io

RAIZ = Path(r"C:\Users\Ivan\Desktop\HSPF")
INTERMEDIARIOS = RAIZ / "dados" / "01_intermediarios" / "e4_nitrato"
ENTRADA = INTERMEDIARIOS / "WQP_US_NO3_corrigido.csv"
DETECCAO = INTERMEDIARIOS / "e4_04_limites_deteccao.csv"
DOCS = RAIZ / "docs"
LOGS = DOCS / "logs"

# Limiares (iguais ao e4_04)
LIMIAR_EXTREMO_MG = 100.0
LIMIAR_MAD_Z = 4.0
LIMIAR_MAD_Z_SEVERO = 6.0
FRAC_MIN_DETECCAO = 0.10
MIN_REGISTROS_OUTLIER = 10

SAIDA = INTERMEDIARIOS / "WQP_US_NO3_limpo.csv"

# ── Log ─────────────────────────────────────────────────────────────
LOGS.mkdir(parents=True, exist_ok=True)
log_buf = io.StringIO()
def log(msg=""):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    linha = f"[{ts}] {msg}"
    print(linha)
    log_buf.write(linha + "\n")

log("=" * 70)
log("E4 passo 5 — Limpeza do nitrato")
log("=" * 70)

# ── Verificar existência ────────────────────────────────────────────
if SAIDA.exists():
    log(f"ERRO: {SAIDA.name} já existe. Apague manualmente para rerodar.")
    sys.exit(1)

for arq in [ENTRADA, DETECCAO]:
    if not arq.exists():
        log(f"ERRO: {arq} não encontrado.")
        sys.exit(1)

# ── Leitura ─────────────────────────────────────────────────────────
df = pd.read_csv(ENTRADA, parse_dates=["Date"])
N = len(df)
log(f"Lido: {N:,} registros, {df['Gauge-ID'].nunique()} postos")

COL_VALOR = "Nitrate(mg-N/l)"  # valor corrigido
COL_ORIG = "valor_original"

# ── Coluna de trabalho (valor limpo) ────────────────────────────────
df["NO3_limpo"] = df[COL_VALOR].copy()

# ── D1. Negativos → NaN ────────────────────────────────────────────
mask_neg = df["NO3_limpo"] < 0
n_neg = mask_neg.sum()
df.loc[mask_neg, "NO3_limpo"] = np.nan
log(f"D1. Negativos → NaN: {n_neg} registros")

# ── D2. Zeros → NaN ────────────────────────────────────────────────
mask_zero = df["NO3_limpo"] == 0
n_zero = mask_zero.sum()
df.loc[mask_zero, "NO3_limpo"] = np.nan
log(f"D2. Zeros → NaN: {n_zero} registros")

# ── D3. Extremos > 100 → NaN + marca ───────────────────────────────
df["extremo"] = False
mask_ext = df["NO3_limpo"] > LIMIAR_EXTREMO_MG
n_ext = mask_ext.sum()
df.loc[mask_ext, "extremo"] = True
df.loc[mask_ext, "NO3_limpo"] = np.nan
log(f"D3. Extremos > {LIMIAR_EXTREMO_MG} → NaN: {n_ext} registros em "
    f"{df.loc[mask_ext, 'Gauge-ID'].nunique()} postos")

# ── D4. Limites de detecção → marca 'censurado' ────────────────────
df_det = pd.read_csv(DETECCAO)
# Postos com frac_no_minimo >= limiar
postos_ld = df_det.loc[df_det["frac_no_minimo"] >= FRAC_MIN_DETECCAO,
                        ["Gauge-ID", "minimo", "frac_no_minimo"]].copy()
postos_ld = postos_ld.rename(columns={"minimo": "ld_valor", "frac_no_minimo": "ld_frac"})

df["censurado"] = False
n_censurado = 0
for _, row in postos_ld.iterrows():
    gid = row["Gauge-ID"]
    ld = row["ld_valor"]
    mask = (df["Gauge-ID"] == gid) & (df["NO3_limpo"] == ld)
    n_censurado += mask.sum()
    df.loc[mask, "censurado"] = True

log(f"D4. Limites de detecção: {len(postos_ld)} postos marcados, "
    f"{n_censurado} registros com censurado=True")

# ── D5. Outliers MAD → coluna z_mad ────────────────────────────────
log("D5. Calculando z-scores MAD em log10 por posto...")
df["z_mad"] = np.nan

pos_mask = df["NO3_limpo"] > 0  # só positivos não-NaN
postos_grupo = df.loc[pos_mask].groupby("Gauge-ID")

n_outliers = 0
n_severos = 0

for gid, g in postos_grupo:
    vals = g["NO3_limpo"].values
    n = len(vals)
    if n < MIN_REGISTROS_OUTLIER:
        continue

    log_vals = np.log10(vals)
    med_log = np.median(log_vals)
    mad = np.median(np.abs(log_vals - med_log))

    if mad < 1e-10:
        continue

    z = (log_vals - med_log) / (1.4826 * mad)
    df.loc[g.index, "z_mad"] = z

    n_outliers += (np.abs(z) > LIMIAR_MAD_Z).sum()
    n_severos += (np.abs(z) > LIMIAR_MAD_Z_SEVERO).sum()

log(f"D5. Outliers MAD: {n_outliers} com |z| > {LIMIAR_MAD_Z}, "
    f"{n_severos} severos (|z| > {LIMIAR_MAD_Z_SEVERO})")
log(f"    z_mad preenchido em {df['z_mad'].notna().sum()} registros")

# ── Motivo da remoção ───────────────────────────────────────────────
df["motivo_nan"] = ""
df.loc[mask_neg, "motivo_nan"] = "negativo"
df.loc[mask_zero, "motivo_nan"] = "zero"
df.loc[mask_ext, "motivo_nan"] = "extremo"

# ── Contagens finais ────────────────────────────────────────────────
n_validos = df["NO3_limpo"].notna().sum()
n_nan = df["NO3_limpo"].isna().sum()
n_nan_original = n_neg + n_zero + n_ext  # todos criados neste script

log(f"\n── RESUMO FINAL ──")
log(f"Registros totais:     {N:,}")
log(f"→ NaN (removidos):    {n_nan} ({n_neg} neg + {n_zero} zero + {n_ext} extremo)")
log(f"→ Válidos:            {n_validos:,}")
log(f"→ Com censurado=True: {n_censurado}")
log(f"→ Com |z_mad| > 4:    {n_outliers}")
log(f"→ Com |z_mad| > 6:    {n_severos}")

# Estatísticas do valor limpo
vals_limpos = df["NO3_limpo"].dropna().values
log(f"\nEstatísticas NO3_limpo (válidos):")
for nome, val in [("n", len(vals_limpos)), ("min", vals_limpos.min()),
                   ("p1", np.percentile(vals_limpos, 1)),
                   ("p25", np.percentile(vals_limpos, 25)),
                   ("p50", np.percentile(vals_limpos, 50)),
                   ("p75", np.percentile(vals_limpos, 75)),
                   ("p99", np.percentile(vals_limpos, 99)),
                   ("max", vals_limpos.max()),
                   ("mean", vals_limpos.mean())]:
    if isinstance(val, (int, np.integer)):
        log(f"  {nome}: {val:,}")
    else:
        log(f"  {nome}: {val:.6f}")

# Mediana das medianas por posto
meds = df.groupby("Gauge-ID")["NO3_limpo"].median()
log(f"\nMediana das medianas por posto: {meds.median():.4f}")

# Postos que ficaram sem nenhum registro válido
postos_sem = meds[meds.isna()].index.tolist()
log(f"Postos sem nenhum registro válido após limpeza: {len(postos_sem)}")
if postos_sem:
    for p in postos_sem:
        log(f"  {p}")

# ── Resumo por posto ───────────────────────────────────────────────
resumo_rows = []
for gid, g in df.groupby("Gauge-ID"):
    n_total = len(g)
    n_val = g["NO3_limpo"].notna().sum()
    n_rm = n_total - n_val
    resumo_rows.append({
        "Gauge-ID": gid,
        "n_total": n_total,
        "n_validos": n_val,
        "n_removidos": n_rm,
        "n_censurados": g["censurado"].sum(),
        "n_outliers_z4": (g["z_mad"].abs() > LIMIAR_MAD_Z).sum(),
        "n_outliers_z6": (g["z_mad"].abs() > LIMIAR_MAD_Z_SEVERO).sum(),
        "mediana_limpa": g["NO3_limpo"].median(),
        "agencia": g["agencia"].iloc[0],
        "grupo": g["grupo"].iloc[0],
    })

df_resumo = pd.DataFrame(resumo_rows)
df_resumo.to_csv(INTERMEDIARIOS / "e4_05_resumo_limpeza.csv", index=False)
log(f"\nSalvo: e4_05_resumo_limpeza.csv ({len(df_resumo)} postos)")

# ── Salvar arquivo limpo ────────────────────────────────────────────
# Colunas de saída
cols_saida = [
    "Gauge-ID", "Date", "Lat", "Lon", "State",
    "Nitrate(mg-N/l)",    # valor corrigido (de e4_03)
    "valor_original",      # valor do IWAND original
    "agencia", "grupo", "corrigido",
    "NO3_limpo",           # valor após limpeza (NaN onde removido)
    "motivo_nan",          # razão da remoção
    "extremo",             # True se > 100 mg-N/L
    "censurado",           # True se = limite de detecção
    "z_mad",               # z-score MAD em log10
]

df[cols_saida].to_csv(SAIDA, index=False)
log(f"Salvo: {SAIDA.name} ({len(df):,} registros)")

# ── Salvar log ──────────────────────────────────────────────────────
log_path = LOGS / f"e4_05_limpeza_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
with open(log_path, "w", encoding="utf-8") as f:
    f.write(log_buf.getvalue())
log(f"\nLog salvo: {log_path}")
log("CONCLUÍDO.")
