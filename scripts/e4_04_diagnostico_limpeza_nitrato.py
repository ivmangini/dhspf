"""
E4 passo 4 — Diagnóstico para limpeza do nitrato (valores corrigidos)
======================================================================
Entrada : WQP_US_NO3_corrigido.csv  (saída de e4_03)
Objetivo: gerar relatório completo sobre registros que precisam de
          decisão de limpeza antes da montagem do alvo do modelo.

Categorias analisadas:
  1. Negativos  (21 registros, herdados do original)
  2. Zeros      (registros com valor == 0)
  3. Valores extremos (> limiar, antes e depois da correção)
  4. Limites de detecção (mínimo repetido por posto)
  5. Outliers por posto (MAD-based z-score em log10)

Saídas (01_intermediarios/e4_nitrato/):
  - e4_04_negativos.csv
  - e4_04_zeros.csv
  - e4_04_extremos.csv
  - e4_04_limites_deteccao.csv
  - e4_04_outliers_mad.csv
  - e4_04_resumo_por_posto.csv
  - e4_04_resumo_geral.csv
  - log em docs/logs/

Não altera os dados de entrada.
"""
# ── Configuração ────────────────────────────────────────────────────
from pathlib import Path
import pandas as pd
import numpy as np
import datetime, sys, io

# Caminhos (editar aqui se necessário)
RAIZ = Path(r"C:\Users\Ivan\Desktop\HSPF")
INTERMEDIARIOS = RAIZ / "dados" / "01_intermediarios" / "e4_nitrato"
ENTRADA = INTERMEDIARIOS / "WQP_US_NO3_corrigido.csv"
DOCS = RAIZ / "docs"
LOGS = DOCS / "logs"

# Limiares configuráveis
LIMIAR_EXTREMO_MG = 100.0      # mg-N/L — registros acima deste valor
LIMIAR_EXTREMO_BAIXO = 50.0    # segundo limiar para contexto
LIMIAR_MAD_Z = 4.0             # z-score MAD para marcar como outlier
LIMIAR_MAD_Z_SEVERO = 6.0      # z-score MAD para outlier severo
FRAC_MIN_DETECCAO = 0.10       # fração mínima de registros = mínimo para classificar como limite de detecção
MIN_REGISTROS_OUTLIER = 10     # mínimo de registros positivos por posto para calcular MAD

# ── Log ─────────────────────────────────────────────────────────────
LOGS.mkdir(parents=True, exist_ok=True)
log_buf = io.StringIO()
def log(msg=""):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    linha = f"[{ts}] {msg}"
    print(linha)
    log_buf.write(linha + "\n")

log("=" * 70)
log("E4 passo 4 — Diagnóstico de limpeza do nitrato (corrigido)")
log("=" * 70)

# ── Leitura ─────────────────────────────────────────────────────────
if not ENTRADA.exists():
    log(f"ERRO: {ENTRADA} não encontrado. Rode e4_03 antes.")
    sys.exit(1)

df = pd.read_csv(ENTRADA, parse_dates=["Date"])
N = len(df)
n_postos = df["Gauge-ID"].nunique()
log(f"Lido: {N:,} registros, {n_postos} postos")
log(f"Colunas: {list(df.columns)}")

# Coluna de valor corrigido
COL_VALOR = "Nitrate(mg-N/l)"   # já é o valor corrigido no e4_03
COL_ORIG = "valor_original"
COL_GRUPO = "grupo"
COL_AGENCIA = "agencia"

# ── 1. Negativos ────────────────────────────────────────────────────
log("\n── 1. NEGATIVOS ──")
neg = df[df[COL_VALOR] < 0].copy()
log(f"Registros negativos: {len(neg)}")
if len(neg) > 0:
    log(f"  Postos: {neg['Gauge-ID'].nunique()}")
    log(f"  Agências: {neg[COL_AGENCIA].unique().tolist()}")
    log(f"  Grupos: {neg[COL_GRUPO].unique().tolist()}")
    log(f"  Valores (corrigidos): min {neg[COL_VALOR].min():.4f}, max {neg[COL_VALOR].max():.4f}")
    log(f"  Valores (originais):  min {neg[COL_ORIG].min():.4f}, max {neg[COL_ORIG].max():.4f}")
    log(f"  Período: {neg['Date'].min().date()} a {neg['Date'].max().date()}")
    # Detalhe por posto
    for gid, g in neg.groupby("Gauge-ID"):
        log(f"    {gid}: {len(g)} reg, valor corr. [{g[COL_VALOR].min():.4f}, {g[COL_VALOR].max():.4f}], "
            f"agência {g[COL_AGENCIA].iloc[0]}, grupo {g[COL_GRUPO].iloc[0]}")
    neg.to_csv(INTERMEDIARIOS / "e4_04_negativos.csv", index=False)
    log(f"  Salvo: e4_04_negativos.csv")

# ── 2. Zeros ────────────────────────────────────────────────────────
log("\n── 2. ZEROS ──")
zeros = df[df[COL_VALOR] == 0].copy()
log(f"Registros com valor = 0: {len(zeros)}")
if len(zeros) > 0:
    log(f"  Postos: {zeros['Gauge-ID'].nunique()}")
    # Verificar se são zeros no original ou resultado da correção
    zeros_orig = zeros[zeros[COL_ORIG] == 0]
    zeros_corr = zeros[zeros[COL_ORIG] != 0]
    log(f"  Zeros no original: {len(zeros_orig)}")
    log(f"  Zeros por correção: {len(zeros_corr)}")
    log(f"  Agências: {zeros[COL_AGENCIA].value_counts().to_dict()}")
    log(f"  Grupos: {zeros[COL_GRUPO].value_counts().to_dict()}")
    # Detalhe por posto
    for gid, g in zeros.groupby("Gauge-ID"):
        n_total_posto = len(df[df["Gauge-ID"] == gid])
        log(f"    {gid}: {len(g)} zeros de {n_total_posto} registros ({100*len(g)/n_total_posto:.1f}%), "
            f"agência {g[COL_AGENCIA].iloc[0]}")
    zeros.to_csv(INTERMEDIARIOS / "e4_04_zeros.csv", index=False)
    log(f"  Salvo: e4_04_zeros.csv")

# ── 3. Valores extremos ────────────────────────────────────────────
log(f"\n── 3. VALORES EXTREMOS (> {LIMIAR_EXTREMO_MG} mg-N/L corrigido) ──")
extremos = df[df[COL_VALOR] > LIMIAR_EXTREMO_MG].copy()
log(f"Registros > {LIMIAR_EXTREMO_MG}: {len(extremos)}")
if len(extremos) > 0:
    log(f"  Postos: {extremos['Gauge-ID'].nunique()}")
    log(f"  Grupos: {extremos[COL_GRUPO].value_counts().to_dict()}")
    log(f"  Top 10 valores:")
    top10 = extremos.nlargest(10, COL_VALOR)
    for _, r in top10.iterrows():
        log(f"    {r['Gauge-ID']}: {r[COL_VALOR]:.2f} mg-N/L (orig {r[COL_ORIG]:.4f}), "
            f"{r['Date'].date()}, grupo {r[COL_GRUPO]}")

    # Contexto: comparar com a mediana do posto
    res_ext = []
    for gid, g in extremos.groupby("Gauge-ID"):
        posto_all = df[df["Gauge-ID"] == gid]
        med_posto = posto_all[COL_VALOR].median()
        for _, r in g.iterrows():
            res_ext.append({
                "Gauge-ID": gid,
                "Date": r["Date"],
                "valor_corrigido": r[COL_VALOR],
                "valor_original": r[COL_ORIG],
                "mediana_posto": med_posto,
                "razao_vs_mediana": r[COL_VALOR] / med_posto if med_posto > 0 else np.nan,
                "agencia": r[COL_AGENCIA],
                "grupo": r[COL_GRUPO],
                "corrigido": r.get("corrigido", False),
            })
    df_ext = pd.DataFrame(res_ext)
    df_ext.to_csv(INTERMEDIARIOS / "e4_04_extremos.csv", index=False)
    log(f"  Salvo: e4_04_extremos.csv ({len(df_ext)} registros)")

    # Resumo por faixa
    for limiar in [LIMIAR_EXTREMO_BAIXO, LIMIAR_EXTREMO_MG, 200, 500]:
        n_faixa = (df[COL_VALOR] > limiar).sum()
        n_postos_faixa = df.loc[df[COL_VALOR] > limiar, "Gauge-ID"].nunique()
        log(f"  > {limiar}: {n_faixa} registros em {n_postos_faixa} postos")

    # Quantos eram extremos antes da correção vs só depois?
    ext_antes = extremos[extremos[COL_ORIG] > LIMIAR_EXTREMO_MG]
    ext_so_depois = extremos[extremos[COL_ORIG] <= LIMIAR_EXTREMO_MG]
    log(f"  Já > {LIMIAR_EXTREMO_MG} no original: {len(ext_antes)} registros")
    log(f"  Ficaram > {LIMIAR_EXTREMO_MG} só após ÷0.226: {len(ext_so_depois)} registros")

# ── 4. Limites de detecção ──────────────────────────────────────────
log(f"\n── 4. LIMITES DE DETECÇÃO (mínimo repetido ≥ {FRAC_MIN_DETECCAO*100:.0f}% dos registros) ──")
pos = df[df[COL_VALOR] > 0].copy()

det_rows = []
for gid, g in pos.groupby("Gauge-ID"):
    vals = g[COL_VALOR].values
    n_total = len(vals)
    if n_total < 5:
        continue
    val_min = vals.min()
    n_min = (vals == val_min).sum()
    frac_min = n_min / n_total

    # Segundo e terceiro menores distintos
    unicos = np.sort(np.unique(vals))
    val_2 = unicos[1] if len(unicos) > 1 else np.nan
    val_3 = unicos[2] if len(unicos) > 2 else np.nan
    n_2 = (vals == val_2).sum() if not np.isnan(val_2) else 0

    det_rows.append({
        "Gauge-ID": gid,
        "n_registros_positivos": n_total,
        "minimo": val_min,
        "n_no_minimo": n_min,
        "frac_no_minimo": frac_min,
        "segundo_menor": val_2,
        "n_no_segundo": n_2,
        "terceiro_menor": val_3,
        "mediana": np.median(vals),
        "agencia": g[COL_AGENCIA].iloc[0],
        "grupo": g[COL_GRUPO].iloc[0],
    })

df_det = pd.DataFrame(det_rows)
det_flag = df_det[df_det["frac_no_minimo"] >= FRAC_MIN_DETECCAO].copy()
det_flag = det_flag.sort_values("frac_no_minimo", ascending=False)

log(f"Postos com ≥ {FRAC_MIN_DETECCAO*100:.0f}% dos registros positivos = mínimo: {len(det_flag)}")
if len(det_flag) > 0:
    log(f"  Mínimos mais frequentes (top 15 postos):")
    for _, r in det_flag.head(15).iterrows():
        log(f"    {r['Gauge-ID']}: mín {r['minimo']:.6f}, {r['n_no_minimo']}/{r['n_registros_positivos']} "
            f"({r['frac_no_minimo']*100:.1f}%), med {r['mediana']:.4f}, ag {r['agencia']}")

    # Tabela de mínimos mais comuns
    min_vals = det_flag["minimo"].value_counts().head(20)
    log(f"  Valores mínimos mais comuns entre esses postos:")
    for v, c in min_vals.items():
        # Checar se é um número "redondo" (possível limite de detecção padrão)
        log(f"    {v:.6f} mg-N/L → {c} postos (÷0.226 = {v/0.226:.4f})")

df_det.to_csv(INTERMEDIARIOS / "e4_04_limites_deteccao.csv", index=False)
log(f"  Salvo: e4_04_limites_deteccao.csv ({len(df_det)} postos)")

# ── 5. Outliers por posto (MAD em log10) ────────────────────────────
log(f"\n── 5. OUTLIERS POR POSTO (MAD z-score em log10, |z| > {LIMIAR_MAD_Z}) ──")

outlier_rows = []
resumo_outlier = []

for gid, g in pos.groupby("Gauge-ID"):
    vals = g[COL_VALOR].values
    n = len(vals)
    if n < MIN_REGISTROS_OUTLIER:
        continue

    log_vals = np.log10(vals)
    med_log = np.median(log_vals)
    mad = np.median(np.abs(log_vals - med_log))

    if mad < 1e-10:
        # MAD = 0 → todos os valores são iguais (ou quase)
        resumo_outlier.append({
            "Gauge-ID": gid, "n_positivos": n, "mediana_log10": med_log,
            "mad_log10": 0, "n_outliers": 0, "n_outliers_severos": 0,
            "n_outliers_acima": 0, "n_outliers_abaixo": 0,
        })
        continue

    # z-score normalizado (consistência com distribuição normal)
    z = (log_vals - med_log) / (1.4826 * mad)

    mask_out = np.abs(z) > LIMIAR_MAD_Z
    mask_sev = np.abs(z) > LIMIAR_MAD_Z_SEVERO
    n_out = mask_out.sum()
    n_sev = mask_sev.sum()
    n_acima = (z > LIMIAR_MAD_Z).sum()
    n_abaixo = (z < -LIMIAR_MAD_Z).sum()

    resumo_outlier.append({
        "Gauge-ID": gid, "n_positivos": n, "mediana_log10": med_log,
        "mad_log10": mad, "n_outliers": int(n_out), "n_outliers_severos": int(n_sev),
        "n_outliers_acima": int(n_acima), "n_outliers_abaixo": int(n_abaixo),
    })

    if n_out > 0:
        idx_out = g.index[mask_out]
        for i in idx_out:
            r = df.loc[i]
            outlier_rows.append({
                "Gauge-ID": gid,
                "Date": r["Date"],
                "valor_corrigido": r[COL_VALOR],
                "valor_original": r[COL_ORIG],
                "log10_valor": np.log10(r[COL_VALOR]),
                "z_mad": z[g.index.get_loc(i)],
                "mediana_posto": np.median(vals),
                "mad_posto": mad,
                "agencia": r[COL_AGENCIA],
                "grupo": r[COL_GRUPO],
                "severo": bool(np.abs(z[g.index.get_loc(i)]) > LIMIAR_MAD_Z_SEVERO),
            })

df_outliers = pd.DataFrame(outlier_rows)
df_resumo_out = pd.DataFrame(resumo_outlier)

n_postos_com_outlier = (df_resumo_out["n_outliers"] > 0).sum()
n_total_outliers = df_resumo_out["n_outliers"].sum()
n_total_severos = df_resumo_out["n_outliers_severos"].sum()
n_acima_total = df_resumo_out["n_outliers_acima"].sum()
n_abaixo_total = df_resumo_out["n_outliers_abaixo"].sum()

log(f"Postos analisados (≥ {MIN_REGISTROS_OUTLIER} positivos): {len(df_resumo_out)}")
log(f"Postos com ≥ 1 outlier (|z| > {LIMIAR_MAD_Z}): {n_postos_com_outlier}")
log(f"Total de outliers: {n_total_outliers} ({n_acima_total} acima, {n_abaixo_total} abaixo)")
log(f"Outliers severos (|z| > {LIMIAR_MAD_Z_SEVERO}): {n_total_severos}")

if len(df_outliers) > 0:
    log(f"\n  Top 15 outliers mais extremos (por |z|):")
    top_z = df_outliers.reindex(df_outliers["z_mad"].abs().sort_values(ascending=False).index).head(15)
    for _, r in top_z.iterrows():
        log(f"    {r['Gauge-ID']}: {r['valor_corrigido']:.4f} mg-N/L, z={r['z_mad']:.1f}, "
            f"med_posto={r['mediana_posto']:.4f}, {r['Date']}, {r['grupo']}")

    df_outliers.to_csv(INTERMEDIARIOS / "e4_04_outliers_mad.csv", index=False)
    log(f"  Salvo: e4_04_outliers_mad.csv ({len(df_outliers)} registros)")

# ── 6. Resumo por posto ────────────────────────────────────────────
log("\n── 6. RESUMO POR POSTO ──")

resumo_rows = []
for gid, g in df.groupby("Gauge-ID"):
    n_total = len(g)
    n_neg = (g[COL_VALOR] < 0).sum()
    n_zero = (g[COL_VALOR] == 0).sum()
    n_ext = (g[COL_VALOR] > LIMIAR_EXTREMO_MG).sum()
    n_ext50 = (g[COL_VALOR] > LIMIAR_EXTREMO_BAIXO).sum()

    vals_pos = g.loc[g[COL_VALOR] > 0, COL_VALOR].values
    n_pos = len(vals_pos)

    # Limite de detecção
    if n_pos >= 5:
        val_min = vals_pos.min()
        n_min = (vals_pos == val_min).sum()
        frac_min = n_min / n_pos
    else:
        val_min = np.nan
        n_min = 0
        frac_min = 0

    # Outliers
    info_out = df_resumo_out[df_resumo_out["Gauge-ID"] == gid]
    n_outliers = int(info_out["n_outliers"].iloc[0]) if len(info_out) > 0 else 0
    n_sev = int(info_out["n_outliers_severos"].iloc[0]) if len(info_out) > 0 else 0

    # Marcas de problema
    problemas = []
    if n_neg > 0: problemas.append("negativo")
    if n_ext > 0: problemas.append(f"extremo>{LIMIAR_EXTREMO_MG}")
    if frac_min >= FRAC_MIN_DETECCAO: problemas.append("lim_deteccao")
    if n_sev > 0: problemas.append("outlier_severo")

    resumo_rows.append({
        "Gauge-ID": gid,
        "n_registros": n_total,
        "n_negativos": n_neg,
        "n_zeros": n_zero,
        "n_positivos": n_pos,
        "mediana_corrigida": g[COL_VALOR].median(),
        "p05": np.percentile(g[COL_VALOR], 5) if n_total > 0 else np.nan,
        "p95": np.percentile(g[COL_VALOR], 95) if n_total > 0 else np.nan,
        "maximo": g[COL_VALOR].max(),
        f"n_acima_{int(LIMIAR_EXTREMO_BAIXO)}": n_ext50,
        f"n_acima_{int(LIMIAR_EXTREMO_MG)}": n_ext,
        "minimo_positivo": val_min,
        "n_no_minimo": n_min,
        "frac_no_minimo": frac_min,
        "n_outliers_mad": n_outliers,
        "n_outliers_severos": n_sev,
        "agencia": g[COL_AGENCIA].iloc[0],
        "grupo": g[COL_GRUPO].iloc[0],
        "problemas": "; ".join(problemas) if problemas else "",
    })

df_resumo = pd.DataFrame(resumo_rows)
df_resumo.to_csv(INTERMEDIARIOS / "e4_04_resumo_por_posto.csv", index=False)
log(f"Salvo: e4_04_resumo_por_posto.csv ({len(df_resumo)} postos)")

# Contagem de postos por tipo de problema
n_com_problema = (df_resumo["problemas"] != "").sum()
log(f"\nPostos com algum problema: {n_com_problema} de {len(df_resumo)}")
for prob in ["negativo", f"extremo>{int(LIMIAR_EXTREMO_MG)}", "lim_deteccao", "outlier_severo"]:
    n_p = df_resumo["problemas"].str.contains(prob, na=False).sum()
    log(f"  {prob}: {n_p} postos")

# ── 7. Resumo geral ────────────────────────────────────────────────
log("\n── 7. RESUMO GERAL ──")

resumo_geral = {
    "total_registros": N,
    "total_postos": n_postos,
    "negativos_registros": len(neg) if len(neg) > 0 else 0,
    "negativos_postos": neg["Gauge-ID"].nunique() if len(neg) > 0 else 0,
    "zeros_registros": len(zeros),
    "zeros_postos": zeros["Gauge-ID"].nunique() if len(zeros) > 0 else 0,
    f"extremos_acima_{int(LIMIAR_EXTREMO_BAIXO)}_registros": int((df[COL_VALOR] > LIMIAR_EXTREMO_BAIXO).sum()),
    f"extremos_acima_{int(LIMIAR_EXTREMO_BAIXO)}_postos": int(df.loc[df[COL_VALOR] > LIMIAR_EXTREMO_BAIXO, "Gauge-ID"].nunique()),
    f"extremos_acima_{int(LIMIAR_EXTREMO_MG)}_registros": int((df[COL_VALOR] > LIMIAR_EXTREMO_MG).sum()),
    f"extremos_acima_{int(LIMIAR_EXTREMO_MG)}_postos": int(df.loc[df[COL_VALOR] > LIMIAR_EXTREMO_MG, "Gauge-ID"].nunique()),
    "lim_deteccao_postos": len(det_flag),
    "outliers_mad_registros": int(n_total_outliers),
    "outliers_mad_postos": int(n_postos_com_outlier),
    "outliers_severos_registros": int(n_total_severos),
    "postos_com_algum_problema": int(n_com_problema),
}

df_geral = pd.DataFrame([resumo_geral])
df_geral.to_csv(INTERMEDIARIOS / "e4_04_resumo_geral.csv", index=False)
log(f"Salvo: e4_04_resumo_geral.csv")

for k, v in resumo_geral.items():
    log(f"  {k}: {v}")

# ── 8. Estatísticas descritivas pós-correção ────────────────────────
log("\n── 8. ESTATÍSTICAS DESCRITIVAS PÓS-CORREÇÃO ──")
vals_all = df[COL_VALOR].values
vals_pos_all = vals_all[vals_all > 0]

for nome, arr in [("todos", vals_all), ("positivos", vals_pos_all)]:
    log(f"\n  {nome} ({len(arr):,} registros):")
    for p_name, p_val in [("min", np.min), ("p1", lambda x: np.percentile(x, 1)),
                           ("p5", lambda x: np.percentile(x, 5)),
                           ("p25", lambda x: np.percentile(x, 25)),
                           ("p50", lambda x: np.percentile(x, 50)),
                           ("p75", lambda x: np.percentile(x, 75)),
                           ("p95", lambda x: np.percentile(x, 95)),
                           ("p99", lambda x: np.percentile(x, 99)),
                           ("max", np.max), ("mean", np.mean), ("std", np.std)]:
        log(f"    {p_name}: {p_val(arr):.6f}")

# Mediana das medianas por posto (como no artigo)
meds = df.groupby("Gauge-ID")[COL_VALOR].median()
log(f"\n  Mediana das medianas por posto: {meds.median():.4f}")
log(f"  p25 das medianas: {meds.quantile(0.25):.4f}")
log(f"  p75 das medianas: {meds.quantile(0.75):.4f}")

# Por grupo
log("\n  Por grupo:")
for grupo, gg in df.groupby(COL_GRUPO):
    med_g = gg.groupby("Gauge-ID")[COL_VALOR].median()
    log(f"    {grupo}: {len(med_g)} postos, mediana das medianas {med_g.median():.4f}, "
        f"p25 {med_g.quantile(0.25):.4f}, p75 {med_g.quantile(0.75):.4f}")

# ── Salvar log ──────────────────────────────────────────────────────
log_path = LOGS / f"e4_04_diagnostico_limpeza_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
with open(log_path, "w", encoding="utf-8") as f:
    f.write(log_buf.getvalue())
log(f"\nLog salvo: {log_path}")
log("CONCLUÍDO.")
