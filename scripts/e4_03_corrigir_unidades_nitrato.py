"""
e4_03_corrigir_unidades_nitrato.py — Etapa E4, passo 3: correção do erro de unidades.

PROBLEMA
  O IWAND-Nitrogen aplicou ×0,226 (fator N/NO3) a TODOS os registros do WQP.
  Porém, a maioria das agências estaduais já reportava valores "as N" (mg-N/L).
  Para esses registros, a conversão dividiu o valor correto por ~4,42.

MÉTODO (Opção A — correção por agência)
  1. USGS (prefixo "USGS"): sem correção — valores corretos no IWAND.
  2. 6 agências verificadas no WQP/WQX3 (e4_02): desfazer ÷0,226.
  3. Outras agências com assinatura matemática (>50% dos registros redondos
     ao dividir por 0,226): desfazer ÷0,226.
  4. Agências sem assinatura: sem correção (conservador).

  Desfazer = dividir pelo mesmo fator arredondado usado pelo IWAND (0,226).
  Resultado: valor_corrigido = valor_IWAND / 0,226

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/in_situ_data/WQP_US_NO3.csv
SAÍDA    dados/01_intermediarios/e4_nitrato/WQP_US_NO3_corrigido.csv
         dados/01_intermediarios/e4_nitrato/e4_03_classificacao_agencias.csv
         dados/01_intermediarios/e4_nitrato/e4_03_diagnostico_correcao.csv
         docs/logs/e4_03_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e4_03_corrigir_unidades_nitrato.py
"""
from datetime import datetime

import numpy as np
import pandas as pd

import config

# ---------- constantes ----------
COL = "Nitrate(mg-N/l)"
FATOR_ARRED = 0.226          # fator arredondado usado pelo IWAND (N/NO3)
LIMIAR_ASSINATURA = 0.50     # fração mínima de registros "redondos" para classificar agência

# 6 agências verificadas diretamente no WQP/WQX 3.0 (e4_02_verificar_unidades_wqp.py)
AGENCIAS_VERIFICADAS = {
    "MNPCA",         # Minnesota Pollution Control Agency
    "INSTOR_WQX",    # Indiana — STORET/WQX
    "21IOWA_WQX",    # Iowa
    "21GAEPD_WQX",   # Georgia Environmental Protection Division
    "SDDENR_WQX",    # South Dakota Dept. of Environment and Natural Resources
    "ARDEQH2O_WQX",  # Arkansas Dept. of Environmental Quality (prefixo com _WQX no Gauge-ID)
}

linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def redondo(x, casas):
    """True quando x tem no máximo `casas` decimais (tolerância numérica)."""
    return np.isclose(x * 10**casas, np.round(x * 10**casas), atol=1e-6, rtol=0)


def main():
    msg(f"e4_03_corrigir_unidades_nitrato.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    msg(f"Fator de correção: 1/{FATOR_ARRED} = {1/FATOR_ARRED:.4f}")
    msg(f"Limiar de assinatura por agência: >{100*LIMIAR_ASSINATURA:.0f}% dos registros")

    # ===== ler dados brutos =====
    arq_entrada = config.IWAND_CSV / "in_situ_data" / "WQP_US_NO3.csv"
    d = pd.read_csv(arq_entrada)
    n_total = len(d)
    msg(f"\nEntrada: {arq_entrada}")
    msg(f"  {n_total:,} registros, {d['Gauge-ID'].nunique():,} postos".replace(",", "."))

    # ===== extrair agência do Gauge-ID =====
    d["agencia"] = d["Gauge-ID"].str.split("-").str[0]
    agencias_todas = d["agencia"].unique()
    msg(f"  {len(agencias_todas)} agências distintas")

    # ===== detectar assinatura por agência (mesma lógica de e4_01) =====
    # Para registros > 0: "redondo em NO3" = valor/0,226 tem ≤2 casas,
    #                      e o valor em N NÃO é redondo (≤2 casas).
    pos = d[d[COL] > 0].copy()
    v = pos[COL].to_numpy()
    pos["redondo_n"] = redondo(v, 2)
    pos["redondo_no3"] = redondo(v / FATOR_ARRED, 2) & ~pos["redondo_n"]

    # fração de registros com assinatura, por agência
    assin_ag = pos.groupby("agencia").agg(
        registros_positivos=("redondo_no3", "size"),
        postos=("Gauge-ID", "nunique"),
        frac_redondo_no3=("redondo_no3", "mean"),
        frac_redondo_n=("redondo_n", "mean"),
    )

    # ===== classificar agências em 4 grupos =====
    def classificar(row):
        ag = row.name
        if ag == "USGS":
            return "usgs_correto"
        elif ag in AGENCIAS_VERIFICADAS:
            return "verificado_corrigir"
        elif row["frac_redondo_no3"] > LIMIAR_ASSINATURA:
            return "assinatura_corrigir"
        else:
            return "sem_assinatura"

    assin_ag["grupo"] = assin_ag.apply(classificar, axis=1)

    # incluir agências que podem não ter registros > 0
    for ag in agencias_todas:
        if ag not in assin_ag.index:
            assin_ag.loc[ag] = [0, 0, 0.0, 0.0, "sem_assinatura"]

    msg(f"\n{'='*70}")
    msg("CLASSIFICAÇÃO DAS AGÊNCIAS")
    msg(f"{'='*70}")
    for grupo in ["usgs_correto", "verificado_corrigir", "assinatura_corrigir", "sem_assinatura"]:
        sub = assin_ag[assin_ag["grupo"] == grupo]
        n_postos = int(sub["postos"].sum())
        n_regs = int(d[d["agencia"].isin(sub.index)].shape[0])
        msg(f"\n  [{grupo}] {len(sub)} agências, {n_postos} postos, {n_regs:,} registros".replace(",", "."))
        if grupo in ("verificado_corrigir", "assinatura_corrigir"):
            for ag in sorted(sub.index):
                r = sub.loc[ag]
                msg(f"    {ag:25s}  postos={int(r['postos']):4d}  "
                    f"frac_NO3={r['frac_redondo_no3']:.3f}  frac_N={r['frac_redondo_n']:.3f}")
        elif grupo == "sem_assinatura":
            for ag in sorted(sub.index):
                r = sub.loc[ag]
                msg(f"    {ag:25s}  postos={int(r['postos']):4d}  "
                    f"frac_NO3={r['frac_redondo_no3']:.3f}")

    # ===== aplicar correção =====
    ag_corrigir = set(assin_ag[assin_ag["grupo"].str.endswith("_corrigir")].index)
    d["valor_original"] = d[COL].copy()
    d["grupo"] = d["agencia"].map(assin_ag["grupo"]).fillna("sem_assinatura")
    d["corrigido"] = d["agencia"].isin(ag_corrigir)
    d.loc[d["corrigido"], COL] = d.loc[d["corrigido"], COL] / FATOR_ARRED

    n_corrigidos = int(d["corrigido"].sum())
    n_inalterados = n_total - n_corrigidos
    msg(f"\n{'='*70}")
    msg("RESULTADO DA CORREÇÃO")
    msg(f"{'='*70}")
    msg(f"  registros corrigidos (÷{FATOR_ARRED}): {n_corrigidos:,}".replace(",", "."))
    msg(f"  registros inalterados:               {n_inalterados:,}".replace(",", "."))
    msg(f"  total (conferência):                 {n_total:,}".replace(",", "."))

    # ===== diagnóstico: estatísticas antes/depois por grupo =====
    msg(f"\n{'='*70}")
    msg("ESTATÍSTICAS POR GRUPO")
    msg(f"{'='*70}")
    msg(f"{'Grupo':30s} {'Med. orig':>10s} {'Med. corr':>10s} {'P25 corr':>10s} "
        f"{'P75 corr':>10s} {'Max corr':>10s} {'Postos':>8s}")
    msg("-" * 90)

    diag_rows = []
    for grupo in ["usgs_correto", "verificado_corrigir", "assinatura_corrigir", "sem_assinatura"]:
        sub = d[d["grupo"] == grupo]
        if len(sub) == 0:
            continue
        orig = sub["valor_original"]
        corr = sub[COL]
        row = {
            "grupo": grupo,
            "agencias": int(sub["agencia"].nunique()),
            "postos": int(sub["Gauge-ID"].nunique()),
            "registros": len(sub),
            "mediana_original": orig.median(),
            "mediana_corrigida": corr.median(),
            "p25_corrigido": corr.quantile(0.25),
            "p75_corrigido": corr.quantile(0.75),
            "max_corrigido": corr.max(),
            "negativos": int((corr < 0).sum()),
        }
        diag_rows.append(row)
        msg(f"  {grupo:28s} {orig.median():10.4f} {corr.median():10.4f} "
            f"{corr.quantile(0.25):10.4f} {corr.quantile(0.75):10.4f} "
            f"{corr.max():10.2f} {sub['Gauge-ID'].nunique():8d}")

    # estatísticas globais
    msg(f"\n  {'GLOBAL':28s} {d['valor_original'].median():10.4f} {d[COL].median():10.4f} "
        f"{d[COL].quantile(0.25):10.4f} {d[COL].quantile(0.75):10.4f} "
        f"{d[COL].max():10.2f} {d['Gauge-ID'].nunique():8d}")

    # mediana das medianas por posto (comparável com o artigo)
    med_postos_orig = d.groupby("Gauge-ID")["valor_original"].median()
    med_postos_corr = d.groupby("Gauge-ID")[COL].median()
    msg(f"\n  Mediana das medianas por posto:")
    msg(f"    Original : {med_postos_orig.median():.4f} "
        f"(artigo: 0.189; IQR [{med_postos_orig.quantile(0.25):.4f}, {med_postos_orig.quantile(0.75):.4f}])")
    msg(f"    Corrigida: {med_postos_corr.median():.4f} "
        f"(IQR [{med_postos_corr.quantile(0.25):.4f}, {med_postos_corr.quantile(0.75):.4f}])")

    # verificação: valores negativos após correção
    neg = d[d[COL] < 0]
    if len(neg) > 0:
        msg(f"\n  ATENÇÃO: {len(neg)} registros negativos após correção (herdados do original)")

    # verificação: valores extremos após correção (>100 mg-N/L)
    ext = d[d[COL] > 100]
    msg(f"  Registros > 100 mg-N/L após correção: {len(ext)} em {ext['Gauge-ID'].nunique()} postos")

    # ===== salvar =====
    saida = config.INTERMEDIARIOS / "e4_nitrato"
    saida.mkdir(parents=True, exist_ok=True)

    # CSV corrigido (mesmas colunas originais + metadados)
    arq_corrigido = saida / "WQP_US_NO3_corrigido.csv"
    cols_saida = ["Gauge-ID", "Date", "Lat", "Lon", "State",
                  COL, "valor_original", "agencia", "grupo", "corrigido"]
    d[cols_saida].to_csv(arq_corrigido, index=False)
    msg(f"\nCSV corrigido: {arq_corrigido}")
    msg(f"  {len(d):,} registros (mesmo total da entrada)".replace(",", "."))

    # classificação de agências
    arq_class = saida / "e4_03_classificacao_agencias.csv"
    assin_ag.reset_index().rename(columns={"index": "agencia"}).to_csv(arq_class, index=False)
    msg(f"Classificação das agências: {arq_class}")

    # diagnóstico
    arq_diag = saida / "e4_03_diagnostico_correcao.csv"
    pd.DataFrame(diag_rows).to_csv(arq_diag, index=False)
    msg(f"Diagnóstico: {arq_diag}")

    # log
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e4_03_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"Log: {arq_log}")


if __name__ == "__main__":
    main()
