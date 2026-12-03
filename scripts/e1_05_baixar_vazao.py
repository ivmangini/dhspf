"""
e1_05_baixar_vazao.py — Etapa E1c, passo 1 (download das séries diárias de vazão).

O QUE FAZ
  Baixa do USGS (dataretrieval.waterdata.get_daily) a vazão média diária
  (parâmetro 00060, estatística 00003) de 1980-01-01 a 2023-12-31 de cada estação
  da lista final da E1b (e1_04_lista_vazao.csv). Grava a resposta CRUA, uma estação
  por arquivo, sem nenhuma alteração. NÃO limpa nem converte nada (isso é o e1_06).
  Ao final, faz um resumo por estação: dias, período, aprovação, qualificadores.

  MODO_TESTE = True  -> só 2 estações; mostra na tela; não grava.
  MODO_TESTE = False -> todas; grava. Se parar (rede ou limite da API), rode de novo:
                        estações já baixadas são puladas.

ENTRADA  dados/01_intermediarios/e1_vazao/e1_04_lista_vazao.csv; internet (USGS).
SAÍDA    dados/00_brutos/nwis/vazao_diaria/<estação>.csv       resposta crua por estação
         dados/01_intermediarios/e1_vazao/e1_05_resumo_download.csv
         docs/logs/e1_05_<data-hora>.txt

FORMATO DA API (verificado em 2026-11-07, USGS-01111500): colunas time_series_id,
  monitoring_location_id, parameter_code, statistic_id, time, value, unit_of_measure
  (ft^3/s), approval_status (ex. "Approved"), qualifier, last_modified, daily_id.

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_05_baixar_vazao.py
"""
import os
import re
import time
from datetime import datetime

import pandas as pd

import config

# ---------------------------------------------------------------------------
# OPÇÕES
# ---------------------------------------------------------------------------
MODO_TESTE = False         # teste com 2 estações rodado e conferido em 2026-11-07
PERIODO = "1980-01-01/2023-12-31"
PAUSA_S = 1
TENTATIVAS = 3
COLS_CRU = ["time_series_id", "monitoring_location_id", "parameter_code", "statistic_id",
            "time", "value", "unit_of_measure", "approval_status", "qualifier", "last_modified"]
# ---------------------------------------------------------------------------

linhas_log = []
DIR_Q = config.BRUTOS_NWIS / "vazao_diaria"


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def arq_estacao(est):
    return DIR_Q / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', est)}.csv"


def baixar(waterdata, est):
    for t in range(1, TENTATIVAS + 1):
        try:
            res = waterdata.get_daily(monitoring_location_id=est, parameter_code="00060",
                                      statistic_id="00003", time=PERIODO, skip_geometry=True)
            df = pd.DataFrame(res[0] if isinstance(res, tuple) else res)
            df = df.drop(columns=["geometry"], errors="ignore")
            if df.empty or "time" not in df.columns:
                return pd.DataFrame(columns=COLS_CRU)
            return df
        except Exception as e:
            if "429" in str(e) or type(e).__name__ == "QuotaExhausted":
                msg("\n  LIMITE DE REQUISIÇÕES DA API ATINGIDO (HTTP 429).")
                msg("  O que já foi baixado está salvo. Rode o mesmo comando de novo em ~1 hora.")
                raise SystemExit(1)
            msg(f"    {est}: tentativa {t}/{TENTATIVAS} falhou ({type(e).__name__}: {str(e)[:120]})")
            time.sleep(5 * t)
    return None


def ler(arq):
    try:
        return pd.read_csv(arq, dtype=str)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=COLS_CRU)


def resumo(est, df):
    if df is None:
        return {"estacao": est, "status": "falhou"}
    if df.empty:
        return {"estacao": est, "status": "sem dados em 1980–2023", "n_dias": 0}
    d = pd.to_datetime(df["time"], errors="coerce")
    v = pd.to_numeric(df["value"], errors="coerce")
    ap = df["approval_status"].astype(str).value_counts().to_dict() if "approval_status" in df else {}
    ql = df["qualifier"].dropna().astype(str)
    ql = ql[~ql.isin(["None", "nan", "", "[]"])].value_counts().to_dict() if "qualifier" in df else {}
    return {
        "estacao": est, "status": "ok", "n_linhas": len(df),
        "n_dias": int(d.dt.normalize().nunique()),
        "dias_repetidos": int(d.dt.normalize().duplicated().sum()),
        "ini": d.min(), "fim": d.max(),
        "n_series": int(df["time_series_id"].nunique()) if "time_series_id" in df else None,
        "unidades": ";".join(sorted(df["unit_of_measure"].dropna().astype(str).unique()))
        if "unit_of_measure" in df else "",
        "n_valor_vazio": int(v.isna().sum()), "n_zero": int((v == 0).sum()), "n_negativo": int((v < 0).sum()),
        "aprovacao": ";".join(f"{k}={n}" for k, n in ap.items()),
        "qualificadores": ";".join(f"{k}={n}" for k, n in ql.items()),
    }


def main():
    from dataretrieval import waterdata
    msg(f"e1_05_baixar_vazao.py — {datetime.now():%Y-%m-%d %H:%M:%S} | MODO_TESTE={MODO_TESTE}")
    msg("Chave da API (API_USGS_PAT): " + ("CONFIGURADA" if os.environ.get("API_USGS_PAT")
                                          else "não configurada"))
    lista = pd.read_csv(config.INTERMEDIARIOS / "e1_vazao" / "e1_04_lista_vazao.csv",
                        dtype={"Gauge-ID": str, "estacao": str})
    estacoes = sorted(lista["estacao"].unique())
    msg(f"Lista da E1b: {len(lista)} postos de nitrato → {len(estacoes)} estações de vazão")
    if MODO_TESTE:
        estacoes = ["USGS-01111500"] + [e for e in estacoes if e != "USGS-01111500"][:1]
        msg(f"MODO_TESTE: só {estacoes}")
    else:
        DIR_Q.mkdir(parents=True, exist_ok=True)

    ja = [e for e in estacoes if arq_estacao(e).exists()]
    msg(f"Já baixadas antes (puladas): {len(ja)} | a baixar: {len(estacoes) - len(ja)}\n")
    linhas = []
    for i, est in enumerate(estacoes, 1):
        arq = arq_estacao(est)
        if arq.exists():
            df = ler(arq)
        else:
            df = baixar(waterdata, est)
            if df is not None and not MODO_TESTE:
                df[[c for c in COLS_CRU if c in df.columns] or COLS_CRU].to_csv(arq, index=False)
            time.sleep(PAUSA_S)
        linhas.append(resumo(est, df))
        if MODO_TESTE:
            pd.set_option("display.width", 250)
            pd.set_option("display.max_columns", 20)
            msg(f"--- {est}: {len(df) if df is not None else 'falhou'} linhas; colunas {list(df.columns) if df is not None else ''}")
            if df is not None and len(df):
                msg(df.head(3).to_string())
        elif i % 25 == 0 or i == len(estacoes):
            print(f"\r  estações: {i}/{len(estacoes)}", end="", flush=True)
    print()

    R = pd.DataFrame(linhas)
    msg("\nRESUMO DO DOWNLOAD")
    msg(R["status"].value_counts().to_string())
    ok = R[R["status"] == "ok"]
    if len(ok):
        msg(f"  dias por estação em 1980–2023: mín {ok['n_dias'].min()}, mediana {ok['n_dias'].median():.0f}, "
            f"máx {ok['n_dias'].max()} (calendário completo = 16.071)")
        msg(f"  estações com mais de uma série: {int((ok['n_series'] > 1).sum())}")
        msg(f"  estações com dias repetidos: {int((ok['dias_repetidos'] > 0).sum())}")
        msg("  unidades: " + ", ".join(f"{k}={v}" for k, v in ok["unidades"].value_counts().items()))
        msg(f"  estações com valor vazio: {int((ok['n_valor_vazio'] > 0).sum())} | com zero: "
            f"{int((ok['n_zero'] > 0).sum())} | com negativo: {int((ok['n_negativo'] > 0).sum())}")
        ap = ok["aprovacao"].str.split(";").explode().str.split("=").str[0].value_counts()
        msg("  status de aprovação (nº de estações em que aparece): "
            + ", ".join(f"{k}={v}" for k, v in ap.items()))
        q = ok["qualificadores"].replace("", pd.NA).dropna().str.split(";").explode().str.split("=").str[0]
        msg("  qualificadores (nº de estações em que aparece): "
            + (", ".join(f"{k}={v}" for k, v in q.value_counts().items()) if len(q) else "nenhum"))
    if MODO_TESTE:
        msg("\nTeste concluído. Nada foi gravado. Cole esta saída para conferência.")
        return
    out = config.INTERMEDIARIOS / "e1_vazao" / "e1_05_resumo_download.csv"
    R.to_csv(out, index=False)
    msg(f"\nResumo por estação: {out}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_05_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
