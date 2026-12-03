"""
e1_01_postos_usgs_vazao.py — Etapa E1a (vazão nos postos USGS-).

O QUE FAZ
  Para os postos do IWAND com Gauge-ID "USGS-...", pergunta à API nova do USGS
  (dataretrieval.waterdata.get_time_series_metadata) se o MESMO posto tem série de
  vazão (parâmetro 00060) e de quando a quando. NÃO baixa a vazão; só os metadados.
  Depois cruza o período da vazão com as datas das amostras de nitrato do posto.

  MODO_TESTE = True  -> consulta só 3 postos e mostra tudo na tela (rode primeiro).
  MODO_TESTE = False -> consulta todos, em lotes, e grava as tabelas.

ENTRADA
  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/attributes/Basin_Attributes.csv
  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/in_situ_data/WQP_US_NO3.csv
  Internet (API do USGS).

SAÍDA (só com MODO_TESTE = False)
  dados/00_brutos/nwis/metadados_series_00060_<data>.csv   resposta crua da API
  dados/01_intermediarios/e1_vazao/e1_01_usgs_mesmo_posto.csv   uma linha por posto USGS-
  docs/logs/e1_01_<data-hora>.txt

COMO RODAR (Anaconda Prompt)
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_01_postos_usgs_vazao.py
"""
import inspect
import sys
import time
from datetime import datetime

import pandas as pd

import config

# ---------------------------------------------------------------------------
# OPÇÕES
# ---------------------------------------------------------------------------
MODO_TESTE = False         # teste com 3 postos rodado e conferido em 2026-11-06
N_TESTE = 3
TAMANHO_LOTE = 50          # postos por requisição (381 postos -> ~8 requisições)
PAUSA_S = 2                # pausa entre requisições (limite de ~600/hora sem chave)
TENTATIVAS = 3
PARAMETRO = "00060"        # vazão (ft3/s)
ESTATISTICA = "00003"      # média diária
LIMIARES_AMOSTRAS = [50, 100, 150, 200]   # p/ a tabela de quantos postos sobram
# ---------------------------------------------------------------------------

linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def consultar(ids):
    """Chama get_time_series_metadata para uma lista de IDs, com novas tentativas."""
    from dataretrieval import waterdata
    params = inspect.signature(waterdata.get_time_series_metadata).parameters
    kw = {"monitoring_location_id": list(ids), "parameter_code": PARAMETRO}
    if "skip_geometry" in params:
        kw["skip_geometry"] = True
    for t in range(1, TENTATIVAS + 1):
        try:
            res = waterdata.get_time_series_metadata(**kw)
            return res[0] if isinstance(res, tuple) else res
        except Exception as e:
            msg(f"    tentativa {t}/{TENTATIVAS} falhou: {type(e).__name__}: {e}")
            time.sleep(PAUSA_S * 5 * t)
    raise RuntimeError("API não respondeu após várias tentativas.")


def para_data(s):
    """Converte begin/end (texto, às vezes com fuso) em data sem fuso."""
    d = pd.to_datetime(s, errors="coerce", utc=True)
    return d.dt.tz_localize(None).dt.normalize()


def main():
    from dataretrieval import waterdata
    msg(f"e1_01_postos_usgs_vazao.py — {datetime.now():%Y-%m-%d %H:%M:%S}"
        f" | MODO_TESTE={MODO_TESTE}")
    msg(f"get_time_series_metadata{inspect.signature(waterdata.get_time_series_metadata)}"
        if MODO_TESTE else "")

    atr = pd.read_csv(config.IWAND_CSV / "attributes" / "Basin_Attributes.csv",
                      dtype={"Gauge-ID": str})
    usgs = atr.loc[atr["Gauge-ID"].str.startswith("USGS-"),
                   ["Gauge-ID", "Name", "State", "COMID", "WSHDBDSqKM"]].reset_index(drop=True)
    msg(f"Postos USGS- no IWAND: {len(usgs)}")
    ids = usgs["Gauge-ID"].tolist()[:N_TESTE] if MODO_TESTE else usgs["Gauge-ID"].tolist()

    # ---------------- consulta em lotes ----------------
    partes = []
    for i in range(0, len(ids), TAMANHO_LOTE):
        lote = ids[i:i + TAMANHO_LOTE]
        msg(f"  lote {i // TAMANHO_LOTE + 1}: {len(lote)} postos...")
        df = consultar(lote)
        msg(f"    {len(df)} séries retornadas")
        partes.append(df)
        time.sleep(PAUSA_S)
    meta = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()

    if MODO_TESTE:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 50)
        msg("\nCOLUNAS DEVOLVIDAS PELA API:")
        msg(list(meta.columns))
        cols = [c for c in ["monitoring_location_id", "parameter_code", "statistic_id",
                            "computation_period_identifier", "computation_identifier",
                            "primary", "sublocation_identifier", "begin", "end",
                            "unit_of_measure", "web_description"] if c in meta.columns]
        msg("\nSÉRIES ENCONTRADAS (colunas principais):")
        msg(meta[cols].to_string() if len(meta) else "(nenhuma)")
        msg("\nTeste concluído. Nada foi gravado. Cole esta saída para conferência.")
        return

    # ---------------- gravar resposta crua ----------------
    config.BRUTOS_NWIS.mkdir(parents=True, exist_ok=True)
    arq_cru = config.BRUTOS_NWIS / f"metadados_series_{PARAMETRO}_{datetime.now():%Y%m%d}.csv"
    if arq_cru.exists():
        arq_cru = arq_cru.with_name(arq_cru.stem + f"_{datetime.now():%H%M%S}.csv")
    meta.to_csv(arq_cru, index=False)
    msg(f"\nResposta crua gravada: {arq_cru} ({len(meta)} séries)")

    # ---------------- filtrar: média diária de vazão ----------------
    m = meta.copy()
    m = m[m["parameter_code"].astype(str) == PARAMETRO]
    if "statistic_id" in m.columns:
        m = m[m["statistic_id"].astype(str) == ESTATISTICA]
    if "computation_period_identifier" in m.columns:
        m = m[m["computation_period_identifier"].astype(str).str.lower() == "daily"]
    m["q_ini"] = para_data(m["begin"])
    m["q_fim"] = para_data(m["end"])
    n_series = m.groupby("monitoring_location_id").size()
    msg(f"Séries de vazão média diária listadas: {len(m)} em {m['monitoring_location_id'].nunique()} postos")
    msg(f"Postos com mais de uma série diária (ex.: sublocações): {int((n_series > 1).sum())}")
    # Séries listadas mas sem begin/end (visto no teste: USGS-01112900) não contam como vazão
    sem_periodo = m.groupby("monitoring_location_id")["q_ini"].apply(lambda s: s.isna().all())
    sem_periodo = set(sem_periodo[sem_periodo].index)
    msg(f"Postos com série diária listada, mas SEM período (begin/end vazios): {len(sem_periodo)}")
    if "primary" in m.columns:
        msg("Séries diárias por valor de 'primary': " + ", ".join(
            f"{k}={v}" for k, v in m["primary"].astype(str).value_counts().items()))
    # Postos que só têm vazão instantânea (sem média diária): informativo
    inst = meta[(meta["parameter_code"].astype(str) == PARAMETRO)
                & (meta["statistic_id"].astype(str) == "00011")]["monitoring_location_id"]
    so_inst = set(inst) - set(m["monitoring_location_id"])
    msg(f"Postos só com vazão instantânea (sem média diária): {len(so_inst)}")
    # se houver mais de uma, usa a de maior período (registrado na coluna n_series_diarias)
    m["dur"] = (m["q_fim"] - m["q_ini"]).dt.days
    m = (m.sort_values("dur", ascending=False)
           .drop_duplicates("monitoring_location_id")
           .rename(columns={"monitoring_location_id": "Gauge-ID"}))
    tab = usgs.merge(m[["Gauge-ID", "q_ini", "q_fim"]], on="Gauge-ID", how="left")
    tab["n_series_diarias"] = tab["Gauge-ID"].map(n_series).fillna(0).astype(int)
    tab["tem_vazao_diaria"] = tab["q_ini"].notna()
    tab["serie_diaria_sem_periodo"] = tab["Gauge-ID"].isin(sem_periodo)
    tab["so_vazao_instantanea"] = tab["Gauge-ID"].isin(so_inst)

    # ---------------- cruzar com as amostras de nitrato ----------------
    no3 = pd.read_csv(config.IWAND_CSV / "in_situ_data" / "WQP_US_NO3.csv",
                      usecols=["Gauge-ID", "Date"], dtype={"Gauge-ID": str})
    no3["Date"] = pd.to_datetime(no3["Date"])
    no3 = no3.merge(tab[["Gauge-ID", "q_ini", "q_fim"]], on="Gauge-ID", how="inner")
    no3["dentro"] = (no3["Date"] >= no3["q_ini"]) & (no3["Date"] <= no3["q_fim"])
    agg = no3.groupby("Gauge-ID").agg(no3_total=("Date", "size"), no3_com_vazao=("dentro", "sum"))
    tab = tab.merge(agg, on="Gauge-ID", how="left")
    tab["frac_no3_com_vazao"] = tab["no3_com_vazao"] / tab["no3_total"]
    ini = tab["q_ini"].clip(lower=pd.Timestamp("1980-01-01"))
    fim = tab["q_fim"].clip(upper=pd.Timestamp("2023-12-31"))
    tab["anos_vazao_1980_2023"] = ((fim - ini).dt.days / 365.25).clip(lower=0).round(1)

    SAIDA = config.INTERMEDIARIOS / "e1_vazao"
    SAIDA.mkdir(parents=True, exist_ok=True)
    arq = SAIDA / "e1_01_usgs_mesmo_posto.csv"
    tab.to_csv(arq, index=False)

    # ---------------- resumo para decisão ----------------
    msg("\nRESUMO (postos USGS- do IWAND)")
    msg(f"  total: {len(tab)}")
    msg(f"  com vazão média diária no mesmo posto: {int(tab['tem_vazao_diaria'].sum())}")
    msg(f"  sem: {int((~tab['tem_vazao_diaria']).sum())}")
    com = tab[tab["tem_vazao_diaria"]]
    if len(com):
        msg(f"  anos de vazão em 1980–2023 (mediana): {com['anos_vazao_1980_2023'].median():.1f}")
        msg("\n  Postos que sobram por nº mínimo de amostras de nitrato COM vazão no mesmo dia-período:")
        for lim in LIMIARES_AMOSTRAS:
            msg(f"    >= {lim:>3} amostras: {int((com['no3_com_vazao'] >= lim).sum())}")
        for f in (0.5, 0.9, 1.0):
            msg(f"    >= {int(f * 100):>3}% das amostras dentro do período de vazão: "
                f"{int((com['frac_no3_com_vazao'] >= f).sum())}")
    msg(f"\nTabela: {arq}")

    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_01_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
