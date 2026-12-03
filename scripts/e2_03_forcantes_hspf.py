"""
e2_03_forcantes_hspf.py — Etapa E2 (clima), passo 3: forçantes diárias no formato do HSPF.

DECISÕES APLICADAS (usuário, 2026-11-10; ver docs/log_pipeline.md)
  D1-A  DTMPG (ponto de orvalho) calculado da SPFH do CSV, mesmo arredondada.
        Dias com SPFH = 0 → piso de 0,00025 kg/kg (centro do intervalo [0; 0,0005)),
        marcados em `marca`. DTMPG > AIRTMP NÃO é corrigido aqui: o próprio HSPF
        faz isso (manual, METEOR; HSP2 SNOW.py linha 262). Esses dias são marcados.
  D2-A  WINMOV = módulo da média diária das componentes × 86,4 (m/s → km/dia).
  D3-B  PETINP = PEVAP sem alteração (negativos mantidos; no HSP2 dão ET real = 0).
  D4-A  sem CLOUD.

CONVERSÕES (unidades métricas do HSPF, passo diário; manual, Time Series Catalog 4.7(1))
  PREC   [mm/dia]  = APCP
  GATMP  [°C]      = TMP
  DTMPG  [°C]      = inversa de Magnus (Bolton 1980): e = q·p/(0,622 + 0,378·q);
                     Td = 243,5·ln(e/611,2) / (17,67 − ln(e/611,2))
  WINMOV [km/dia]  = sqrt(UGRD² + VGRD²) · 86,4
  SOLRAD [Ly/dia]  = DSWRF · 86400 / 41840   (1 Ly = 41.840 J/m²)
  PETINP [mm/dia]  = PEVAP

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/climate_forcings/Climate_<ID>.csv (1.877)
SAÍDA    dados/01_intermediarios/e2_clima/e2_03_forcantes_hspf.npy   float32 [posto, dia, var]
         dados/01_intermediarios/e2_clima/e2_03_marcas.npy           int8    [posto, dia]
             bit 1 = piso de SPFH aplicado; bit 2 = DTMPG > GATMP (HSPF corrige)
         dados/01_intermediarios/e2_clima/e2_03_postos.csv           ordem dos postos (índice ↔ Gauge-ID)
         dados/01_intermediarios/e2_clima/e2_03_metadados.json       variáveis, unidades, datas, decisões
         dados/01_intermediarios/e2_clima/e2_03_resumo_por_posto.csv
         docs/logs/e2_03_<data-hora>.txt
  Todos os 1.877 postos são processados; a seleção final é na E6.
  Não sobrescreve saídas existentes (apague-as você mesmo se quiser rodar de novo).

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e2_03_forcantes_hspf.py
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

import config

VARS = ["PREC", "GATMP", "DTMPG", "WINMOV", "SOLRAD", "PETINP"]
UNID = {"PREC": "mm/dia", "GATMP": "degC", "DTMPG": "degC", "WINMOV": "km/dia",
        "SOLRAD": "Ly/dia", "PETINP": "mm/dia"}
PISO_SPFH = 0.00025
LY_POR_WM2_DIA = 86400 / 41840
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def ponto_orvalho(q, p):
    e = q * p / (0.622 + 0.378 * q)
    x = np.log(e / 611.2)
    return 243.5 * x / (17.67 - x)


def converter(df):
    q = df["SPFH"].to_numpy(float)
    piso = q <= 0
    q = np.where(piso, PISO_SPFH, q)
    t = df["TMP"].to_numpy(float)
    td = ponto_orvalho(q, df["PRES"].to_numpy(float))
    out = np.column_stack([
        df["APCP"].to_numpy(float),
        t,
        td,
        np.hypot(df["UGRD"].to_numpy(float), df["VGRD"].to_numpy(float)) * 86.4,
        df["DSWRF"].to_numpy(float) * LY_POR_WM2_DIA,
        df["PEVAP"].to_numpy(float),
    ]).astype(np.float32)
    marca = (piso.astype(np.int8) * 1) + ((td > t).astype(np.int8) * 2)
    return out, marca


def main():
    msg(f"e2_03_forcantes_hspf.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    arqs = sorted((config.IWAND_CSV / "climate_forcings").glob("Climate_*.csv"))
    ids = [a.stem[len("Climate_"):] for a in arqs]
    saida = config.INTERMEDIARIOS / "e2_clima"
    saida.mkdir(parents=True, exist_ok=True)
    f_arr, f_mar = saida / "e2_03_forcantes_hspf.npy", saida / "e2_03_marcas.npy"
    for f in (f_arr, f_mar):
        if f.exists():
            raise SystemExit(f"Já existe {f}. Não sobrescrevo; apague-o se quiser rodar de novo.")

    datas = pd.read_csv(arqs[0], usecols=["Date"])["Date"]
    nd = len(datas)
    msg(f"Postos: {len(arqs)}; dias: {nd} ({datas.iloc[0]} a {datas.iloc[-1]}); variáveis: {VARS}")
    A = np.lib.format.open_memmap(f_arr, mode="w+", dtype=np.float32, shape=(len(arqs), nd, len(VARS)))
    M = np.lib.format.open_memmap(f_mar, mode="w+", dtype=np.int8, shape=(len(arqs), nd))

    resumo = []
    for i, arq in enumerate(arqs):
        df = pd.read_csv(arq)
        if len(df) != nd or not df["Date"].equals(datas):
            raise SystemExit(f"Calendário diferente em {arq.name}")
        out, marca = converter(df)
        if not np.isfinite(out).all():
            raise SystemExit(f"Valor não finito em {arq.name}")
        A[i], M[i] = out, marca
        anos = nd / 365.25
        resumo.append({"indice": i, "Gauge-ID": ids[i],
                       "prec_mm_ano": out[:, 0].sum() / anos, "gatmp_media": out[:, 1].mean(),
                       "dtmpg_media": out[:, 2].mean(), "dtmpg_min": out[:, 2].min(),
                       "winmov_media_km_dia": out[:, 3].mean(), "solrad_media_ly_dia": out[:, 4].mean(),
                       "petinp_mm_ano": out[:, 5].sum() / anos,
                       "dias_piso_spfh": int((marca & 1).astype(bool).sum()),
                       "dias_dtmpg_acima_gatmp": int((marca & 2).astype(bool).sum())})
        if (i + 1) % 100 == 0 or i + 1 == len(arqs):
            print(f"\r  convertidos {i + 1}/{len(arqs)}", end="", flush=True)
    print()
    A.flush(); M.flush()

    R = pd.DataFrame(resumo)
    R[["indice", "Gauge-ID"]].to_csv(saida / "e2_03_postos.csv", index=False)
    R.to_csv(saida / "e2_03_resumo_por_posto.csv", index=False)
    meta = {"variaveis": VARS, "unidades": UNID, "dimensoes": ["posto", "dia", "variavel"],
            "data_inicio": str(datas.iloc[0]), "data_fim": str(datas.iloc[-1]), "n_dias": nd,
            "passo": "diario (DELT = 1440 min)",
            "marcas": {"1": "piso de SPFH (0,00025 kg/kg) aplicado", "2": "DTMPG > GATMP (corrigido pelo HSPF)"},
            "decisoes": "D1-A, D2-A, D3-B, D4-A (2026-11-10)",
            "fonte": "IWAND-Nitrogen CSV (NLDAS-2 diário, média na bacia)"}
    (saida / "e2_03_metadados.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    msg("\nVALORES (todos os postos e dias)")
    for k, v in enumerate(VARS):
        x = A[:, :, k]
        p = np.percentile(x[::7, ::7], [1, 50, 99])   # amostra 1/49 para percentis
        msg(f"  {v:7s} [{UNID[v]:7s}] min {x.min():9.3f} | p1 {p[0]:9.3f} | p50 {p[1]:9.3f} "
            f"| p99 {p[2]:9.3f} | max {x.max():9.3f}")
    tot = len(arqs) * nd
    n1 = int(R["dias_piso_spfh"].sum()); n2 = int(R["dias_dtmpg_acima_gatmp"].sum())
    msg(f"\n  dias com piso de SPFH: {n1:,} ({100 * n1 / tot:.2f}%)".replace(",", "."))
    msg(f"  dias com DTMPG > GATMP: {n2:,} ({100 * n2 / tot:.2f}%)".replace(",", "."))
    msg(f"\nSaídas em {saida}:")
    for f in ("e2_03_forcantes_hspf.npy", "e2_03_marcas.npy", "e2_03_postos.csv",
              "e2_03_metadados.json", "e2_03_resumo_por_posto.csv"):
        msg(f"  {f}  ({(saida / f).stat().st_size / 1024 ** 2:.1f} MB)")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e2_03_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
