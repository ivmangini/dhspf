r"""
f0b_05_analise_metricas_iwand.py — Projeto dHSPF, Fase 0b

Análise das métricas de teste (2008–2017) do dHBV/IWAND, época 100 (job 1040665.ada):
  1. confere a ordem das bacias (metrics.json = ordem do pickle = idx da lista final = gage_id.npy);
  2. métricas por grupo da coluna `tipo` (vazão própria E1a vs pareado E1b);
  3. lista das bacias com NSE NaN e NSE < 0 (área, tipo, Lat/Lon, dias com vazão no teste);
  4. checagem da hipótese da PET: média de PETINP (NLDAS) vs TOT_WBM_PET dos atributos.

Entradas (só leitura): metrics.json do teste, e6_02_lista_final.csv, iwand_nitrogen.pkl,
gage_id.npy, conf/observations/iwand_nitrogen.yaml.
Saídas (pasta nova): modelo/saidas/fase0b_dhbv_iwand/analise_teste_ep100/
  metricas_por_bacia.csv, resumo_por_tipo.csv

Rodar no PC (ambiente dmgb_cuda):  python scripts\f0b_05_analise_metricas_iwand.py
Outro modelo (opcional):           python scripts\f0b_05_analise_metricas_iwand.py <metrics.json> <pasta_saida>
  ex.: ... modelo\saidas\fase0b_lstm_iwand\teste_ep300_1040796.ada\metrics.json modelo\saidas\fase0b_lstm_iwand\analise_teste_ep300
"""

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import yaml

# ---------------- caminhos (editar aqui) ----------------
RAIZ = r"C:\Users\Ivan\Desktop\HSPF"
METRICS = os.path.join(RAIZ, r"modelo\saidas\fase0b_dhbv_iwand\teste_ep100_1040665.ada\metrics.json")
LISTA = os.path.join(RAIZ, r"dados\01_intermediarios\e6_selecao\e6_02_lista_final.csv")
PICKLE = os.path.join(RAIZ, r"dados\02_modelo_input\iwand_nitrogen.pkl")
GAGE = os.path.join(RAIZ, r"dados\02_modelo_input\gage_id.npy")
YAML_OBS = os.path.join(RAIZ, r"modelo\generic_deltamodel-master\conf\observations\iwand_nitrogen.yaml")
SAIDA = os.path.join(RAIZ, r"modelo\saidas\fase0b_dhbv_iwand\analise_teste_ep100")
INICIO_DADOS = "1980-01-01"
TESTE = ("2008-01-01", "2017-12-31")   # período das métricas (após 365 dias de aquecimento)
METRICAS = ["nse", "kge", "corr", "fhv", "flv", "rmse_low", "rmse_high", "pbias"]
# ---------------------------------------------------------


def ler_json(p):
    d = json.load(open(p, encoding="utf-8"))
    return json.loads(d) if isinstance(d, str) else d


def main():
    global METRICS, SAIDA
    if len(sys.argv) == 3:  # caminhos relativos à RAIZ ou absolutos
        METRICS = os.path.join(RAIZ, sys.argv[1]) if not os.path.isabs(sys.argv[1]) else sys.argv[1]
        SAIDA = os.path.join(RAIZ, sys.argv[2]) if not os.path.isabs(sys.argv[2]) else sys.argv[2]
    print(f"metrics: {METRICS}\nsaída:   {SAIDA}")
    os.makedirs(SAIDA, exist_ok=True)

    # --- dados ---
    m = ler_json(METRICS)
    lista = pd.read_csv(LISTA)
    gage = np.load(GAGE, allow_pickle=True)
    obs_cfg = yaml.safe_load(open(YAML_OBS, encoding="utf-8"))
    forc_names, attr_names = obs_cfg["all_forcings"], obs_cfg["all_attributes"]
    with open(PICKLE, "rb") as f:
        forcings, target, attributes = pickle.load(f)

    n = len(m["nse"])
    print(f"metrics.json: {n} bacias; lista: {len(lista)}; gage_id: {len(gage)}; "
          f"pickle: forcings {forcings.shape}, target {target.shape}, attributes {attributes.shape}")

    # --- 1. ordem das bacias ---
    assert n == len(lista) == len(gage) == forcings.shape[0], "tamanhos diferentes"
    assert (lista["idx"].values == np.arange(n)).all(), "idx da lista não é 0..n-1 em ordem"
    iguais = (lista["Gauge-ID"].astype(str).values == np.asarray(gage).astype(str)).all()
    print(f"[{'OK' if iguais else 'ERRO'}] Gauge-ID da lista == gage_id.npy, na mesma ordem")
    if not iguais:
        raise SystemExit("Ordem das bacias não confere; parar e verificar.")

    # --- tabela por bacia ---
    df = lista[["idx", "Gauge-ID", "estacao", "tipo", "WSHDBDSqKM", "Group"]].copy()
    for k in METRICAS:
        if k in m:
            df[k] = np.asarray(m[k], dtype=float)
    df["Lat"] = attributes[:, attr_names.index("Lat")]
    df["Lon"] = attributes[:, attr_names.index("Lon")]

    datas = pd.date_range(INICIO_DADOS, periods=forcings.shape[1], freq="D")
    janela = (datas >= TESTE[0]) & (datas <= TESTE[1])
    q = target[:, :, 0]
    df["dias_vazao_teste"] = np.isfinite(q[:, janela]).sum(axis=1)

    # --- 4. PET: PETINP (NLDAS, mm/d) vs TOT_WBM_PET (atributo; unidade a confirmar) ---
    ip, ipr = forc_names.index("PETINP"), forc_names.index("PREC")
    df["PETINP_media_mm_d"] = np.nanmean(forcings[:, :, ip], axis=1)
    df["PREC_media_mm_d"] = np.nanmean(forcings[:, :, ipr], axis=1)
    df["PETINP_anual_mm"] = df["PETINP_media_mm_d"] * 365.25
    df["TOT_WBM_PET"] = attributes[:, attr_names.index("TOT_WBM_PET")]
    df["TOT_WBM_PPT"] = attributes[:, attr_names.index("TOT_WBM_PPT")]
    df["razao_PETINP_WBM"] = df["PETINP_anual_mm"] / df["TOT_WBM_PET"]
    df["razao_PREC_WBM"] = df["PREC_media_mm_d"] * 365.25 / df["TOT_WBM_PPT"]

    df.to_csv(os.path.join(SAIDA, "metricas_por_bacia.csv"), index=False)

    # --- 2. resumo por tipo ---
    print("\nContagem por tipo:", df["tipo"].value_counts().to_dict())
    linhas = []
    for tipo, g in [("todas", df)] + list(df.groupby("tipo")):
        lin = {"tipo": tipo, "n": len(g), "n_finitas": int(np.isfinite(g["nse"]).sum()),
               "nse_neg": int((g["nse"] < 0).sum())}
        for k in METRICAS:
            if k in g:
                lin[f"{k}_mediana"] = np.nanmedian(g[k])
        linhas.append(lin)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(SAIDA, "resumo_por_tipo.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 3):
        print("\nMedianas por grupo:\n", res.to_string(index=False))

    # --- 3. bacias problemáticas ---
    cols = ["idx", "Gauge-ID", "tipo", "WSHDBDSqKM", "Lat", "Lon", "dias_vazao_teste", "nse", "fhv"]
    nan = df[~np.isfinite(df["nse"])]
    neg = df[df["nse"] < 0].sort_values("nse")
    print(f"\nNSE NaN: {len(nan)} bacias; dias com vazão no teste: "
          f"mín {nan['dias_vazao_teste'].min()}, mediana {nan['dias_vazao_teste'].median()}, máx {nan['dias_vazao_teste'].max()}")
    print(nan[cols].to_string(index=False))
    print(f"\nNSE < 0: {len(neg)} bacias (por tipo: {neg['tipo'].value_counts().to_dict()})")
    print(neg[cols].to_string(index=False))

    # --- PET ---
    print("\nPET (medianas entre bacias): PETINP anual {:.0f} mm; TOT_WBM_PET {:.0f}; razão {:.2f}".format(
        df["PETINP_anual_mm"].median(), df["TOT_WBM_PET"].median(), df["razao_PETINP_WBM"].median()))
    print("PREC (medianas): anual {:.0f} mm; TOT_WBM_PPT {:.0f}; razão {:.2f}".format(
        df["PREC_media_mm_d"].median() * 365.25, df["TOT_WBM_PPT"].median(), df["razao_PREC_WBM"].median()))
    fin = np.isfinite(df["fhv"]) & np.isfinite(df["razao_PETINP_WBM"])
    rho = pd.Series(df.loc[fin, "razao_PETINP_WBM"]).corr(df.loc[fin, "fhv"], method="spearman")
    print(f"Spearman(razão PETINP/WBM, FHV) = {rho:.3f}  (negativo = PET relativa maior, cheias mais subestimadas)")
    print(f"\nSaídas em: {SAIDA}")


if __name__ == "__main__":
    main()
