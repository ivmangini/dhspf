"""
e1_03_pareamento_candidatos.py — Etapa E1b, passo 2 (candidatos de pareamento).

O QUE FAZ  (só cálculo local; não usa internet)
  Para cada posto do IWAND SEM vazão no próprio local (resultado da E1a), procura
  estações de vazão do catálogo do USGS (E1b passo 1) que possam representá-lo:
    - distância entre o posto e a estação (km, em linha reta);
    - erro relativo de área de drenagem: |A_estação − A_IWAND| / A_IWAND,
      com A_IWAND = WSHDBDSqKM e A_estação = drainage_area do USGS (km²);
    - nº de amostras de nitrato do posto que caem no período da série de vazão.
  NÃO escolhe nada: monta a tabela de quantos postos ganham uma estação para cada
  combinação de critérios. A escolha é do usuário (E1b passo 3).

ENTRADA
  IWAND: attributes/Basin_Attributes.csv, in_situ_data/WQP_US_NO3.csv
  dados/01_intermediarios/e1_vazao/e1_01_usgs_mesmo_posto.csv     (E1a)
  dados/01_intermediarios/e1_vazao/e1_02_catalogo_estacoes_vazao.csv (E1b passo 1)

SAÍDA
  dados/01_intermediarios/e1_vazao/e1_03_pares_candidatos.csv   todos os pares até DIST_MAX_KM
  dados/01_intermediarios/e1_vazao/e1_03_tabela_criterios.csv   nº de postos por critério
  docs/logs/e1_03_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_03_pareamento_candidatos.py
"""
from datetime import datetime

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
# OPÇÕES (os critérios de verdade são escolhidos depois, com a tabela na mão)
# ---------------------------------------------------------------------------
DIST_MAX_KM = 50                    # raio máximo da busca
DISTANCIAS_KM = [1, 5, 10, 25, 50]  # linhas da tabela
TOL_AREA = [0.05, 0.10, 0.20, 0.30] # colunas da tabela (erro relativo de área)
MIN_AMOSTRAS = [50, 200]            # amostras de nitrato dentro do período de vazão
CENARIO_DETALHE = (10, 0.10, 50)    # (km, tolerância, amostras) detalhado no fim do log
R_TERRA_KM = 6371.0
# ---------------------------------------------------------------------------

linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def haversine_km(lat1, lon1, lat2, lon2):
    """Distância entre 1 ponto (lat1, lon1) e vetores (lat2, lon2), em km."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R_TERRA_KM * np.arcsin(np.sqrt(a))


def main():
    msg(f"e1_03_pareamento_candidatos.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    E1 = config.INTERMEDIARIOS / "e1_vazao"

    atr = pd.read_csv(config.IWAND_CSV / "attributes" / "Basin_Attributes.csv", dtype={"Gauge-ID": str})
    e1a = pd.read_csv(E1 / "e1_01_usgs_mesmo_posto.csv", dtype={"Gauge-ID": str})
    cat = pd.read_csv(E1 / "e1_02_catalogo_estacoes_vazao.csv",
                      dtype={"monitoring_location_id": str, "hydrologic_unit_code": str})
    no3 = pd.read_csv(config.IWAND_CSV / "in_situ_data" / "WQP_US_NO3.csv",
                      usecols=["Gauge-ID", "Date"], dtype={"Gauge-ID": str})
    no3["Date"] = pd.to_datetime(no3["Date"])

    # ---------------- postos-alvo: sem vazão no próprio local ----------------
    com_vazao = set(e1a.loc[e1a["tem_vazao_diaria"].astype(str) == "True", "Gauge-ID"])
    alvo = atr[~atr["Gauge-ID"].isin(com_vazao)][
        ["Gauge-ID", "Name", "Lat", "Lon", "WSHDBDSqKM", "COMID", "Group"]].reset_index(drop=True)
    msg(f"Postos do IWAND: {len(atr)} | com vazão no próprio local (E1a): {len(com_vazao)} | "
        f"postos-alvo: {len(alvo)}")
    msg("  postos-alvo por Group: " + ", ".join(
        f"{k}={v}" for k, v in alvo["Group"].value_counts().sort_index().items()))

    # ---------------- estações utilizáveis ----------------
    cat["q_ini"] = pd.to_datetime(cat["q_ini"], errors="coerce")
    cat["q_fim"] = pd.to_datetime(cat["q_fim"], errors="coerce")
    n0 = len(cat)
    est = cat[cat["q_ini"].notna() & (cat["anos_1980_2023"] > 0)
              & cat["area_km2"].notna() & cat["lat"].notna()].reset_index(drop=True)
    msg(f"Estações no catálogo: {n0} | com período em 1980–2023, área e coordenadas: {len(est)}")

    datas = {g: np.sort(d.values) for g, d in no3.groupby("Gauge-ID")["Date"]}
    lat_e, lon_e = est["lat"].to_numpy(), est["lon"].to_numpy()
    a_e = est["area_km2"].to_numpy()
    ini_e, fim_e = est["q_ini"].to_numpy(), est["q_fim"].to_numpy()

    # ---------------- pares até DIST_MAX_KM ----------------
    pares = []
    for i, r in alvo.iterrows():
        d = haversine_km(r["Lat"], r["Lon"], lat_e, lon_e)
        idx = np.nonzero(d <= DIST_MAX_KM)[0]
        if len(idx) == 0:
            continue
        dts = datas.get(r["Gauge-ID"], np.array([], dtype="datetime64[ns]"))
        n_sob = (np.searchsorted(dts, fim_e[idx], side="right")
                 - np.searchsorted(dts, ini_e[idx], side="left"))
        pares.append(pd.DataFrame({
            "Gauge-ID": r["Gauge-ID"], "Group": r["Group"], "COMID": r["COMID"],
            "area_iwand_km2": r["WSHDBDSqKM"],
            "estacao": est["monitoring_location_id"].to_numpy()[idx],
            "estacao_nome": est["monitoring_location_name"].to_numpy()[idx],
            "site_type_code": est["site_type_code"].to_numpy()[idx],
            "area_estacao_km2": a_e[idx],
            "dist_km": d[idx].round(3),
            "q_ini": ini_e[idx], "q_fim": fim_e[idx],
            "no3_total": len(dts), "no3_no_periodo": n_sob,
        }))
        if (i + 1) % 200 == 0:
            print(f"\r  postos processados: {i + 1}/{len(alvo)}", end="", flush=True)
    print()
    P = pd.concat(pares, ignore_index=True)
    P["erro_area"] = ((P["area_estacao_km2"] - P["area_iwand_km2"]).abs() / P["area_iwand_km2"]).round(4)
    msg(f"Pares posto–estação até {DIST_MAX_KM} km: {len(P)} "
        f"({P['Gauge-ID'].nunique()} postos têm alguma estação nesse raio)")

    # ---------------- tabela de critérios ----------------
    linhas = []
    for m in MIN_AMOSTRAS:
        for dk in DISTANCIAS_KM:
            for t in TOL_AREA:
                ok = P[(P["dist_km"] <= dk) & (P["erro_area"] <= t) & (P["no3_no_periodo"] >= m)]
                linhas.append({"min_amostras": m, "dist_km": dk, "tol_area": t,
                               "postos_pareados": ok["Gauge-ID"].nunique(),
                               "estacoes_usadas": ok["estacao"].nunique()})
    T = pd.DataFrame(linhas)
    for m in MIN_AMOSTRAS:
        sub = T[T["min_amostras"] == m].pivot(index="dist_km", columns="tol_area", values="postos_pareados")
        sub.columns = [f"área ±{int(c * 100)}%" for c in sub.columns]
        msg(f"\nPOSTOS-ALVO QUE GANHAM ESTAÇÃO (≥ {m} amostras de nitrato no período da vazão)")
        msg("  linhas = distância máxima (km); colunas = erro máximo de área")
        msg(sub.to_string())
    msg(f"\n(dos {len(alvo)} postos-alvo; somar aos {len(com_vazao)} com vazão própria)")

    # ---------------- detalhe de um cenário ----------------
    dk, t, m = CENARIO_DETALHE
    ok = P[(P["dist_km"] <= dk) & (P["erro_area"] <= t) & (P["no3_no_periodo"] >= m)]
    melhor = (ok.sort_values(["Gauge-ID", "erro_area", "dist_km"])
                .drop_duplicates("Gauge-ID"))
    msg(f"\nDETALHE do cenário {dk} km, área ±{int(t * 100)}%, ≥ {m} amostras "
        f"(melhor estação por posto = menor erro de área, depois menor distância)")
    msg(f"  postos pareados: {len(melhor)}")
    msg("  por Group: " + ", ".join(f"{k}={v}" for k, v in melhor["Group"].value_counts().sort_index().items()))
    msg("  tipo de local da estação: " + ", ".join(
        f"{k}={v}" for k, v in melhor["site_type_code"].value_counts().items()))
    comp = melhor["estacao"].value_counts()
    msg(f"  estações usadas: {len(comp)} | estações que servem a mais de um posto: "
        f"{int((comp > 1).sum())} (atendendo {int(comp[comp > 1].sum())} postos)")
    msg(f"  distância: mediana {melhor['dist_km'].median():.2f} km | "
        f"erro de área: mediana {100 * melhor['erro_area'].median():.1f}%")

    E1.mkdir(parents=True, exist_ok=True)
    P.to_csv(E1 / "e1_03_pares_candidatos.csv", index=False)
    T.to_csv(E1 / "e1_03_tabela_criterios.csv", index=False)
    msg(f"\nPares: {E1 / 'e1_03_pares_candidatos.csv'}")
    msg(f"Tabela: {E1 / 'e1_03_tabela_criterios.csv'}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_03_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
