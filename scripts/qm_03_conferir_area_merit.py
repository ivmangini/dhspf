r"""
qm_03_conferir_area_merit.py — Projeto dHSPF, frente D34 (ponto 5, conferência de área)
2026-11-28

Confere se o trecho MERIT associado a cada ponto NO3 (qm_02) drena a mesma área da bacia
IWAND, usando o 'uparea' (km²) do MERIT-Basins v1.0_bugfix1 (qm_00b).

Para cada bacia:
  - trecho mais próximo (qm_02): uparea e razão uparea / WSHDBDSqKM;
  - entre os trechos a ≤ RAIO_BUSCA m do ponto, o de área mais parecida
    (mínimo |ln(uparea / WSHDBDSqKM)|), com distância e razão;
  - classe pela razão do trecho escolhido por área:
        "ok"        0,90 ≤ razão ≤ 1,10
        "aceitavel" 0,80 ≤ razão ≤ 1,25
        "nao_serve" fora disso, ou nenhum trecho no raio
    e marca "abaixo_25km2" quando WSHDBDSqKM < 25 km² (limiar de canal do MERIT-Basins:
    bacias menores não têm trecho próprio na rede).
Validação: nas E1a (ponto NO3 = estação), compara o trecho escolhido por área com o
COMID que o próprio MHPI atribui à estação.

SOMENTE LEITURA. Saída numa pasta nova; recusa sobrescrever.
Entradas:
  dados/00_brutos/merit_basins/riv_pfaf_7?_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf (qm_00b)
  modelo/saidas/n_vazao_mhpi/qm_02_inventario_merit/qm_02_trecho_merit_por_bacia.csv
  S3 público MHPI: COMID e Geometry de cada zona (~113 MB, só em memória)
Saídas (modelo/saidas/n_vazao_mhpi/qm_03_area_merit/):
  qm_03_area_merit_por_bacia.csv, qm_03_resumo.txt

Rodar (env dhspf-dados; rede):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_03_conferir_area_merit.py
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIR_MB = os.path.join(RAIZ, "dados", "00_brutos", "merit_basins")
DBF = "riv_pfaf_{z}_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf"
QM02 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi", "qm_02_inventario_merit",
                    "qm_02_trecho_merit_por_bacia.csv")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi", "qm_03_area_merit")
S3_MERIT_Q = "psu-diff-water-models/dhbv2.0_40yr_dataset/1980-2020_daily_streamflow_merit"
NOME_STORE = "1980-01-02_2020-12-30.zarr"
ZONAS = ["71", "72", "73", "74", "75", "77", "78"]
CRS_METROS = "EPSG:5070"
RAIO_BUSCA = 1000.0                 # m
FAIXA_OK = (0.90, 1.10)
FAIXA_ACEITAVEL = (0.80, 1.25)
LIMIAR_CANAL_KM2 = 25.0
# ---------------------------------------------------------

linhas = []


def msg(t=""):
    print(t, flush=True)
    linhas.append(str(t))


def classe(r):
    if not np.isfinite(r):
        return "nao_serve"
    if FAIXA_OK[0] <= r <= FAIXA_OK[1]:
        return "ok"
    if FAIXA_ACEITAVEL[0] <= r <= FAIXA_ACEITAVEL[1]:
        return "aceitavel"
    return "nao_serve"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"ERRO: {SAIDA} já existe e não está vazia. Nada foi sobrescrito.")

    # GDAL/pyogrio fora do env ativado não acha proj.db: usa o do pyproj
    import pyproj
    os.environ.setdefault("PROJ_LIB", pyproj.datadir.get_data_dir())
    os.environ.setdefault("PROJ_DATA", pyproj.datadir.get_data_dir())
    import geopandas as gpd
    import s3fs
    import zarr
    from shapely import wkb

    msg(f"qm_03_conferir_area_merit.py — {datetime.now().isoformat(timespec='seconds')}")

    # ── 1. uparea do MERIT-Basins ──
    msg("\n1. uparea (MERIT-Basins v1.0_bugfix1)")
    up = []
    for z in ZONAS:
        d = gpd.read_file(os.path.join(DIR_MB, DBF.format(z=z)), ignore_geometry=True,
                          columns=["COMID", "uparea"])
        up.append(pd.DataFrame(d))
    up = pd.concat(up, ignore_index=True)
    assert not up["COMID"].duplicated().any(), "COMID repetido no MERIT-Basins"
    uparea = up.set_index("COMID")["uparea"]
    msg(f"  {len(up):,} trechos | uparea min {up.uparea.min():.1f}, mediana {up.uparea.median():.1f} km²")

    # ── 2. Trechos do produto (geometria) ──
    msg("\n2. Geometria dos trechos (produto MHPI, S3, só em memória)")
    fs_opts = {"anon": True}
    partes = []
    for z in ZONAS:
        g = zarr.open_group(f"s3://{S3_MERIT_Q}/{z}/{NOME_STORE}", mode="r", storage_options=fs_opts)
        comid = g["COMID"][:].astype(np.int64)
        geom = [wkb.loads(bytes(r).rstrip(b"\x00")) for r in g["Geometry"][:]]
        partes.append(pd.DataFrame({"COMID": comid, "zona": z, "geometry": geom}))
    tr = gpd.GeoDataFrame(pd.concat(partes, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    tr["uparea"] = tr["COMID"].map(uparea)
    sem = tr["uparea"].isna().sum()
    msg(f"  {len(tr):,} trechos; sem uparea no MERIT-Basins: {sem}")
    tr_m = tr.to_crs(CRS_METROS)
    sidx = tr_m.sindex

    # ── 3. Por bacia ──
    msg(f"\n3. Escolha por área entre trechos a ≤ {RAIO_BUSCA:.0f} m do ponto NO3")
    b = pd.read_csv(QM02)
    A = b["WSHDBDSqKM"].values
    pts = gpd.GeoSeries(gpd.points_from_xy(b["Lon"], b["Lat"]), crs="EPSG:4326").to_crs(CRS_METROS)
    b["prox_uparea"] = b["no3_COMID"].map(uparea)
    b["prox_razao"] = b["prox_uparea"] / A
    res = []
    for i, p in enumerate(pts):
        cand = list(sidx.query(p.buffer(RAIO_BUSCA)))
        if not cand:
            res.append((pd.NA, np.nan, np.nan, np.nan, 0))
            continue
        c = tr_m.iloc[cand]
        dist = c.geometry.distance(p).values
        ok = (dist <= RAIO_BUSCA) & np.isfinite(c["uparea"].values)
        if not ok.any():
            res.append((pd.NA, np.nan, np.nan, np.nan, 0))
            continue
        c, dist = c[ok], dist[ok]
        erro = np.abs(np.log(c["uparea"].values / A[i]))
        k = int(np.argmin(erro))
        res.append((int(c["COMID"].iloc[k]), float(c["uparea"].iloc[k]), float(dist[k]),
                    float(c["uparea"].iloc[k] / A[i]), int(len(c))))
    r = pd.DataFrame(res, columns=["area_COMID", "area_uparea", "area_dist_m", "area_razao",
                                   f"n_trechos_{int(RAIO_BUSCA)}m"])
    b = pd.concat([b, r], axis=1)
    b["area_COMID"] = b["area_COMID"].astype("Int64")
    b["classe"] = [classe(x) for x in b["area_razao"]]
    b["abaixo_25km2"] = np.where(b["WSHDBDSqKM"] < LIMIAR_CANAL_KM2, "s", "")
    b["mudou_vs_prox"] = np.where(b["area_COMID"].notna() & (b["area_COMID"] != b["no3_COMID"]), "s", "")

    # ── 4. Validação nas E1a ──
    msg("\n4. Validação (E1a: ponto NO3 = estação; COMID atribuído pelo MHPI)")
    v = b[(b["tipo"] == "E1a") & b["mhpi_COMID_estacao"].notna()]
    if len(v):
        a_prox = (v["no3_COMID"] == v["mhpi_COMID_estacao"]).mean()
        a_area = (v["area_COMID"] == v["mhpi_COMID_estacao"]).mean()
        msg(f"  n = {len(v)} | trecho mais próximo = MHPI: {a_prox:.1%} | escolha por área = MHPI: {a_area:.1%}")
        rz = v["mhpi_COMID_estacao"].map(uparea) / v["WSHDBDSqKM"]
        msg(f"  razão uparea(COMID do MHPI)/WSHDBDSqKM: p5 {rz.quantile(.05):.3f}, "
            f"mediana {rz.median():.3f}, p95 {rz.quantile(.95):.3f}")

    # ── 5. Resumo ──
    def tabela(sub, rotulo):
        n = len(sub)
        cont = sub["classe"].value_counts()
        msg(f"\n  {rotulo} (n={n})")
        for c in ["ok", "aceitavel", "nao_serve"]:
            k = int(cont.get(c, 0))
            msg(f"    {c:10s} {k:4d}  ({k / n:.0%})")
        ns = sub[sub["classe"] == "nao_serve"]
        msg(f"    dos 'nao_serve': {int((ns['abaixo_25km2'] == 's').sum())} com área < "
            f"{LIMIAR_CANAL_KM2:.0f} km²; {int(ns['area_COMID'].isna().sum())} sem trecho no raio")
        msg(f"    escolha por área ≠ trecho mais próximo: {int((sub['mudou_vs_prox'] == 's').sum())}")

    msg("\n5. Resultado")
    p = b["prox_razao"]
    msg(f"  trecho mais próximo: razão de área na faixa ok em {((p >= .9) & (p <= 1.1)).sum()} / 911")
    tabela(b, "Todas as 911")
    tabela(b[b["no_produto"] == "n"], "231 fora do produto de postos (prioridade)")
    tabela(b[b["no_produto"] == "s"], "680 no produto de postos")

    os.makedirs(SAIDA, exist_ok=True)
    cols = ["idx", "Gauge-ID", "tipo", "estacao", "no_produto", "Lat", "Lon", "WSHDBDSqKM",
            "no3_COMID", "no3_zona", "no3_dist_m", "prox_uparea", "prox_razao",
            "area_COMID", "area_uparea", "area_dist_m", "area_razao", f"n_trechos_{int(RAIO_BUSCA)}m",
            "classe", "abaixo_25km2", "mudou_vs_prox", "mhpi_COMID_estacao"]
    b[cols].to_csv(os.path.join(SAIDA, "qm_03_area_merit_por_bacia.csv"), index=False)
    with open(os.path.join(SAIDA, "qm_03_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for n in sorted(os.listdir(SAIDA)):
        msg(f"  {n}: {os.path.getsize(os.path.join(SAIDA, n)):,} B")


if __name__ == "__main__":
    main()
