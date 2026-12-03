r"""
qm_02_inventario_merit.py — Projeto dHSPF, frente "vazão MHPI como entrada" (D34, ponto 5)
2026-11-27

INVENTÁRIO, SEM BAIXAR A VAZÃO: δHBV2.0dMC na rede MERIT
(s3://psu-diff-water-models/dhbv2.0_40yr_dataset/1980-2020_daily_streamflow_merit).

  (a) Volume e estrutura: tamanho por zona e por array, formas, tipos, blocos (chunks),
      eixo de tempo, atributos. 'Predictions' NÃO é lido.
  (b) Localização do trecho MERIT do ponto NO3 das 911 bacias:
      lê só COMID, GAGEID e Geometry de cada zona (~113 MB no total, em memória, nada é
      gravado do bruto) e acha, para cada ponto NO3 (Lat/Lon do IWAND = local do posto WQP),
      o trecho MERIT mais próximo (distância em EPSG:5070), o 2º mais próximo e quantos
      trechos há a ≤ 500 m (ambiguidade em confluências).
  (c) Validação do método: o próprio produto liga postos GAGES-II a COMIDs (array GAGEID).
      Para as estações (e1) que aparecem lá, compara o COMID do MHPI com o COMID mais
      próximo das coordenadas da estação (GageLatitude/Longitude do Zarr de postos).
      Nas E1a, estação = ponto NO3, então é a validação direta do caso de interesse.
  (d) Custo estimado de extrair depois só os COMIDs encontrados (blocos de Predictions
      que seriam lidos), por zona.

Limitação conhecida: o produto não traz área de drenagem por COMID, então aqui não há
conferência de área (precisaria do 'uparea' do MERIT-Basins, download externo).

SOMENTE LEITURA. Saída numa pasta nova; recusa sobrescrever.
Entradas:
  S3 público MHPI (anônimo)
  dados/00_brutos/mhpi/1980-2020_daily_streamflow_gages   (qm_00; coordenadas dos postos)
  dados/02_modelo_input/mapeamento_indice.csv
  dados/01_intermediarios/e6_selecao/e6_02_lista_final.csv
  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/attributes/Basin_Attributes.csv (Lat, Lon)
  modelo/saidas/n_vazao_mhpi/qm_01_serie/qm_01_tabela_bacias.csv (no_produto)
Saídas (modelo/saidas/n_vazao_mhpi/qm_02_inventario_merit/):
  qm_02_inventario.json, qm_02_trecho_merit_por_bacia.csv, qm_02_resumo.txt

Rodar no PC (env dhspf-dados; rede):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_02_inventario_merit.py
"""

import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S3_BASE = "psu-diff-water-models/dhbv2.0_40yr_dataset"
S3_MERIT_Q = f"{S3_BASE}/1980-2020_daily_streamflow_merit"
S3_MERIT_FLUX = f"{S3_BASE}/1980-2020_daily_flux_merit"
ZONAS = ["71", "72", "73", "74", "75", "77", "78"]
NOME_STORE = "1980-01-02_2020-12-30.zarr"
ZARR_GAGES = os.path.join(RAIZ, "dados", "00_brutos", "mhpi", "1980-2020_daily_streamflow_gages")
MAPA = os.path.join(RAIZ, "dados", "02_modelo_input", "mapeamento_indice.csv")
LISTA = os.path.join(RAIZ, "dados", "01_intermediarios", "e6_selecao", "e6_02_lista_final.csv")
ATRIB = os.path.join(RAIZ, "dados", "00_brutos", "iwand", "IWAND-Nitrogen-CSV", "attributes",
                     "Basin_Attributes.csv")
QM01 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi", "qm_01_serie", "qm_01_tabela_bacias.csv")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi", "qm_02_inventario_merit")
CRS_METROS = "EPSG:5070"     # Albers CONUS, distâncias em metros
RAIO_AMBIG = 500.0           # m
# ---------------------------------------------------------

linhas = []


def msg(t=""):
    print(t, flush=True)
    linhas.append(str(t))


def ler_vlen_utf8(fs, caminho):
    """
    Lê um array de texto gravado com filtro vlen-utf8 e dtype '<U8'. O zarr 2.18 recusa
    decodificar essa combinação ("Cannot change data-type for array of references"),
    então os blocos são lidos e decodificados direto com numcodecs.
    """
    import numcodecs
    meta = json.loads(fs.cat(f"{caminho}/.zarray"))
    comp = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None
    filtros = [numcodecs.get_codec(f) for f in (meta["filters"] or [])]
    n, ch = meta["shape"][0], meta["chunks"][0]
    partes = []
    for k in range(int(np.ceil(n / ch))):
        dado = fs.cat(f"{caminho}/{k}")
        if comp:
            dado = comp.decode(dado)
        for flt in reversed(filtros):
            dado = flt.decode(dado)
        partes.append(np.asarray(dado, dtype=object))
    return np.array([str(x).strip() for x in np.concatenate(partes)[:n]])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"ERRO: {SAIDA} já existe e não está vazia. Nada foi sobrescrito.")

    import s3fs
    import zarr
    import geopandas as gpd
    from shapely import wkb

    msg(f"qm_02_inventario_merit.py — {datetime.now().isoformat(timespec='seconds')}")
    fs = s3fs.S3FileSystem(anon=True)
    inv = {"data": datetime.now().isoformat(timespec="seconds"), "s3": f"s3://{S3_MERIT_Q}",
           "zonas": {}}

    # ── (a) Volume e estrutura ──
    msg("\n(a) Volume e estrutura (sem ler Predictions)")
    tot_q = tot_flux = 0
    trechos = []
    for z in ZONAS:
        loja = f"{S3_MERIT_Q}/{z}/{NOME_STORE}"
        g = zarr.open_group(f"s3://{loja}", mode="r", storage_options={"anon": True})
        tam = {a: fs.du(f"{loja}/{a}") for a in ["COMID", "GAGEID", "Geometry", "Predictions", "Time"]}
        flux = fs.du(f"{S3_MERIT_FLUX}/{z}")
        tot_q += sum(tam.values())
        tot_flux += flux
        P = g["Predictions"]
        t_units = g["Time"].attrs.get("units")
        t = g["Time"][:]
        info = {
            "bytes_por_array": tam, "bytes_flux_merit": flux,
            "Predictions": {"shape": list(P.shape), "dtype": str(P.dtype), "chunks": list(P.chunks),
                            "units_attr": P.attrs.get("units")},
            "Time": {"n": int(len(t)), "units": t_units, "primeiro": int(t[0]), "ultimo": int(t[-1])},
            "attrs": {k: g.attrs.get(k) for k in ["StartTime", "EndTime", "Version", "UseReservoirs"]},
        }
        inv["zonas"][z] = info
        msg(f"  zona {z}: {P.shape[0]:>6,} COMIDs × {P.shape[1]} dias {P.dtype} | Predictions "
            f"{tam['Predictions'] / 1e9:5.2f} GB, Geometry {tam['Geometry'] / 1e6:5.1f} MB | "
            f"flux {flux / 1e9:5.2f} GB | units={P.attrs.get('units')}")

        # COMID, GAGEID, Geometry (pequenos) para localizar trechos
        comid = g["COMID"][:].astype(np.int64)
        gage = ler_vlen_utf8(fs, f"{loja}/GAGEID")
        geom = [wkb.loads(bytes(r).rstrip(b"\x00")) for r in g["Geometry"][:]]
        trechos.append(pd.DataFrame({"zona": z, "linha_zarr": np.arange(len(comid)),
                                     "COMID": comid, "GAGEID_merit": gage, "geometry": geom}))
    inv["total_bytes_streamflow_merit"] = tot_q
    inv["total_bytes_flux_merit"] = tot_flux
    T0 = inv["zonas"]["73"]["Time"]
    msg(f"  TOTAL streamflow_merit: {tot_q / 1e9:.2f} GB | flux_merit: {tot_flux / 1e9:.2f} GB")
    msg(f"  Time: {T0['n']} dias, '{T0['units']}' → 1980-01-02..2020-12-30 (2 dias a menos que o Zarr de postos)")
    msg("  Predictions sem atributo de unidade; o notebook oficial compara com Observations×0,0283168"
        " → m³/s (inferência a confirmar)")

    tr = gpd.GeoDataFrame(pd.concat(trechos, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    n_dup = int(tr["COMID"].duplicated().sum())
    msg(f"  trechos lidos: {len(tr):,} (COMIDs repetidos entre zonas: {n_dup})")
    com_gage = tr[tr["GAGEID_merit"] != "00000000"]
    msg(f"  COMIDs com posto GAGES-II atribuído: {len(com_gage):,} "
        f"(tamanhos do ID: {sorted(com_gage['GAGEID_merit'].str.len().unique().tolist())})")
    tr_m = tr.to_crs(CRS_METROS)

    # ── (b) Trecho MERIT mais próximo do ponto NO3 ──
    msg("\n(b) Trecho MERIT mais próximo de cada ponto NO3 (911 bacias)")
    mapa = pd.read_csv(MAPA, dtype={"Gauge-ID": str})
    lista = pd.read_csv(LISTA, dtype={"Gauge-ID": str, "estacao": str})[["Gauge-ID", "estacao", "tipo"]]
    atr = pd.read_csv(ATRIB, dtype={"Gauge-ID": str}, usecols=["Gauge-ID", "Lat", "Lon", "WSHDBDSqKM"])
    q1 = pd.read_csv(QM01, dtype={"Gauge-ID": str})[["Gauge-ID", "no_produto"]]
    b = mapa.merge(lista, on="Gauge-ID", how="left").merge(atr, on="Gauge-ID", how="left") \
            .merge(q1, on="Gauge-ID", how="left")
    assert b[["Lat", "Lon"]].notna().all().all(), "bacia sem Lat/Lon no IWAND"
    b["tipo"] = np.where(b["tipo"].str.contains("E1a"), "E1a", "E1b")
    b["posto_num"] = b["estacao"].str.replace("USGS-", "", regex=False).str.strip()

    def mais_proximos(lat, lon, prefixo):
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(CRS_METROS)
        sidx = tr_m.sindex
        out = []
        for p in pts.geometry:
            cand = list(sidx.query(p.buffer(20_000)))      # até 20 km
            if not cand:
                out.append((np.nan, np.nan, np.nan, np.nan, 0))
                continue
            d = tr_m.geometry.iloc[cand].distance(p).values
            o = np.argsort(d)
            i1 = cand[o[0]]
            d2 = d[o[1]] if len(o) > 1 else np.nan
            out.append((tr_m["COMID"].iloc[i1], tr_m["zona"].iloc[i1], d[o[0]], d2,
                        int((d <= RAIO_AMBIG).sum())))
        return pd.DataFrame(out, columns=[f"{prefixo}_COMID", f"{prefixo}_zona", f"{prefixo}_dist_m",
                                          f"{prefixo}_dist_2o_m", f"{prefixo}_n_{int(RAIO_AMBIG)}m"])

    near_no3 = mais_proximos(b["Lat"].values, b["Lon"].values, "no3")
    b = pd.concat([b, near_no3], axis=1)
    d = b["no3_dist_m"]
    msg(f"  com trecho a ≤ 20 km: {d.notna().sum()} / 911 | distância p50 {d.median():.0f} m, "
        f"p90 {d.quantile(.9):.0f} m, máx {d.max():.0f} m")
    for lim in [100, 250, 500, 1000, 2000]:
        msg(f"    ≤ {lim:>4} m: {(d <= lim).sum():>3} (fora do produto de postos: "
            f"{((d <= lim) & (b.no_produto == 'n')).sum():>3} / {(b.no_produto == 'n').sum()})")
    amb = b[f"no3_n_{int(RAIO_AMBIG)}m"] >= 2
    msg(f"  com ≥ 2 trechos a ≤ {RAIO_AMBIG:.0f} m (ambíguos, ex.: confluência): {amb.sum()}")

    # ── (c) Validação com a atribuição do próprio MHPI ──
    msg("\n(c) Validação: COMID que o MHPI atribui à estação × trecho mais próximo")
    gg = zarr.open_group(ZARR_GAGES, mode="r")
    gid = np.array([str(x).strip() for x in gg["GAGEID"][:]])
    lat_g = dict(zip(gid, gg.attrs["GageLatitude"]))
    lon_g = dict(zip(gid, gg.attrs["GageLongitude"]))
    mhpi_comid = dict(zip(com_gage["GAGEID_merit"], com_gage["COMID"]))
    b["mhpi_COMID_estacao"] = b["posto_num"].map(mhpi_comid)
    tem = b["mhpi_COMID_estacao"].notna() & b["posto_num"].isin(lat_g.keys())
    msg(f"  estações das 911 com COMID atribuído pelo MHPI: {b['mhpi_COMID_estacao'].notna().sum()}")
    sub = b[tem]
    near_est = mais_proximos(sub["posto_num"].map(lat_g).values, sub["posto_num"].map(lon_g).values, "est")
    near_est.index = sub.index
    b = b.join(near_est)
    b["acerto_estacao"] = np.where(tem, (b["est_COMID"] == b["mhpi_COMID_estacao"]), np.nan)
    b["acerto_no3_E1a"] = np.where(tem & (b.tipo == "E1a"),
                                   (b["no3_COMID"] == b["mhpi_COMID_estacao"]), np.nan)
    a1 = b["acerto_estacao"].dropna()
    a2 = b["acerto_no3_E1a"].dropna()
    msg(f"  coord. da estação → mesmo COMID do MHPI: {int(a1.sum())} / {len(a1)} ({a1.mean():.1%})")
    msg(f"  E1a, coord. do ponto NO3 → mesmo COMID do MHPI: {int(a2.sum())} / {len(a2)} ({a2.mean():.1%})")
    for lim in [100, 250, 500]:
        s = b[(b["acerto_estacao"].notna()) & (b["est_dist_m"] <= lim)]["acerto_estacao"]
        if len(s):
            msg(f"    estações a ≤ {lim} m do trecho: acerto {s.mean():.1%} (n={len(s)})")
    nao_amb = b[(b["acerto_estacao"].notna()) & (b[f"est_n_{int(RAIO_AMBIG)}m"] == 1)]["acerto_estacao"]
    msg(f"    estações sem ambiguidade (1 trecho a ≤ {RAIO_AMBIG:.0f} m): acerto {nao_amb.mean():.1%} "
        f"(n={len(nao_amb)})")

    # ── (d) Custo de extrair só os COMIDs encontrados ──
    msg("\n(d) Custo estimado de extrair depois só esses COMIDs (blocos de Predictions)")
    alvo = tr.set_index(["zona", "COMID"])["linha_zarr"]
    custo = {}
    tot_b = 0
    for z in ZONAS:
        info = inv["zonas"][z]["Predictions"]
        cz = b.loc[b["no3_zona"] == z, "no3_COMID"].dropna().astype(np.int64).unique()
        if len(cz) == 0:
            continue
        linhas_z = alvo.loc[z].reindex(cz).dropna().astype(int).values
        blocos_lin = np.unique(linhas_z // info["chunks"][0])
        n_blocos_lin = int(np.ceil(info["shape"][0] / info["chunks"][0]))
        frac = len(blocos_lin) / n_blocos_lin
        bytes_z = frac * inv["zonas"][z]["bytes_por_array"]["Predictions"]
        tot_b += bytes_z
        custo[z] = {"n_comids": int(len(cz)), "blocos_de_linhas": int(len(blocos_lin)),
                    "de_total": n_blocos_lin, "bytes_estimados": int(bytes_z)}
        msg(f"  zona {z}: {len(cz):>3} COMIDs em {len(blocos_lin):>2}/{n_blocos_lin} faixas de linhas "
            f"→ ~{bytes_z / 1e9:.2f} GB a ler")
    inv["custo_extracao"] = custo
    msg(f"  TOTAL estimado: ~{tot_b / 1e9:.2f} GB lidos (de {tot_q / 1e9:.2f} GB); "
        f"o resultado final seria só {b['no3_COMID'].notna().sum()} × 14974 float64 "
        f"(~{b['no3_COMID'].notna().sum() * 14974 * 8 / 1e6:.0f} MB)")

    # ── Gravar ──
    os.makedirs(SAIDA, exist_ok=True)
    cols = ["idx", "Gauge-ID", "tipo", "estacao", "no_produto", "Lat", "Lon", "WSHDBDSqKM",
            "no3_COMID", "no3_zona", "no3_dist_m", "no3_dist_2o_m", f"no3_n_{int(RAIO_AMBIG)}m",
            "mhpi_COMID_estacao", "est_COMID", "est_dist_m", f"est_n_{int(RAIO_AMBIG)}m",
            "acerto_estacao", "acerto_no3_E1a"]
    b["no3_COMID"] = b["no3_COMID"].astype("Int64")
    b["est_COMID"] = b["est_COMID"].astype("Int64")
    b["mhpi_COMID_estacao"] = b["mhpi_COMID_estacao"].astype("Int64")
    b[cols].to_csv(os.path.join(SAIDA, "qm_02_trecho_merit_por_bacia.csv"), index=False)
    with open(os.path.join(SAIDA, "qm_02_inventario.json"), "w", encoding="utf-8") as f:
        json.dump(inv, f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(SAIDA, "qm_02_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for n in sorted(os.listdir(SAIDA)):
        msg(f"  {n}: {os.path.getsize(os.path.join(SAIDA, n)):,} B")
    msg(f"  saída: {SAIDA}")


if __name__ == "__main__":
    main()
