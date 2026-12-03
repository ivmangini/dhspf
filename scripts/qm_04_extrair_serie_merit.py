r"""
qm_04_extrair_serie_merit.py — Projeto dHSPF, frente D34 (ponto 5 → série δMC na rede MERIT)
2026-11-28

Extrai do S3 (sem baixar o store inteiro) a vazão δHBV2.0dMC na rede MERIT para as bacias
FORA do produto de postos cujo trecho MERIT passou na conferência de área (qm_03), com o
critério decidido pelo usuário em 2026-11-28: classe "ok" (0,90–1,10) + "aceitavel"
(0,80–1,25).

  q_mhpi_merit_dmc_mm_dia.npy  [911, 16071] float32, mm/dia, ordem do mapeamento_indice.csv
    NaN: bacias não selecionadas; fora de 1980-01-02..2020-12-30 (eixo Time do store MERIT);
         dias NaN no próprio produto.

Conversão:  mm/dia = Q (m³/s) × 86,4 / uparea (km²)
  uparea = área a montante do trecho MERIT escolhido (MERIT-Basins v1.0_bugfix1), i.e. a
  "área da estação" no sentido da regra E1 (razão de áreas: lâmina do trecho aplicada à bacia).

Unidade de 'Predictions': o store não tem atributo 'units'. ANTES de converter, o script
CONFERE: para bacias E1a no produto de postos, cujo COMID do MHPI = trecho escolhido, compara
Predictions (MERIT) com dHBV2.0dMC_simulation do Zarr de postos × 0,0283168 (ft³/s → m³/s).
Se a razão mediana não estiver em [0,95; 1,05], o script PARA sem gravar a série.

SOMENTE LEITURA. Saída numa pasta nova; recusa sobrescrever.
Entradas:
  modelo/saidas/n_vazao_mhpi/qm_03_area_merit/qm_03_area_merit_por_bacia.csv
  dados/00_brutos/merit_basins/*.dbf (uparea; via tabela qm_03)
  dados/00_brutos/mhpi/1980-2020_daily_streamflow_gages (conferência de unidade)
  S3: .../1980-2020_daily_streamflow_merit/<zona>/1980-01-02_2020-12-30.zarr (Predictions, COMID)
Saídas (modelo/saidas/n_vazao_mhpi/qm_04_serie_merit/):
  q_mhpi_merit_dmc_mm_dia.npy, qm_04_tabela_bacias.csv, qm_04_conferencia_unidade.csv,
  qm_04_metadados.json, qm_04_resumo.txt

Rodar (env dhspf-dados; rede; lê alguns GB do S3):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_04_extrair_serie_merit.py
"""

import hashlib
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QM03 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi", "qm_03_area_merit",
                    "qm_03_area_merit_por_bacia.csv")
ZARR_GAGES = os.path.join(RAIZ, "dados", "00_brutos", "mhpi", "1980-2020_daily_streamflow_gages")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi", "qm_04_serie_merit")
S3_MERIT_Q = "psu-diff-water-models/dhbv2.0_40yr_dataset/1980-2020_daily_streamflow_merit"
NOME_STORE = "1980-01-02_2020-12-30.zarr"
CLASSES = ["ok", "aceitavel"]              # decisão do usuário, 2026-11-28
CAL_INI, CAL_FIM, N_DIAS = "1980-01-01", "2023-12-31", 16071
FT3_M3 = 0.0283168466
M3S_KM2_PARA_MM_DIA = 86400 / 1e6 * 1000   # = 86,4
TOL_UNIDADE = (0.95, 1.05)
# ---------------------------------------------------------

linhas = []


def msg(t=""):
    print(t, flush=True)
    linhas.append(str(t))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"ERRO: {SAIDA} já existe e não está vazia. Nada foi sobrescrito.")
    import zarr

    msg(f"qm_04_extrair_serie_merit.py — {datetime.now().isoformat(timespec='seconds')}")
    b = pd.read_csv(QM03)
    assert len(b) == 911 and (b["idx"].values == np.arange(911)).all()

    # Alvos: fora do produto de postos, classe aprovada
    sel = (b["no_produto"] == "n") & b["classe"].isin(CLASSES) & b["area_COMID"].notna()
    # Conferência de unidade: E1a no produto, trecho escolhido = COMID atribuído pelo MHPI
    conf = (b["no_produto"] == "s") & (b["tipo"] == "E1a") & \
           (b["area_COMID"] == b["mhpi_COMID_estacao"]) & b["area_COMID"].notna()
    msg(f"  alvos (fora do produto, classes {CLASSES}): {sel.sum()}")
    msg(f"  bacias para conferir a unidade (E1a, COMID = MHPI): {conf.sum()}")
    b["zona"] = (b["area_COMID"] // 1_000_000).astype("Int64").astype(str)

    # ── Leitura do S3, por zona, só as linhas necessárias ──
    msg("\n1. Leitura de Predictions (S3, linhas necessárias)")
    preciso = b[sel | conf]
    series = {}
    t_ref = None
    for z, grp in preciso.groupby("zona"):
        g = zarr.open_group(f"s3://{S3_MERIT_Q}/{z}/{NOME_STORE}", mode="r",
                            storage_options={"anon": True})
        comid = g["COMID"][:].astype(np.int64)
        pos = pd.Series(np.arange(len(comid)), index=comid)
        cz = np.unique(grp["area_COMID"].astype(np.int64).values)
        linhas_z = np.sort(pos.loc[cz].values)
        t0 = datetime.now()
        P = g["Predictions"].get_orthogonal_selection((linhas_z, slice(None)))
        t = g["Time"][:]
        units_t = g["Time"].attrs.get("units")
        if t_ref is None:
            t_ref = (t, units_t)
        assert np.array_equal(t, t_ref[0]) and units_t == t_ref[1], f"Time difere na zona {z}"
        for k, c in zip(linhas_z, comid[linhas_z]):
            series[int(c)] = P[np.searchsorted(linhas_z, k)]
        msg(f"  zona {z}: {len(cz)} COMIDs em {(datetime.now() - t0).seconds} s")

    t, units_t = t_ref
    assert units_t.startswith("days since "), units_t
    origem = pd.Timestamp(units_t.replace("days since ", ""))
    datas = origem + pd.to_timedelta(t, unit="D")
    assert (np.diff(datas.values) == np.timedelta64(1, "D")).all()
    msg(f"  Time MERIT: {datas[0].date()}..{datas[-1].date()} ({len(datas)} dias)")
    cal = pd.date_range(CAL_INI, CAL_FIM, freq="D")
    j_cal = cal.get_indexer(datas)
    assert (j_cal >= 0).all()

    # ── 2. Conferência de unidade ──
    msg("\n2. Conferência de unidade: Predictions × dHBV2.0dMC_simulation (postos) × 0,0283168")
    gg = zarr.open_group(ZARR_GAGES, mode="r")
    gid = np.array([str(x).strip() for x in gg["GAGEID"][:]])
    tg = pd.to_datetime(gg["Time"][:])
    jg = tg.get_indexer(datas)
    assert (jg >= 0).all()
    dmc = gg["dHBV2.0dMC_simulation"]
    reg = []
    for _, r in b[conf].iterrows():
        posto = r["estacao"].replace("USGS-", "")
        ig = int(np.where(gid == posto)[0][0])
        q_gage = dmc[ig, :][jg].astype(np.float64) * FT3_M3
        q_merit = series[int(r["area_COMID"])]
        m = np.isfinite(q_gage) & np.isfinite(q_merit) & (q_gage > 0)
        reg.append({"idx": r["idx"], "estacao": r["estacao"], "COMID": int(r["area_COMID"]),
                    "dias": int(m.sum()),
                    "razao_mediana": float(np.median(q_merit[m] / q_gage[m])) if m.any() else np.nan,
                    "dif_abs_max_m3s": float(np.max(np.abs(q_merit[m] - q_gage[m]))) if m.any() else np.nan})
    cu = pd.DataFrame(reg)
    rm = cu["razao_mediana"]
    msg(f"  n = {len(cu)} | razão mediana: p5 {rm.quantile(.05):.4f}, mediana {rm.median():.4f}, "
        f"p95 {rm.quantile(.95):.4f}")
    if not (TOL_UNIDADE[0] <= rm.median() <= TOL_UNIDADE[1]):
        os.makedirs(SAIDA, exist_ok=True)
        cu.to_csv(os.path.join(SAIDA, "qm_04_conferencia_unidade.csv"), index=False)
        sys.exit("PARADO: unidade de Predictions NÃO confirmada como m³/s. Série não gravada.")
    msg("  unidade confirmada: Predictions em m³/s")

    # ── 3. Série em mm/dia ──
    msg("\n3. Série em mm/dia (÷ uparea do trecho)")
    q = np.full((911, N_DIAS), np.nan, dtype=np.float32)
    for _, r in b[sel].iterrows():
        s = series[int(r["area_COMID"])] * M3S_KM2_PARA_MM_DIA / r["area_uparea"]
        q[int(r["idx"]), j_cal] = s.astype(np.float32)
    b["selecionada"] = np.where(sel, "s", "")
    b["dias_validos_merit"] = np.isfinite(q).sum(1)
    v = q[np.isfinite(q)]
    msg(f"  bacias com série: {int((b['dias_validos_merit'] > 0).sum())} | válidos {v.size:,} | "
        f"negativos {(v < 0).sum()} | mm/dia p1 {np.percentile(v, 1):.3f}, mediana {np.median(v):.3f}, "
        f"p99 {np.percentile(v, 99):.2f}, máx {v.max():.1f}")
    dv = b.loc[sel, "dias_validos_merit"]
    msg(f"  dias válidos por bacia: mín {dv.min()}, máx {dv.max()}")
    nan_dias = np.isnan(q[sel.values][:, j_cal]).all(0)
    if nan_dias.any():
        k = np.where(nan_dias)[0]
        blocos = np.split(k, np.where(np.diff(k) != 1)[0] + 1)
        msg("  dias NaN no próprio produto (todas as selecionadas): " +
            ", ".join(f"{datas[x[0]].date()}..{datas[x[-1]].date()}" for x in blocos))
    medias = np.nanmean(q[sel.values], axis=1)
    msg(f"  lâmina média por bacia (mm/dia): p5 {np.percentile(medias, 5):.2f}, "
        f"mediana {np.median(medias):.2f}, p95 {np.percentile(medias, 95):.2f}")

    # ── 4. Gravar ──
    msg("\n4. Gravando")
    os.makedirs(SAIDA, exist_ok=True)
    p_npy = os.path.join(SAIDA, "q_mhpi_merit_dmc_mm_dia.npy")
    np.save(p_npy, q)
    cu.to_csv(os.path.join(SAIDA, "qm_04_conferencia_unidade.csv"), index=False)
    cols = ["idx", "Gauge-ID", "tipo", "estacao", "no_produto", "WSHDBDSqKM", "classe",
            "selecionada", "area_COMID", "zona", "area_uparea", "area_razao", "area_dist_m",
            "dias_validos_merit"]
    b[cols].to_csv(os.path.join(SAIDA, "qm_04_tabela_bacias.csv"), index=False)
    meta = {
        "script": "qm_04_extrair_serie_merit.py",
        "data_geracao": datetime.now().isoformat(timespec="seconds"),
        "decisao": "D34 ponto 5; classes ok + aceitavel (usuário, 2026-11-28)",
        "fonte": f"s3://{S3_MERIT_Q} (δHBV2.0dMC, Song et al. 2025)",
        "forma": [911, N_DIAS], "dtype": "float32", "unidade": "mm/dia",
        "conversao": "mm/dia = Q (m³/s) × 86,4 / uparea (km², MERIT-Basins v1.0_bugfix1)",
        "unidade_predictions": "m³/s (confirmada por comparação com o Zarr de postos)",
        "n_selecionadas": int(sel.sum()),
        "periodo_valido": f"{datas[0].date()}..{datas[-1].date()}",
        "sha256": {os.path.basename(p_npy): sha256(p_npy)},
    }
    with open(os.path.join(SAIDA, "qm_04_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(SAIDA, "qm_04_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for n in sorted(os.listdir(SAIDA)):
        msg(f"  {n}: {os.path.getsize(os.path.join(SAIDA, n)):,} B")


if __name__ == "__main__":
    main()
