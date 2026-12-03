r"""
qm_01_montar_serie_mhpi.py — Projeto dHSPF, frente "vazão MHPI como entrada" (D34, ponto 3)
2026-11-27

Monta a vazão simulada δHBV2.0 (Song et al. 2025) por bacia, no formato do pickle:
  q_mhpi_uh_mm_dia.npy   [911, 16071] float32   δHBV2.0UH  (propagação hidrograma unitário)
  q_mhpi_dmc_mm_dia.npy  [911, 16071] float32   δHBV2.0dMC (propagação Muskingum-Cunge)
  ordem das linhas = dados/02_modelo_input/mapeamento_indice.csv (idx 0..910)
  calendário = 1980-01-01..2023-12-31 (o do pickle)

Regras (pedido do usuário, ponto 3):
  - Unidade do produto = ft³/s (atributo 'units' do Zarr; conferido no ponto 2) → converte
    pela regra E1 (e1_07_limpar_converter_vazao.py):
        lâmina (mm/dia) = Q (ft³/s) × 2,446576 / A_estação (km²)
    A_estação = a MESMA área usada na E1 para aquele Gauge-ID (coluna area_usada do
    e1_07_resumo_por_posto.csv): área USGS da estação; se a estação não tem área no USGS,
    a do IWAND. Para E1b, a estação é o posto USGS pareado (E1b: área da estação pareada).
  - NaN: bacia cujo posto não está no produto; dias fora do produto (após 2020-12-31);
    dias em que o próprio produto é NaN (δMC: 1980-01-01 e 2019-12-31..2020-12-31).
  - Datas alinhadas pelo array 'Time' do Zarr (1980-01-01..2020-12-31, contínuo), não pelos
    atributos StartTime/EndTime (que dizem 1980-01-02..2020-12-30 e não batem com o array).
  - Lista das 2.807 bacias de treino: não existe no produto nem no paper → coluna
    'treino_2807' = "indisponivel" (não inventada).

Conferência de alinhamento (não é diagnóstico de desempenho): o produto também traz a vazão
OBSERVADA nos postos ('Observations', ft³/s). Convertida pela mesma regra, ela deve bater
com o alvo q_mm_dia do pickle original nos dias em comum (mesma estação, mesma área).
Razão mediana ≈ 1 e correlação ≈ 1 confirmam posto, área e datas.

SOMENTE LEITURA das entradas. Não altera o pickle nem saídas vo_. Saída numa pasta nova;
recusa sobrescrever.

Entradas:
  dados/00_brutos/mhpi/1980-2020_daily_streamflow_gages   (qm_00)
  dados/02_modelo_input/mapeamento_indice.csv, iwand_nitrogen.pkl (só target[:, :, 0])
  dados/01_intermediarios/e6_selecao/e6_02_lista_final.csv      (estacao, tipo)
  dados/01_intermediarios/e1_vazao/e1_07_resumo_por_posto.csv   (áreas da E1)
Saídas (modelo/saidas/n_vazao_mhpi/qm_01_serie/):
  q_mhpi_uh_mm_dia.npy, q_mhpi_dmc_mm_dia.npy, qm_01_tabela_bacias.csv,
  qm_01_metadados.json, qm_01_resumo.txt

Rodar no PC (env dhspf-dados; ~3 GB de RAM livre por causa do pickle):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_01_montar_serie_mhpi.py
"""

import hashlib
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import zarr

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ZARR = os.path.join(RAIZ, "dados", "00_brutos", "mhpi", "1980-2020_daily_streamflow_gages")
MAPA = os.path.join(RAIZ, "dados", "02_modelo_input", "mapeamento_indice.csv")
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
LISTA = os.path.join(RAIZ, "dados", "01_intermediarios", "e6_selecao", "e6_02_lista_final.csv")
RESUMO_E1 = os.path.join(RAIZ, "dados", "01_intermediarios", "e1_vazao", "e1_07_resumo_por_posto.csv")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi", "qm_01_serie")
CAL_INI, CAL_FIM, N_DIAS = "1980-01-01", "2023-12-31", 16071
CFS_KM2_PARA_MM_DIA = 0.0283168466 * 86400 / 1e6 * 1000   # = 2,446576 (igual à E1)
VERSOES = {"uh": "dHBV2.0UH_simulation", "dmc": "dHBV2.0dMC_simulation"}
UNIDADE_ESPERADA = "ft3/s"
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

    msg(f"qm_01_montar_serie_mhpi.py — {datetime.now().isoformat(timespec='seconds')}")

    # ── 1. Bacias, estações e áreas da E1 ──
    msg("\n1. Bacias (ordem do mapeamento) e áreas da E1")
    mapa = pd.read_csv(MAPA, dtype={"Gauge-ID": str})
    assert len(mapa) == 911 and (mapa["idx"].values == np.arange(911)).all(), "mapeamento inesperado"
    lista = pd.read_csv(LISTA, dtype={"Gauge-ID": str, "estacao": str})[
        ["Gauge-ID", "estacao", "tipo", "WSHDBDSqKM"]]
    e1 = pd.read_csv(RESUMO_E1, dtype={"Gauge-ID": str, "estacao": str})[
        ["Gauge-ID", "estacao", "area_iwand_km2", "area_estacao_km2", "area_usada"]]
    b = mapa.merge(lista, on="Gauge-ID", how="left").merge(
        e1, on="Gauge-ID", how="left", suffixes=("", "_e1"))
    assert b["estacao"].notna().all(), "bacia sem estação na lista final"
    assert b["area_usada"].notna().all(), "bacia sem linha no e1_07_resumo"
    assert (b["estacao"] == b["estacao_e1"]).all(), "estação diferente entre e6_02 e e1_07"
    b["tipo"] = np.where(b["tipo"].str.contains("E1a"), "E1a", "E1b")
    # Mesma área da E1 (e1_07, linhas 165-172)
    b["area_conv_km2"] = np.where(b["area_usada"] == "USGS", b["area_estacao_km2"], b["area_iwand_km2"])
    b["fonte_area"] = b["area_usada"]
    b["posto_num"] = b["estacao"].str.replace("USGS-", "", regex=False).str.strip()
    msg(f"  {len(b)} bacias | E1a {int((b.tipo == 'E1a').sum())}, E1b {int((b.tipo == 'E1b').sum())}")
    msg(f"  área de conversão: USGS {int((b.fonte_area == 'USGS').sum())}, "
        f"outra {int((b.fonte_area != 'USGS').sum())}")

    # ── 2. Produto MHPI ──
    msg("\n2. Produto δHBV2.0 (Zarr local)")
    g = zarr.open_group(ZARR, mode="r")
    for k in list(VERSOES.values()) + ["Observations"]:
        u = g[k].attrs.get("units")
        if u != UNIDADE_ESPERADA:
            sys.exit(f"ERRO: unidade de {k} = {u!r}, esperada {UNIDADE_ESPERADA!r}. Revisar conversão.")
    msg(f"  unidade conferida: {UNIDADE_ESPERADA} (simulações e observações)")
    gid = np.array([str(x).strip() for x in g["GAGEID"][:]])
    pos_zarr = {s: i for i, s in enumerate(gid)}
    area_mhpi = np.asarray(g.attrs["DrainageArea_km2"], dtype=float)
    tz = pd.to_datetime(g["Time"][:])
    assert (np.diff(tz.values) == np.timedelta64(1, "D")).all(), "Time do Zarr não é diário contínuo"
    msg(f"  {len(gid)} postos | Time {tz[0].date()}..{tz[-1].date()} ({len(tz)} dias) | "
        f"attrs StartTime/EndTime = {g.attrs['StartTime']}/{g.attrs['EndTime']} (não usados)")

    cal = pd.date_range(CAL_INI, CAL_FIM, freq="D")
    assert len(cal) == N_DIAS
    j_cal = cal.get_indexer(tz)            # posição de cada dia do Zarr no calendário
    assert (j_cal >= 0).all(), "dia do Zarr fora do calendário do pickle"

    b["idx_zarr"] = b["posto_num"].map(pos_zarr)
    b["no_produto"] = np.where(b["idx_zarr"].notna(), "s", "n")
    pres = b["idx_zarr"].notna().values
    rows_b = np.where(pres)[0]
    rows_z = b.loc[pres, "idx_zarr"].astype(int).values
    msg(f"  no produto: {pres.sum()} / 911 (E1a {int(((b.tipo == 'E1a') & pres).sum())}, "
        f"E1b {int(((b.tipo == 'E1b') & pres).sum())})")

    b["area_mhpi_km2"] = np.nan
    b.loc[pres, "area_mhpi_km2"] = area_mhpi[rows_z]
    b["razao_area_mhpi_conv"] = b["area_mhpi_km2"] / b["area_conv_km2"]
    b["treino_2807"] = "indisponivel"

    # Leitura só das linhas necessárias, em ordem crescente (exigido pelo zarr)
    ordem = np.argsort(rows_z)
    zs = rows_z[ordem]
    fator = (CFS_KM2_PARA_MM_DIA / b["area_conv_km2"].values[rows_b])[:, None]

    def montar(nome):
        bruto = g[nome].get_orthogonal_selection((zs, slice(None)))
        bloco = np.empty_like(bruto)
        bloco[ordem] = bruto              # volta à ordem das bacias
        out = np.full((911, N_DIAS), np.nan, dtype=np.float32)
        out[np.ix_(rows_b, j_cal)] = (bloco.astype(np.float64) * fator).astype(np.float32)
        return out

    series = {}
    for v, nome in VERSOES.items():
        series[v] = montar(nome)
        q = series[v]
        b[f"dias_validos_{v}"] = np.isfinite(q).sum(1)
        val = q[np.isfinite(q)]
        msg(f"  {nome}: válidos {np.isfinite(q).sum():,} | negativos {(val < 0).sum()} | "
            f"mm/dia p1 {np.percentile(val, 1):.3f}, mediana {np.median(val):.3f}, "
            f"p99 {np.percentile(val, 99):.2f}, máx {val.max():.1f}")
        dias_nan_prod = np.isnan(q[rows_b][:, j_cal]).all(0)
        if dias_nan_prod.any():
            k = np.where(dias_nan_prod)[0]
            blocos = np.split(k, np.where(np.diff(k) != 1)[0] + 1)
            txt = ", ".join(f"{tz[x[0]].date()}..{tz[x[-1]].date()}" for x in blocos)
            msg(f"    dias NaN no próprio produto (todas as bacias): {dias_nan_prod.sum()} ({txt})")

    # ── 3. Conferência de alinhamento: Observations do MHPI × alvo do pickle ──
    msg("\n3. Conferência: vazão observada do produto × q_mm_dia do pickle (mesma regra)")
    obs_mhpi = montar("Observations")
    msg("  carregando target do pickle (só leitura) ...")
    with open(PICKLE, "rb") as f:
        _, target, _ = pickle.load(f)
    q_pkl = target[:, :, 0].astype(np.float32)
    del target
    razao, corr, ncom = np.full(911, np.nan), np.full(911, np.nan), np.zeros(911, int)
    for i in rows_b:
        a, c = obs_mhpi[i], q_pkl[i]
        m = np.isfinite(a) & np.isfinite(c) & (c > 0)
        ncom[i] = m.sum()
        if m.sum() >= 30:
            razao[i] = np.median(a[m] / c[m])
            # Pearson à mão (sem BLAS: evita depender de DLL do MKL fora do env ativado)
            x = a[m].astype(np.float64) - a[m].mean(dtype=np.float64)
            y = c[m].astype(np.float64) - c[m].mean(dtype=np.float64)
            den = np.sqrt((x * x).sum() * (y * y).sum())
            if den > 0:
                corr[i] = (x * y).sum() / den
    b["conf_dias_comuns"] = ncom
    b["conf_razao_mediana_obs"] = razao
    b["conf_corr_obs"] = corr
    ok = np.isfinite(razao)
    msg(f"  bacias comparáveis (≥30 dias comuns): {ok.sum()} / {pres.sum()}")
    if ok.any():
        msg(f"  razão mediana obs_MHPI/obs_pickle: p5 {np.nanpercentile(razao, 5):.4f}, "
            f"mediana {np.nanmedian(razao):.4f}, p95 {np.nanpercentile(razao, 95):.4f}")
        msg(f"  correlação: p5 {np.nanpercentile(corr, 5):.4f}, mediana {np.nanmedian(corr):.4f}")
        fora = ok & ((razao < 0.95) | (razao > 1.05) | (corr < 0.99))
        b["conf_alerta"] = np.where(fora, "s", "")
        msg(f"  bacias com razão fora de [0,95; 1,05] ou corr < 0,99: {fora.sum()} "
            f"(ver coluna conf_alerta)")

    # ── 4. Gravar ──
    msg("\n4. Gravando")
    os.makedirs(SAIDA, exist_ok=True)
    arqs = {}
    for v in VERSOES:
        p = os.path.join(SAIDA, f"q_mhpi_{v}_mm_dia.npy")
        np.save(p, series[v])
        arqs[os.path.basename(p)] = p
    cols = ["idx", "Gauge-ID", "tipo", "estacao", "no_produto", "idx_zarr", "treino_2807",
            "dias_validos_uh", "dias_validos_dmc", "area_conv_km2", "fonte_area",
            "WSHDBDSqKM", "area_mhpi_km2", "razao_area_mhpi_conv",
            "conf_dias_comuns", "conf_razao_mediana_obs", "conf_corr_obs", "conf_alerta"]
    p = os.path.join(SAIDA, "qm_01_tabela_bacias.csv")
    b["idx_zarr"] = b["idx_zarr"].astype("Int64")
    b[[c for c in cols if c in b.columns]].to_csv(p, index=False)
    arqs[os.path.basename(p)] = p

    meta = {
        "script": "qm_01_montar_serie_mhpi.py",
        "data_geracao": datetime.now().isoformat(timespec="seconds"),
        "decisao": "D34 (ponto 3)",
        "fonte": "Song et al. 2025, δHBV2.0, Zenodo 10.5281/zenodo.13774373 v7; "
                 "s3://psu-diff-water-models/dhbv2.0_40yr_dataset/1980-2020_daily_streamflow_gages",
        "versao_produto": g.attrs.get("Version"),
        "forma": [911, N_DIAS], "dtype": "float32", "unidade": "mm/dia",
        "calendario": {"inicio": CAL_INI, "fim": CAL_FIM, "dias": N_DIAS},
        "ordem_bacias": "mapeamento_indice.csv (idx 0..910)",
        "conversao": "mm/dia = ft3/s × 2,446576 / A (km²); A = área usada na E1 (e1_07)",
        "nan": ["posto fora do produto", "após 2020-12-31",
                "δMC NaN no produto em 1980-01-01 e 2019-12-31..2020-12-31"],
        "n_no_produto": int(pres.sum()),
        "treino_2807": "lista não disponível no produto nem no paper",
        "sha256_entrada_zarr_zattrs": sha256(os.path.join(ZARR, ".zattrs")),
        "arquivos": {},
    }
    for n, pth in arqs.items():
        meta["arquivos"][n] = {"bytes": os.path.getsize(pth), "sha256": sha256(pth)}
    with open(os.path.join(SAIDA, "qm_01_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    for n, info in meta["arquivos"].items():
        msg(f"  {n}: {info['bytes']:,} B")
    with open(os.path.join(SAIDA, "qm_01_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    msg(f"  saída: {SAIDA}")


if __name__ == "__main__":
    main()
