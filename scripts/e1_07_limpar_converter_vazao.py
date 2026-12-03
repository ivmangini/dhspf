"""
e1_07_limpar_converter_vazao.py — Etapa E1c, passo 3 (limpeza e conversão da vazão).

REGRAS (decididas pelo usuário em 2026-11-07, com base no diagnóstico e1_06)
  1. Dias com qualificador ICE, EQUIP, UNAVAIL ou BACKWATER -> sem vazão (NaN).
     Dias ESTIMATED são mantidos, mas marcados (coluna 'estimado' = 1), para teste
     de sensibilidade na modelagem.
  2. Dias com vazão negativa -> NaN. As estações continuam; as com muitos dias
     negativos ficam marcadas para revisão na E6.
  3. Conversão pela razão de áreas (drainage-area ratio):
       lâmina (mm/dia)      = Q_estação (ft³/s) × 2,446576 / A_estação (km²)
       vazão no posto (ft³/s) = Q_estação × A_IWAND / A_estação
     A_estação = drainage_area do USGS (catálogo e1_02, em km²); A_IWAND = WSHDBDSqKM.
     Para os postos com vazão no próprio local, a estação é o próprio posto.
     (1 ft³/s = 0,0283168 m³/s; × 86.400 s ÷ 10⁶ m²/km² × 1000 mm/m = 2,446576)
  Não preenche lacunas: dia sem vazão fica NaN (o alvo do modelo aceita NaN).
  Estação com duas séries no mesmo dia: usa a série marcada 'Primary' no catálogo
  do USGS; se não houver marcação, a de mais dias com valor.

ENTRADA  dados/00_brutos/nwis/vazao_diaria/*.csv                      (e1_05)
         dados/00_brutos/nwis/catalogo_por_estado/*.csv                (e1_02, p/ 'primary')
         dados/01_intermediarios/e1_vazao/e1_02_catalogo_estacoes_vazao.csv (áreas)
         dados/01_intermediarios/e1_vazao/e1_04_lista_vazao.csv        (posto ↔ estação)
         IWAND attributes/Basin_Attributes.csv, in_situ_data/WQP_US_NO3.csv
SAÍDA    dados/01_intermediarios/e1_vazao/e1_07_vazao_diaria.parquet   (formato longo:
           Gauge-ID, data, q_mm_dia, q_posto_cfs, q_estacao_cfs, estimado, provisorio, motivo_nan)
         dados/01_intermediarios/e1_vazao/e1_07_resumo_por_posto.csv
         docs/logs/e1_07_<data-hora>.txt
         motivo_nan: 0 = tem vazão; 1 = sem registro; 2 = negativo; 3 = qualificador removido;
                     4 = valor vazio no registro

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_07_limpar_converter_vazao.py
"""
import re
from datetime import datetime

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
INI, FIM = "1980-01-01", "2023-12-31"
REMOVER = {"ICE", "EQUIP", "UNAVAIL", "BACKWATER"}
MARCAR = "ESTIMATED"
CFS_KM2_PARA_MM_DIA = 0.0283168466 * 86400 / 1e6 * 1000   # = 2,446576
LIMIAR_NEGATIVOS = 0.01    # estação marcada p/ revisão se > 1% dos dias com valor forem negativos
# ---------------------------------------------------------------------------

linhas_log = []
DIR_Q = config.BRUTOS_NWIS / "vazao_diaria"


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def flags(s):
    if not isinstance(s, str) or s in ("", "None", "nan", "[]"):
        return frozenset()
    return frozenset(re.findall(r"[A-Z][A-Z_]+", s))


def series_primarias():
    """time_series_id marcados 'Primary' no catálogo cru por estado (e1_02)."""
    prim = set()
    for f in sorted((config.BRUTOS_NWIS / "catalogo_por_estado").glob("*.csv")):
        try:
            c = pd.read_csv(f, dtype=str, usecols=lambda x: x in ("time_series_id", "primary"))
        except (pd.errors.EmptyDataError, ValueError):
            continue
        if {"time_series_id", "primary"} <= set(c.columns):
            prim |= set(c.loc[c["primary"].str.lower() == "primary", "time_series_id"])
    return prim


def serie_limpa(est, cal, prim):
    """Série diária limpa de uma estação no calendário completo, com as marcas."""
    arq = DIR_Q / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', est)}.csv"
    base = pd.DataFrame(index=cal)
    base["q_estacao_cfs"] = np.nan
    base["estimado"] = 0
    base["provisorio"] = 0
    base["motivo_nan"] = 1
    info = {"estacao": est, "serie_escolhida": None, "n_series": 0, "n_neg": 0, "n_qual_removido": 0,
            "n_vazio": 0, "dias_com_valor_cru": 0}
    if not arq.exists():
        return base, info
    try:
        df = pd.read_csv(arq, dtype=str)
    except pd.errors.EmptyDataError:
        return base, info
    if df.empty:
        return base, info
    unid = set(df["unit_of_measure"].dropna().unique())
    if unid - {"ft^3/s"}:
        raise ValueError(f"{est}: unidade inesperada {unid}")
    df["data"] = pd.to_datetime(df["time"], errors="coerce").dt.normalize()
    df = df[(df["data"] >= INI) & (df["data"] <= FIM)]
    df["q"] = pd.to_numeric(df["value"], errors="coerce")
    info["n_series"] = int(df["time_series_id"].nunique())
    if info["n_series"] > 1:   # escolhe uma série
        ids = df["time_series_id"].unique()
        p = [i for i in ids if i in prim]
        escolhida = p[0] if len(p) == 1 else df.groupby("time_series_id")["q"].count().idxmax()
        info["serie_escolhida"] = escolhida + (" (Primary)" if len(p) == 1 else " (mais dias)")
        df = df[df["time_series_id"] == escolhida]
    df = df.drop_duplicates("data").set_index("data")
    fl = df["qualifier"].map(flags) if "qualifier" in df else pd.Series(frozenset(), index=df.index)
    q = df["q"].copy()
    motivo = pd.Series(0, index=df.index)
    motivo[q.isna()] = 4
    neg = q < 0
    motivo[neg] = 2
    rem = fl.map(lambda s: bool(s & REMOVER)) & ~neg & q.notna()
    motivo[rem] = 3
    q[neg | rem] = np.nan
    info.update(n_neg=int(neg.sum()), n_qual_removido=int(rem.sum()), n_vazio=int(df["q"].isna().sum()),
                dias_com_valor_cru=int(df["q"].notna().sum()))
    base.loc[df.index, "q_estacao_cfs"] = q
    base.loc[df.index, "motivo_nan"] = motivo
    base.loc[df.index, "estimado"] = fl.map(lambda s: int(MARCAR in s)).values
    if "approval_status" in df:
        base.loc[df.index, "provisorio"] = (df["approval_status"].astype(str) != "Approved").astype(int).values
    return base, info


def main():
    msg(f"e1_07_limpar_converter_vazao.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    msg(f"Regras: remover {sorted(REMOVER)}; marcar {MARCAR}; negativos → NaN; "
        f"razão de áreas; fator {CFS_KM2_PARA_MM_DIA:.6f} (ft³/s·km⁻² → mm/dia)")
    E1 = config.INTERMEDIARIOS / "e1_vazao"
    lista = pd.read_csv(E1 / "e1_04_lista_vazao.csv", dtype={"Gauge-ID": str, "estacao": str})
    cat = pd.read_csv(E1 / "e1_02_catalogo_estacoes_vazao.csv", dtype={"monitoring_location_id": str})
    area_est = cat.set_index("monitoring_location_id")["area_km2"]
    atr = pd.read_csv(config.IWAND_CSV / "attributes" / "Basin_Attributes.csv", dtype={"Gauge-ID": str})
    area_iw = atr.set_index("Gauge-ID")["WSHDBDSqKM"]
    no3 = pd.read_csv(config.IWAND_CSV / "in_situ_data" / "WQP_US_NO3.csv",
                      usecols=["Gauge-ID", "Date"], dtype={"Gauge-ID": str})
    no3["Date"] = pd.to_datetime(no3["Date"]).dt.normalize()
    datas_no3 = {g: d.values for g, d in no3.groupby("Gauge-ID")["Date"]}
    cal = pd.date_range(INI, FIM, freq="D", name="data")
    prim = series_primarias()
    msg(f"Postos: {len(lista)} | estações: {lista['estacao'].nunique()} | séries 'Primary' no catálogo: {len(prim)}")

    # ---------------- série limpa por estação (uma vez cada) ----------------
    cache, infos = {}, []
    for i, est in enumerate(sorted(lista["estacao"].unique()), 1):
        s, info = serie_limpa(est, cal, prim)
        cache[est] = s
        infos.append(info)
        if i % 50 == 0:
            print(f"\r  estações processadas: {i}", end="", flush=True)
    print()
    I = pd.DataFrame(infos).set_index("estacao")

    # ---------------- por posto: conversão ----------------
    partes, res = [], []
    for _, r in lista.iterrows():
        g, est = r["Gauge-ID"], r["estacao"]
        a_e = area_est.get(est, np.nan)
        a_i = area_iw.get(g, np.nan)
        s = cache[est].copy()
        if not np.isfinite(a_e) or a_e <= 0:   # sem área do USGS: usa a do IWAND (registrado)
            a_e_usada, fonte_area = a_i, "IWAND (estação sem área no USGS)"
        else:
            a_e_usada, fonte_area = a_e, "USGS"
        s["q_mm_dia"] = s["q_estacao_cfs"] * CFS_KM2_PARA_MM_DIA / a_e_usada
        s["q_posto_cfs"] = s["q_estacao_cfs"] * a_i / a_e_usada
        s.insert(0, "Gauge-ID", g)
        partes.append(s.reset_index())
        valido = s["q_mm_dia"].notna()
        dn = datas_no3.get(g, np.array([], dtype="datetime64[ns]"))
        dias_ok = s.index[valido].values
        dias_med = s.index[valido & (s["estimado"] == 0)].values
        inf = I.loc[est]
        n_val_cru = max(int(inf["dias_com_valor_cru"]), 1)
        res.append({
            "Gauge-ID": g, "estacao": est, "fonte": r["fonte"],
            "area_iwand_km2": a_i, "area_estacao_km2": a_e, "area_usada": fonte_area,
            "razao_areas": a_i / a_e_usada if a_e_usada else np.nan,
            "dias_com_vazao": int(valido.sum()), "frac_calendario": round(valido.mean(), 4),
            "dias_estimados": int((valido & (s["estimado"] == 1)).sum()),
            "dias_negativos_removidos": int(inf["n_neg"]),
            "dias_qualificador_removido": int(inf["n_qual_removido"]),
            "marcar_revisao_negativos": bool(inf["n_neg"] / n_val_cru > LIMIAR_NEGATIVOS),
            "serie_escolhida": inf["serie_escolhida"],
            "no3_total": len(dn),
            "no3_com_vazao_mesmo_dia": int(np.isin(dn, dias_ok).sum()),
            "no3_com_vazao_medida_mesmo_dia": int(np.isin(dn, dias_med).sum()),
        })
    V = pd.concat(partes, ignore_index=True)
    V = V[["Gauge-ID", "data", "q_mm_dia", "q_posto_cfs", "q_estacao_cfs",
           "estimado", "provisorio", "motivo_nan"]]
    for c in ("estimado", "provisorio", "motivo_nan"):
        V[c] = V[c].astype("int8")
    R = pd.DataFrame(res)

    # ---------------- resumo ----------------
    msg(f"\nTabela longa: {len(V):,} linhas ({len(lista)} postos × {len(cal)} dias)".replace(",", "."))
    msg("  motivo dos dias sem vazão (todos os postos): " + ", ".join(
        f"{ {0: 'com vazão', 1: 'sem registro', 2: 'negativo', 3: 'qualificador removido', 4: 'valor vazio'}[k]}={v:,}"
        .replace(",", ".") for k, v in V["motivo_nan"].value_counts().sort_index().items()))
    msg(f"  dias com vazão marcados como estimados: {int(((V['motivo_nan'] == 0) & (V['estimado'] == 1)).sum()):,}"
        .replace(",", "."))
    qm = V["q_mm_dia"]
    msg(f"  lâmina (mm/dia) nos dias com vazão: p1 {qm.quantile(.01):.3f}, mediana {qm.median():.3f}, "
        f"p99 {qm.quantile(.99):.2f}, máx {qm.max():.1f}")
    msg(f"  razão de áreas (A_IWAND / A_estação): mín {R['razao_areas'].min():.3f}, "
        f"mediana {R['razao_areas'].median():.4f}, máx {R['razao_areas'].max():.3f}")
    msg(f"  postos com área da estação ausente no USGS (usou a do IWAND): "
        f"{int((R['area_usada'] != 'USGS').sum())}")
    msg(f"  estações com duas séries resolvidas: " + "; ".join(
        f"{e}: {v}" for e, v in I["serie_escolhida"].dropna().items()))
    msg(f"  postos marcados p/ revisão por negativos (> {LIMIAR_NEGATIVOS:.0%} dos dias): "
        f"{int(R['marcar_revisao_negativos'].sum())}")
    msg("\nPOSTOS POR Nº DE AMOSTRAS DE NITRATO COM VAZÃO NO MESMO DIA")
    for lim in (1, 50, 100, 200):
        msg(f"  ≥ {lim:>3}: {int((R['no3_com_vazao_mesmo_dia'] >= lim).sum()):>4} postos "
            f"| só dias medidos (sem ESTIMATED): {int((R['no3_com_vazao_medida_mesmo_dia'] >= lim).sum()):>4}")
    msg(f"  sem nenhum dia com vazão: {int((R['dias_com_vazao'] == 0).sum())} postos")

    E1.mkdir(parents=True, exist_ok=True)
    V.to_parquet(E1 / "e1_07_vazao_diaria.parquet", index=False)
    R.to_csv(E1 / "e1_07_resumo_por_posto.csv", index=False)
    msg(f"\nVazão: {E1 / 'e1_07_vazao_diaria.parquet'}")
    msg(f"Resumo: {E1 / 'e1_07_resumo_por_posto.csv'}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_07_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
