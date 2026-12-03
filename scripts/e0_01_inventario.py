"""
e0_01_inventario.py — Etapa E0 (inventário e ambiente), passo 1.

O QUE FAZ
  Lê (somente leitura) o IWAND-Nitrogen-CSV extraído e verifica:
    1. se os mesmos postos (Gauge-ID) aparecem em todas as fontes:
       resumo de nitrato, nitrato, atributos, clima, N e limites de bacia;
    2. clima: colunas, calendário diário completo, datas repetidas, faltantes (NaN);
    3. forçantes de N: colunas, anos, faltantes;
    4. nitrato: duplicatas (posto, data), valores negativos/zero/faltantes,
       e se o nº de registros por posto bate com o arquivo-resumo;
    5. atributos: IDs duplicados, COMID compartilhado, Group, agência (prefixo do ID).
  NÃO corrige nada. Só conta e registra. As correções vêm nas etapas E1–E5.

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/   (não é alterado)
SAÍDA    dados/01_intermediarios/e0_inventario/inventario_postos.csv
         dados/01_intermediarios/e0_inventario/clima_faltantes_por_variavel.csv
         docs/logs/e0_01_inventario_<data-hora>.txt

COMO RODAR (Anaconda Prompt)
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e0_01_inventario.py
  Leva alguns minutos (lê os 1.877 arquivos de clima). Precisa de pandas.
"""
import sqlite3
import sys
from datetime import datetime

import pandas as pd

import config

# ---------------------------------------------------------------------------
# O QUE SE ESPERA (vem dos fatos já verificados; o script confere)
# ---------------------------------------------------------------------------
DATA_INI, DATA_FIM = "1980-01-01", "2023-12-31"
COLS_CLIMA = ["Date", "APCP", "DLWRF", "DSWRF", "PRES", "TMP", "CONVfrac",
              "UGRD", "VGRD", "SPFH", "PEVAP", "CAPE"]
COLS_N = ["Date", "DEP_N", "FERTAG_N", "FERTDEV_N", "FIX_N", "HUMAN_N",
          "LVST_N", "UPTAKE_N", "SURPLUS_N"]
COL_NO3 = "Nitrate(mg-N/l)"
# ---------------------------------------------------------------------------

CSV = config.IWAND_CSV
SAIDA = config.INTERMEDIARIOS / "e0_inventario"
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def ids_dos_arquivos(pasta, prefixo):
    arqs = sorted(pasta.glob(f"{prefixo}*.csv"))
    return {a.stem[len(prefixo):]: a for a in arqs}


def comparar(nome, conj, ref, nome_ref="resumo de nitrato"):
    falta = ref - conj
    sobra = conj - ref
    status = "OK" if not falta and not sobra else "DIFERENTE"
    msg(f"  {nome:<26} {len(conj):>5} postos | faltam vs {nome_ref}: {len(falta):>4} "
        f"| a mais: {len(sobra):>4}  [{status}]")
    for rotulo, s in (("faltam", falta), ("a mais", sobra)):
        if s:
            msg(f"      ex. {rotulo}: {sorted(s)[:5]}")


def main():
    msg(f"e0_01_inventario.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    msg(f"Python {sys.version.split()[0]} | pandas {pd.__version__}")
    msg(f"Pasta lida: {CSV}")
    if not CSV.exists():
        msg("ERRO: pasta do IWAND-Nitrogen-CSV não encontrada. Rode antes e0_00.")
        sys.exit(1)
    SAIDA.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. leitura das tabelas ----------------
    resumo = pd.read_csv(CSV / "in_situ_data" / "WQP_US_NO3_Summary.csv", dtype={"Gauge-ID": str})
    no3 = pd.read_csv(CSV / "in_situ_data" / "WQP_US_NO3.csv", dtype={"Gauge-ID": str})
    atr = pd.read_csv(CSV / "attributes" / "Basin_Attributes.csv", dtype={"Gauge-ID": str})
    clima_arqs = ids_dos_arquivos(CSV / "climate_forcings", "Climate_")
    n_arqs = ids_dos_arquivos(CSV / "nitrogen_forcings", "Nitrogen_")

    # ---------------- 2. mesmos postos em todas as fontes? ----------------
    msg("\n[1] POSTOS EM CADA FONTE")
    ref = set(resumo["Gauge-ID"])
    msg(f"  resumo de nitrato: {len(resumo)} linhas, {len(ref)} Gauge-ID únicos")
    comparar("nitrato (registros)", set(no3["Gauge-ID"]), ref)
    comparar("atributos", set(atr["Gauge-ID"]), ref)
    comparar("arquivos de clima", set(clima_arqs), ref)
    comparar("arquivos de N", set(n_arqs), ref)

    gpkgs = list((CSV / "watershed_boundary").glob("*.gpkg"))
    for g in gpkgs:
        con = sqlite3.connect(g)
        camadas = [r[0] for r in con.execute(
            "SELECT table_name FROM gpkg_contents WHERE data_type='features'")]
        for cam in camadas:
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{cam}")')]
            n = con.execute(f'SELECT COUNT(*) FROM "{cam}"').fetchone()[0]
            msg(f"  limites ({g.name}, camada '{cam}'): {n} polígonos; colunas: {cols}")
            col_id = next((c for c in cols if "gauge" in c.lower() or c.lower() in ("id", "site_id")), None)
            if col_id:
                ids_g = {str(r[0]) for r in con.execute(f'SELECT "{col_id}" FROM "{cam}"')}
                comparar(f"limites ({col_id})", ids_g, ref)
            else:
                msg("  AVISO: não achei coluna de ID no gpkg; conferir à mão.")
        con.close()

    # ---------------- 3. clima ----------------
    msg("\n[2] CLIMA (lendo todos os arquivos...)")
    cal = pd.date_range(DATA_INI, DATA_FIM, freq="D")
    msg(f"  calendário esperado: {DATA_INI} a {DATA_FIM} = {len(cal)} dias")
    lin_clima, nan_tot = [], pd.Series(0, index=COLS_CLIMA[1:], dtype="int64")
    for i, (gid, arq) in enumerate(clima_arqs.items(), 1):
        df = pd.read_csv(arq)
        datas = pd.to_datetime(df["Date"], errors="coerce")
        nans = df.reindex(columns=COLS_CLIMA[1:]).isna().sum()
        nan_tot += nans
        lin_clima.append({
            "Gauge-ID": gid,
            "clima_colunas_ok": list(df.columns) == COLS_CLIMA,
            "clima_n_dias": len(df),
            "clima_ini": datas.min(), "clima_fim": datas.max(),
            "clima_datas_repetidas": int(datas.duplicated().sum()),
            "clima_dias_faltando": int(len(cal.difference(datas.dropna()))),
            "clima_nan_total": int(nans.sum()),
        })
        if i % 100 == 0 or i == len(clima_arqs):
            print(f"\r  lidos {i}/{len(clima_arqs)}", end="", flush=True)
    print()
    tc = pd.DataFrame(lin_clima)
    if len(tc):
        msg(f"  colunas diferentes do esperado: {int((~tc['clima_colunas_ok']).sum())} arquivos")
        msg(f"  nº de dias por arquivo: mín {tc['clima_n_dias'].min()}, máx {tc['clima_n_dias'].max()}")
        msg(f"  arquivos com dias faltando no calendário: {int((tc['clima_dias_faltando'] > 0).sum())}")
        msg(f"  arquivos com datas repetidas: {int((tc['clima_datas_repetidas'] > 0).sum())}")
        msg(f"  arquivos com algum NaN: {int((tc['clima_nan_total'] > 0).sum())}")
        msg("  NaN somados por variável: " + ", ".join(f"{k}={v}" for k, v in nan_tot.items()))
    nan_tot.rename("n_nan_todas_bacias").to_csv(SAIDA / "clima_faltantes_por_variavel.csv")

    # ---------------- 4. forçantes de N ----------------
    msg("\n[3] FORÇANTES DE N")
    lin_n = []
    for gid, arq in n_arqs.items():
        df = pd.read_csv(arq)
        anos = pd.to_datetime(df["Date"], errors="coerce").dt.year
        lin_n.append({
            "Gauge-ID": gid,
            "n_colunas_ok": list(df.columns) == COLS_N,
            "n_anos": len(df), "n_ano_ini": anos.min(), "n_ano_fim": anos.max(),
            "n_nan_total": int(df.reindex(columns=COLS_N[1:]).isna().sum().sum()),
            "n_negativos": int((df.reindex(columns=COLS_N[1:]) < 0).sum().sum()),
        })
    tn = pd.DataFrame(lin_n)
    if len(tn):
        msg(f"  colunas diferentes do esperado: {int((~tn['n_colunas_ok']).sum())} arquivos")
        msg(f"  nº de anos: mín {tn['n_anos'].min()}, máx {tn['n_anos'].max()}; "
            f"anos {tn['n_ano_ini'].min()}–{tn['n_ano_fim'].max()}")
        msg(f"  arquivos com NaN: {int((tn['n_nan_total'] > 0).sum())}; "
            f"com valor negativo: {int((tn['n_negativos'] > 0).sum())}")
        msg("  (valores negativos podem ser legítimos em SURPLUS_N; checar na E3)")

    # ---------------- 5. nitrato ----------------
    msg("\n[4] NITRATO")
    no3["Date"] = pd.to_datetime(no3["Date"], errors="coerce")
    v = no3[COL_NO3]
    msg(f"  registros: {len(no3)} | postos: {no3['Gauge-ID'].nunique()}")
    msg(f"  datas: {no3['Date'].min():%Y-%m-%d} a {no3['Date'].max():%Y-%m-%d}; datas ilegíveis: {int(no3['Date'].isna().sum())}")
    msg(f"  duplicatas (mesmo posto e mesma data): {int(no3.duplicated(['Gauge-ID', 'Date']).sum())}")
    msg(f"  NaN: {int(v.isna().sum())} | negativos: {int((v < 0).sum())} | zeros: {int((v == 0).sum())}")
    msg(f"  percentis (mg-N/L): 1%={v.quantile(.01):.4f}, 50%={v.median():.4f}, "
        f"99%={v.quantile(.99):.3f}, máx={v.max():.3f}")
    cont = no3.groupby("Gauge-ID").size().rename("no3_n_registros")
    comp = resumo.set_index("Gauge-ID")["Records"].to_frame().join(cont)
    difer = comp[comp["Records"] != comp["no3_n_registros"]]
    msg(f"  postos em que nº de registros ≠ coluna Records do resumo: {len(difer)}")

    # ---------------- 6. atributos ----------------
    msg("\n[5] ATRIBUTOS")
    msg(f"  dimensão: {atr.shape[0]} linhas × {atr.shape[1]} colunas")
    msg(f"  Gauge-ID duplicados: {int(atr['Gauge-ID'].duplicated().sum())}")
    ncom = atr.groupby("COMID")["Gauge-ID"].transform("size")
    msg(f"  postos que dividem o COMID com outro posto: {int((ncom > 1).sum())} "
        f"({100 * (ncom > 1).mean():.1f}%) em {int(atr.loc[ncom > 1, 'COMID'].nunique())} COMIDs")
    msg("  Group (método de delimitação): " + ", ".join(
        f"{k}={v}" for k, v in atr["Group"].value_counts().sort_index().items()))
    agencia = atr["Gauge-ID"].str.split("-", n=1).str[0]
    msg("  agências (prefixo do Gauge-ID), 10 maiores: " + ", ".join(
        f"{k}={v}" for k, v in agencia.value_counts().head(10).items()))
    msg(f"  nº de agências diferentes: {agencia.nunique()}")
    faltas = atr.isna().sum()
    faltas = faltas[faltas > 0].sort_values(ascending=False)
    msg(f"  colunas com algum faltante: {len(faltas)}")
    for c, n in faltas.items():
        msg(f"      {c:<24} {n:>5} faltantes")
    for c in ("WSHDBDSqKM", "AreaSqKM"):
        msg(f"  {c}: mín {atr[c].min():.3f}, mediana {atr[c].median():.1f}, máx {atr[c].max():.1f} km²")
    msg("  ATENÇÃO: WSHDBDSqKM = área da bacia; AreaSqKM = só a área incremental do trecho NHDPlus.")

    # ---------------- 7. tabela por posto ----------------
    tab = (atr[["Gauge-ID", "Name", "State", "COMID", "Group", "WSHDBDSqKM"]]
           .assign(agencia=agencia, comid_compartilhado=(ncom > 1).values)
           .merge(resumo[["Gauge-ID", "Records", "Start", "End"]], on="Gauge-ID", how="outer")
           .merge(cont.reset_index(), on="Gauge-ID", how="left")
           .merge(tc, on="Gauge-ID", how="left") if len(tc) else atr)
    if len(tn):
        tab = tab.merge(tn, on="Gauge-ID", how="left")
    arq_tab = SAIDA / "inventario_postos.csv"
    tab.to_csv(arq_tab, index=False)
    msg(f"\nTabela por posto: {arq_tab} ({len(tab)} linhas)")

    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e0_01_inventario_{datetime.now():%Y%m%d_%H%M%S}.txt"
    msg(f"log gravado em: {arq_log}")
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")


if __name__ == "__main__":
    main()
