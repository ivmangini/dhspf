#!/usr/bin/env python3
"""
e7_01_verificar_postos_gagesii_mhpi.py

Verifica se os postos USGS usados na E1 (série de vazão) estão:
  (a) na lista oficial do GAGES-II (Falcone 2011);
  (b) na pasta dHBV_streamflow_simulation_gages do produto δHBV2.0 (Song et al. 2025).
Compara áreas de drenagem (GAGES-II vs IWAND WSHDBDSqKM).

Saída: CSV novo (não sobrescreve nada) + resumo no terminal.

Dependências: pandas, requests, zarr (<3), s3fs  (ambiente dhspf-dados)
Rede: necessária para GAGES-II (USGS) e, se não houver cópia local
       do Zarr, para S3 público do MHPI (sem credencial).

Autor: Ivan / Claude (assistência)
Data:  2026-11-23
"""

import os
import sys
import io
import zipfile
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import requests

# ══════════════════════════════════════════════════════════════
# CONFIGURAÇÃO  (ajustar caminhos se necessário)
# ══════════════════════════════════════════════════════════════
DIR_BRUTOS = Path(r"C:\Users\Ivan\Desktop\HSPF\dados\00_brutos")
DIR_INTER  = Path(r"C:\Users\Ivan\Desktop\HSPF\dados\01_intermediarios")
DIR_SAIDA  = DIR_INTER / "e7_verificacao_mhpi"

ARQUIVO_LISTA = DIR_INTER / "e6_selecao" / "e6_02_lista_final.csv"

# GAGES-II  — Falcone 2011, DOI 10.3133/70046617
URL_GAGESII_ZIP = (
    "https://water.usgs.gov/GIS/dsdl/basinchar_and_report_sept_2011.zip"
)
DIR_GAGESII_CACHE = DIR_BRUTOS / "gagesii"

# Produto MHPI δHBV2.0  — Song et al. 2025, Zenodo 10.5281/zenodo.13774373
# O dataset de postos é um store Zarr (não CSVs individuais).
# Acesso: via zarr + s3fs (remoto) ou zarr local (se baixado).
# Bucket e prefixo obtidos do Readme.docx (v7) em 2026-11-23
S3_ZARR_PATH = "s3://psu-diff-water-models/dhbv2.0_40yr_dataset/1980-2020_daily_streamflow_gages"
# Cópia local (opcional, ~780 MB) — se existir, usa local em vez de S3
DIR_MHPI_LOCAL = DIR_BRUTOS / "mhpi_dhbv" / "1980-2020_daily_streamflow_gages"


# ══════════════════════════════════════════════════════════════
# FUNÇÕES
# ══════════════════════════════════════════════════════════════

def extrair_id_numerico(estacao: str) -> str:
    """Remove prefixo 'USGS-' e retorna o ID numérico como string."""
    return estacao.replace("USGS-", "").strip()


def baixar_gagesii(dir_cache: Path) -> pd.DataFrame:
    """
    Baixa o zip do GAGES-II (53,9 MB) e extrai o arquivo BasinID.
    Retorna DataFrame com pelo menos as colunas STAID e DRAIN_SQKM.

    O zip é baixado uma única vez e armazenado em dir_cache.
    """
    dir_cache.mkdir(parents=True, exist_ok=True)
    zip_path = dir_cache / "basinchar_and_report_sept_2011.zip"

    # ── Baixar se não está em cache ──
    if not zip_path.exists():
        print(f"  Baixando GAGES-II de {URL_GAGESII_ZIP} ...")
        resp = requests.get(URL_GAGESII_ZIP, stream=True, timeout=300)
        resp.raise_for_status()
        total = 0
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65_536):
                f.write(chunk)
                total += len(chunk)
        print(f"  Salvo: {zip_path}  ({total / 1e6:.1f} MB)")
    else:
        print(f"  Usando cache: {zip_path}")

    # ── Extrair BasinID ──
    # Estrutura real do zip:
    #   gagesII_sept30_2011_conterm.xlsx  (Excel com múltiplas abas, incl. "BasinID")
    #   spreadsheets-in-csv-format.zip    (zip interno com CSVs individuais)
    #   gagesII_sept30_2011_AKHIPR.xlsx   (AK, HI, PR)
    #   gagesII_sept30_2011_report.docx
    #   gagesII_sept30_2011_var_desc.xlsx
    #   readme-sept30-2011.txt

    df = None

    with zipfile.ZipFile(zip_path) as zf:
        nomes = zf.namelist()

        # Estratégia 1: ler a aba "BasinID" do Excel conterm
        xlsx_conterm = [
            n for n in nomes
            if "conterm" in n.lower() and n.endswith(".xlsx")
        ]
        if xlsx_conterm:
            arquivo = xlsx_conterm[0]
            print(f"  Lendo aba 'BasinID' de: {arquivo}")
            with zf.open(arquivo) as f:
                conteudo = f.read()
            try:
                df = pd.read_excel(
                    io.BytesIO(conteudo),
                    sheet_name="BasinID",
                    dtype={"STAID": str},
                )
                print(f"  Aba 'BasinID' lida com sucesso")
            except Exception as e1:
                print(f"  Aba 'BasinID' não encontrada: {e1}")
                # Listar abas disponíveis
                try:
                    xls = pd.ExcelFile(io.BytesIO(conteudo))
                    print(f"  Abas disponíveis: {xls.sheet_names}")
                    # Tentar primeira aba que contenha 'basin'
                    for sn in xls.sheet_names:
                        if "basin" in sn.lower():
                            df = pd.read_excel(
                                io.BytesIO(conteudo),
                                sheet_name=sn,
                                dtype={"STAID": str},
                            )
                            print(f"  Usando aba: {sn}")
                            break
                except Exception:
                    pass

        # Estratégia 2: extrair o zip interno com CSVs
        if df is None:
            csv_zips = [n for n in nomes if n.endswith(".zip")]
            for inner_zip_name in csv_zips:
                print(f"  Tentando zip interno: {inner_zip_name}")
                with zf.open(inner_zip_name) as inner_f:
                    inner_bytes = io.BytesIO(inner_f.read())
                with zipfile.ZipFile(inner_bytes) as zf2:
                    inner_nomes = zf2.namelist()
                    candidatos = [
                        n for n in inner_nomes
                        if "basinid" in n.lower()
                        and not n.endswith("/")
                        and (n.endswith(".csv") or n.endswith(".txt"))
                    ]
                    if candidatos:
                        csv_file = candidatos[0]
                        print(f"  Extraindo CSV: {csv_file}")
                        with zf2.open(csv_file) as cf:
                            csv_bytes = cf.read()
                        amostra = csv_bytes[:2000].decode("utf-8", errors="replace")
                        sep = "\t" if "\t" in amostra else ","
                        df = pd.read_csv(
                            io.BytesIO(csv_bytes), sep=sep, dtype={"STAID": str}
                        )
                        break

        if df is None:
            print("  Arquivos no zip:")
            for n in sorted(nomes):
                print(f"    {n}")
            raise FileNotFoundError(
                "Não foi possível extrair BasinID do GAGES-II."
            )

    # ── Normalizar STAID ──
    if "STAID" not in df.columns:
        # Tentar variantes
        for col in df.columns:
            if col.upper() in ("STAID", "GAGE_ID", "SITE_NO", "STATION_ID"):
                df.rename(columns={col: "STAID"}, inplace=True)
                break

    if "STAID" not in df.columns:
        raise KeyError(
            f"Coluna STAID não encontrada. Colunas: {list(df.columns)}"
        )

    # Manter como string, sem strip de zeros (IDs podem ter 8-15 dígitos)
    df["STAID"] = df["STAID"].astype(str).str.strip()

    # ── Localizar coluna de área ──
    col_area = None
    for c in ["DRAIN_SQKM", "drain_sqkm", "DRAIN_AREA_VA", "AREA_SQKM"]:
        if c in df.columns:
            col_area = c
            break

    if col_area and col_area != "DRAIN_SQKM":
        df.rename(columns={col_area: "DRAIN_SQKM"}, inplace=True)

    print(f"  GAGES-II carregado: {len(df)} postos")
    if "DRAIN_SQKM" in df.columns:
        print(f"  Coluna de área de drenagem: {col_area or 'DRAIN_SQKM'}")
    else:
        print(f"  AVISO: coluna de área não encontrada — colunas: {list(df.columns)}")

    return df


def carregar_mhpi_zarr() -> tuple[set[str], dict[str, float]]:
    """
    Lê a lista de postos (GAGEID) e áreas de drenagem do store Zarr
    do produto δHBV2.0 (Song et al. 2025).

    Prioridade:
      1. Cópia local em DIR_MHPI_LOCAL (se existir)
      2. Acesso remoto via S3 (requer zarr<3 e s3fs)

    Retorna:
      gauge_ids  — set de IDs numéricos (strings)
      area_mhpi  — dict {id_numerico: area_km2}
    """
    import zarr

    root = None

    # ── Tentar local primeiro ──
    if DIR_MHPI_LOCAL.exists():
        print(f"  Usando cópia local: {DIR_MHPI_LOCAL}")
        root = zarr.open_group(str(DIR_MHPI_LOCAL), mode="r")
    else:
        # ── Acesso remoto via S3 ──
        print(f"  Acessando S3 remoto: {S3_ZARR_PATH}")
        try:
            root = zarr.open_group(
                S3_ZARR_PATH,
                mode="r",
                storage_options={"anon": True},
            )
        except Exception as e:
            raise RuntimeError(
                f"Falha ao abrir Zarr remoto ({S3_ZARR_PATH}).\n"
                f"  Erro: {e}\n"
                f"  Verifique se 'zarr<3' e 's3fs' estão instalados:\n"
                f"    pip install 'zarr<3' s3fs\n"
                f"  Ou baixe localmente (~780 MB) para:\n"
                f"    {DIR_MHPI_LOCAL}\n"
                f"  Usando:\n"
                f"    import s3fs, os\n"
                f"    fs = s3fs.S3FileSystem(anon=True)\n"
                f"    os.makedirs(r'{DIR_MHPI_LOCAL}', exist_ok=True)\n"
                f"    fs.get('{S3_ZARR_PATH}', r'{DIR_MHPI_LOCAL}', recursive=True)"
            ) from e

    # ── Ler array GAGEID ──
    raw_ids = root["GAGEID"][:]
    # Pode ser array de bytes ou strings
    gauge_list = []
    for gid in raw_ids:
        if isinstance(gid, bytes):
            gid = gid.decode("utf-8")
        gauge_list.append(str(gid).strip())

    gauge_ids = set(gauge_list)
    print(f"  GAGEID carregado: {len(gauge_ids)} postos")

    # Amostra
    amostra = sorted(gauge_list)[:5]
    print(f"  Amostra: {amostra}")

    # ── Ler áreas de drenagem (attrs) ──
    area_mhpi: dict[str, float] = {}
    try:
        areas_raw = root.attrs["DrainageArea_km2"]
        if hasattr(areas_raw, "__len__") and len(areas_raw) == len(gauge_list):
            for gid, area in zip(gauge_list, areas_raw):
                try:
                    area_mhpi[gid] = float(area)
                except (ValueError, TypeError):
                    pass
            print(f"  Áreas de drenagem MHPI carregadas: {len(area_mhpi)} valores")
        else:
            print(f"  AVISO: DrainageArea_km2 tem {len(areas_raw)} valores, "
                  f"mas GAGEID tem {len(gauge_list)}. Áreas não carregadas.")
    except KeyError:
        print("  AVISO: atributo 'DrainageArea_km2' não encontrado no Zarr.")
    except Exception as e:
        print(f"  AVISO: erro ao ler DrainageArea_km2: {e}")

    return gauge_ids, area_mhpi


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    hoje = date.today().isoformat()

    # 0. Diretório de saída
    DIR_SAIDA.mkdir(parents=True, exist_ok=True)

    # ── 1. Ler lista final ──
    print(f"\n{'─'*60}")
    print("1. Lendo lista final de bacias")
    print(f"{'─'*60}")
    if not ARQUIVO_LISTA.exists():
        sys.exit(f"ERRO: arquivo não encontrado: {ARQUIVO_LISTA}")

    df_lista = pd.read_csv(ARQUIVO_LISTA, dtype={"estacao": str, "Gauge-ID": str})
    print(f"  {len(df_lista)} bacias")

    df_lista["posto_numerico"] = df_lista["estacao"].apply(extrair_id_numerico)
    postos_unicos = sorted(df_lista["posto_numerico"].unique())
    print(f"  {len(postos_unicos)} postos USGS únicos")

    # ── 2. GAGES-II ──
    print(f"\n{'─'*60}")
    print("2. GAGES-II (Falcone 2011)")
    print(f"{'─'*60}")
    gagesii_ok = False
    gagesii_staids: set = set()
    area_gagesii: dict = {}
    try:
        df_gagesii = baixar_gagesii(DIR_GAGESII_CACHE)
        gagesii_staids = set(df_gagesii["STAID"].values)

        if "DRAIN_SQKM" in df_gagesii.columns:
            # Converter para float, ignorando erros
            df_gagesii["DRAIN_SQKM"] = pd.to_numeric(
                df_gagesii["DRAIN_SQKM"], errors="coerce"
            )
            area_gagesii = dict(
                zip(df_gagesii["STAID"], df_gagesii["DRAIN_SQKM"])
            )

        gagesii_ok = True
    except Exception as e:
        print(f"  FALHA: {e}")
        print("  → Coluna no_GAGESII será preenchida com 'erro'")

    # ── 3. Produto MHPI ──
    print(f"\n{'─'*60}")
    print("3. Produto MHPI δHBV2.0 (Song et al. 2025)")
    print(f"{'─'*60}")
    mhpi_ok = False
    mhpi_gauges: set = set()
    area_mhpi: dict = {}
    try:
        mhpi_gauges, area_mhpi = carregar_mhpi_zarr()
        if len(mhpi_gauges) > 0:
            mhpi_ok = True
        else:
            print("  AVISO: nenhum posto encontrado no Zarr.")
    except Exception as e:
        print(f"  FALHA: {e}")
        print("  → Coluna no_produto_MHPI será 'não verificado'")

    # ── 4. Montar CSV de saída ──
    print(f"\n{'─'*60}")
    print("4. Montando CSV de saída")
    print(f"{'─'*60}")

    linhas = []
    for _, row in df_lista.iterrows():
        gauge_id = row["Gauge-ID"]
        tipo_raw = row["tipo"]
        tipo = "E1a" if "E1a" in tipo_raw else "E1b"
        posto_usgs = row["estacao"]
        posto_num = row["posto_numerico"]
        area_iwand = row["WSHDBDSqKM"]

        # Checar GAGES-II
        if gagesii_ok:
            no_gagesii = "s" if posto_num in gagesii_staids else "n"
        else:
            no_gagesii = "erro"

        # Área GAGES-II
        area_gii = area_gagesii.get(posto_num, None)
        area_gii_str = f"{area_gii:.4f}" if area_gii is not None and not pd.isna(area_gii) else ""

        # Razão de áreas
        razao_str = ""
        if (
            area_gii is not None
            and not pd.isna(area_gii)
            and area_iwand
            and float(area_iwand) > 0
        ):
            try:
                razao = float(area_gii) / float(area_iwand)
                razao_str = f"{razao:.4f}"
            except (ValueError, ZeroDivisionError):
                pass

        # Checar MHPI
        if mhpi_ok:
            no_mhpi = "s" if posto_num in mhpi_gauges else "n"
        else:
            no_mhpi = "não verificado"

        # Área MHPI (do atributo DrainageArea_km2 do Zarr)
        area_mhpi_val = area_mhpi.get(posto_num, None)
        area_mhpi_str = (
            f"{area_mhpi_val:.4f}"
            if area_mhpi_val is not None and not np.isnan(area_mhpi_val)
            else ""
        )

        linhas.append({
            "Gauge-ID": gauge_id,
            "tipo": tipo,
            "posto_USGS_E1": posto_usgs,
            "no_GAGESII": no_gagesii,
            "no_produto_MHPI": no_mhpi,
            "area_GAGESII_km2": area_gii_str,
            "area_MHPI_km2": area_mhpi_str,
            "area_IWAND_km2": area_iwand,
            "razao_area": razao_str,
        })

    df_out = pd.DataFrame(linhas)
    saida_csv = DIR_SAIDA / f"e7_01_verificacao_postos_{hoje.replace('-','')}.csv"
    df_out.to_csv(saida_csv, index=False)
    print(f"  Salvo: {saida_csv}")
    print(f"  {len(df_out)} linhas")

    # ── 5. Resumo ──
    print(f"\n{'═'*60}")
    print("RESUMO DA VERIFICAÇÃO")
    print(f"{'═'*60}")
    print(f"Data: {hoje}")
    print(f"Total de bacias: {len(df_out)}")
    print(f"Postos USGS únicos: {len(postos_unicos)}")

    for tipo in ["E1a", "E1b"]:
        sub = df_out[df_out["tipo"] == tipo]
        n = len(sub)

        if gagesii_ok:
            n_gii = int((sub["no_GAGESII"] == "s").sum())
            pct_gii = f" ({100*n_gii/n:.1f}%)" if n > 0 else ""
        else:
            n_gii = "?"
            pct_gii = ""

        if mhpi_ok:
            n_mhpi = int((sub["no_produto_MHPI"] == "s").sum())
            pct_mhpi = f" ({100*n_mhpi/n:.1f}%)" if n > 0 else ""
        else:
            n_mhpi = "?"
            pct_mhpi = ""

        # Razão fora [0.9, 1.1]
        sub_razao = sub[sub["razao_area"] != ""]
        if len(sub_razao) > 0:
            razoes = sub_razao["razao_area"].astype(float)
            n_fora = int(((razoes < 0.9) | (razoes > 1.1)).sum())
        else:
            n_fora = "n/a"

        print(f"\n  {tipo}: {n} bacias")
        print(f"    No GAGES-II:               {n_gii} / {n}{pct_gii}")
        print(f"    No produto MHPI:           {n_mhpi} / {n}{pct_mhpi}")
        print(f"    Razão área fora [0.9,1.1]: {n_fora}")

    # Totais
    if gagesii_ok:
        total_gii = int((df_out["no_GAGESII"] == "s").sum())
        print(f"\n  TOTAL no GAGES-II:     {total_gii} / {len(df_out)}")
    if mhpi_ok:
        total_mhpi = int((df_out["no_produto_MHPI"] == "s").sum())
        print(f"  TOTAL no produto MHPI: {total_mhpi} / {len(df_out)}")

    # Contagem de postos únicos (desduplicar)
    postos_df = df_out.drop_duplicates(subset=["posto_USGS_E1"])
    if gagesii_ok:
        u_gii = int((postos_df["no_GAGESII"] == "s").sum())
        print(f"\n  Postos únicos no GAGES-II:     {u_gii} / {len(postos_df)}")
    if mhpi_ok:
        u_mhpi = int((postos_df["no_produto_MHPI"] == "s").sum())
        print(f"  Postos únicos no produto MHPI: {u_mhpi} / {len(postos_df)}")

    # ── 6. Fontes ──
    print(f"\n{'═'*60}")
    print("FONTES")
    print(f"{'═'*60}")
    print(f"Lista de bacias:")
    print(f"  {ARQUIVO_LISTA}")
    print(f"GAGES-II:")
    print(f"  Falcone, J.A. 2011. GAGES-II. DOI: 10.3133/70046617")
    print(f"  Download: {URL_GAGESII_ZIP}")
    print(f"  Acesso: {hoje}")
    print(f"Produto MHPI δHBV2.0:")
    print(f"  Song et al. 2025. Zenodo DOI: 10.5281/zenodo.13774373")
    print(f"  Zarr store: {S3_ZARR_PATH}")
    if DIR_MHPI_LOCAL.exists():
        print(f"  Leitura: local ({DIR_MHPI_LOCAL})")
    else:
        print(f"  Leitura: remota (S3 público, via zarr + s3fs)")
    print(f"  Acesso: {hoje}")
    print(f"IWAND-Nitrogen:")
    print(f"  Chang et al. 2026. Zenodo DOI: 10.5281/zenodo.17677638")
    print(f"CSV de saída:")
    print(f"  {saida_csv}")


if __name__ == "__main__":
    main()
