"""
e1_02_catalogo_vazao_usgs.py — Etapa E1b, passo 1 (catálogo de estações de vazão).

O QUE FAZ
  Monta o catálogo de TODAS as estações do USGS com vazão média diária
  (parâmetro 00060, estatística 00003) nos 48 estados contíguos + DC:
    1. por estado, pede os metadados das séries (período begin/end);
    2. para as estações encontradas, pede o cadastro (coordenadas, área de drenagem,
       tipo de local, HUC);
    3. junta tudo numa tabela, com a área convertida de mi² para km².
  NÃO baixa as séries de vazão (isso é a E1c).

  MODO_TESTE = True  -> só um estado pequeno (Rhode Island); mostra na tela; não grava.
  MODO_TESTE = False -> todos os estados; grava. Se cair no meio, rode de novo:
                        o que já foi baixado fica guardado e é pulado.

ENTRADA  Internet (API do USGS, via dataretrieval.waterdata).
SAÍDA    dados/00_brutos/nwis/catalogo_por_estado/<estado>.csv       (respostas cruas)
         dados/00_brutos/nwis/estacoes_por_lote/lote_*.csv           (respostas cruas)

CHAVE DA API (opcional, recomendada)
  Sem chave, o USGS limita as requisições por hora (em 2026-11-06 o limite foi atingido
  no lote 92 de 244). Com a chave gratuita (https://api.waterdata.usgs.gov/signup/),
  o pacote a lê da variável de ambiente API_USGS_PAT. A chave NÃO fica no script.
         dados/01_intermediarios/e1_vazao/e1_02_catalogo_estacoes_vazao.csv
         docs/logs/e1_02_<data-hora>.txt

UNIDADE  drainage_area do USGS está em mi² (conferido: USGS-01111500 = 91,2 mi²
         = 236,2 km²; IWAND WSHDBDSqKM = 237,2 km²).

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_02_catalogo_vazao_usgs.py
"""
import inspect
import os
import time
import warnings
from datetime import datetime

import pandas as pd

import config

# O filtro state_name funciona, mas o dataretrieval 1.4.0 avisa que será removido
# em/após 2027-06-01 (substituto: get_combined_metadata). Aviso visto no teste de
# 2026-11-06; silenciado para não repetir 49 vezes.
warnings.filterwarnings("ignore", message=".*'state_name' argument.*deprecated.*")

# ---------------------------------------------------------------------------
# OPÇÕES
# ---------------------------------------------------------------------------
MODO_TESTE = False         # teste com Rhode Island rodado e conferido em 2026-11-06
ESTADO_TESTE = "Rhode Island"
LOTE_ESTACOES = 100        # estações por requisição de cadastro
PAUSA_S = 2
TENTATIVAS = 4
MI2_PARA_KM2 = 2.589988
ESTADOS = [
    "Alabama", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware",
    "District of Columbia", "Florida", "Georgia", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
    "Wisconsin", "Wyoming",
]
COLS_ESTACAO = ["monitoring_location_id", "monitoring_location_name", "state_name",
                "site_type_code", "site_type", "hydrologic_unit_code",
                "drainage_area", "contributing_drainage_area", "geometry"]
# ---------------------------------------------------------------------------

linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def com_tentativas(func, **kw):
    for t in range(1, TENTATIVAS + 1):
        try:
            res = func(**kw)
            return res[0] if isinstance(res, tuple) else res
        except Exception as e:
            if "429" in str(e) or type(e).__name__ == "QuotaExhausted":
                msg("\n  LIMITE DE REQUISIÇÕES DA API ATINGIDO (HTTP 429).")
                msg("  O que já foi baixado está salvo. Rode o mesmo comando de novo depois de")
                msg("  ~1 hora, ou configure a chave gratuita do USGS (API_USGS_PAT) e rode já.")
                raise SystemExit(1)
            espera = PAUSA_S * 10 * t
            msg(f"    tentativa {t}/{TENTATIVAS} falhou ({type(e).__name__}: {str(e)[:150]}); "
                f"esperando {espera} s")
            time.sleep(espera)
    raise RuntimeError("API não respondeu após várias tentativas. Rode de novo mais tarde; "
                       "o que já foi baixado será pulado.")


def kw_aceitos(func, kw):
    """Mantém só os argumentos que a função aceita (a assinatura muda entre versões)."""
    params = inspect.signature(func).parameters
    return {k: v for k, v in kw.items() if k in params}


def series_do_estado(estado, waterdata):
    kw = kw_aceitos(waterdata.get_time_series_metadata, dict(
        parameter_code="00060", statistic_id="00003", state_name=estado, skip_geometry=True))
    df = com_tentativas(waterdata.get_time_series_metadata, **kw)
    return pd.DataFrame(df)


def xy(geom):
    """Extrai (lon, lat) de um ponto shapely ou de um texto 'POINT (x y)'."""
    if geom is None or (isinstance(geom, float) and pd.isna(geom)):
        return (float("nan"), float("nan"))
    if hasattr(geom, "x"):
        return (geom.x, geom.y)
    s = str(geom)
    if s.startswith("POINT"):
        x, y = s[s.find("(") + 1:s.find(")")].split()
        return (float(x), float(y))
    return (float("nan"), float("nan"))


def main():
    from dataretrieval import waterdata
    msg(f"e1_02_catalogo_vazao_usgs.py — {datetime.now():%Y-%m-%d %H:%M:%S} | MODO_TESTE={MODO_TESTE}")
    msg("Chave da API (API_USGS_PAT): " + ("CONFIGURADA" if os.environ.get("API_USGS_PAT")
                                          else "não configurada (limite menor de requisições)"))
    estados = [ESTADO_TESTE] if MODO_TESTE else ESTADOS
    dir_est = config.BRUTOS_NWIS / "catalogo_por_estado"
    dir_lote = config.BRUTOS_NWIS / "estacoes_por_lote"
    if not MODO_TESTE:
        dir_est.mkdir(parents=True, exist_ok=True)
        dir_lote.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. séries por estado ----------------
    msg(f"\n[1] Séries de vazão média diária por estado ({len(estados)} estados)")
    partes = []
    for i, est in enumerate(estados, 1):
        arq = dir_est / f"{est.replace(' ', '_')}.csv"
        if not MODO_TESTE and arq.exists():
            df = pd.read_csv(arq, dtype=str)
            msg(f"  {i:>2}/{len(estados)} {est:<22} {len(df):>5} séries (já baixado, pulado)")
        else:
            df = series_do_estado(est, waterdata)
            msg(f"  {i:>2}/{len(estados)} {est:<22} {len(df):>5} séries")
            if not MODO_TESTE:
                df.to_csv(arq, index=False)
            time.sleep(PAUSA_S)
        partes.append(df.astype(str))
    ser = pd.concat(partes, ignore_index=True)
    if "computation_period_identifier" in ser.columns:
        ser = ser[ser["computation_period_identifier"].str.lower() == "daily"]
    ser["q_ini"] = pd.to_datetime(ser["begin"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    ser["q_fim"] = pd.to_datetime(ser["end"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    n_sem_periodo = int(ser.groupby("monitoring_location_id")["q_ini"].apply(lambda s: s.isna().all()).sum())
    ser["dur"] = (ser["q_fim"] - ser["q_ini"]).dt.days
    n_series_por_est = ser.groupby("monitoring_location_id").size()
    ser1 = (ser.sort_values("dur", ascending=False)
               .drop_duplicates("monitoring_location_id")[["monitoring_location_id", "q_ini", "q_fim"]])
    msg(f"  séries diárias: {len(ser)} | estações distintas: {len(ser1)} | "
        f"com mais de uma série: {int((n_series_por_est > 1).sum())} | sem período: {n_sem_periodo}")

    # ---------------- 2. cadastro das estações ----------------
    # Retomada: lê todos os lotes já salvos e só pede as estações que faltam.
    ids = sorted(ser1["monitoring_location_id"].tolist())
    cads = []
    if not MODO_TESTE:
        for f in sorted(dir_lote.glob("*.csv")):
            cads.append(pd.read_csv(f, dtype=str))
    ja = set(pd.concat(cads)["monitoring_location_id"]) if cads else set()
    faltam = [i for i in ids if i not in ja]
    n_lotes = (len(faltam) + LOTE_ESTACOES - 1) // LOTE_ESTACOES
    msg(f"\n[2] Cadastro das estações: {len(ids)} no catálogo | já salvas de execuções "
        f"anteriores: {len(set(ids) & ja)} | faltam: {len(faltam)} em {n_lotes} lotes "
        f"(~{n_lotes * (PAUSA_S + 3) / 60:.0f} min)")
    carimbo = datetime.now().strftime("%Y%m%d_%H%M%S")
    for j in range(n_lotes):
        lote = faltam[j * LOTE_ESTACOES:(j + 1) * LOTE_ESTACOES]
        arq = dir_lote / f"lote_{carimbo}_{j:04d}.csv"
        df = pd.DataFrame(com_tentativas(waterdata.get_monitoring_locations,
                                         **kw_aceitos(waterdata.get_monitoring_locations,
                                                      dict(monitoring_location_id=lote))))
        df = df[[c for c in COLS_ESTACAO if c in df.columns]].copy()
        if "geometry" in df.columns:
            df["geometry"] = df["geometry"].apply(lambda g: g.wkt if hasattr(g, "wkt") else g)
        if not MODO_TESTE:
            df.to_csv(arq, index=False)
        cads.append(df.astype(str))
        print(f"\r  lote {j + 1}/{n_lotes}", end="", flush=True)
        time.sleep(PAUSA_S)
    print()
    cad = pd.concat(cads, ignore_index=True).drop_duplicates("monitoring_location_id")

    # ---------------- 3. tabela final ----------------
    lonlat = cad["geometry"].apply(xy) if "geometry" in cad.columns else None
    cat = ser1.merge(cad.drop(columns=["geometry"], errors="ignore"), on="monitoring_location_id", how="left")
    if lonlat is not None:
        ll = pd.DataFrame(lonlat.tolist(), columns=["lon", "lat"], index=cad.index)
        cat = cat.merge(pd.concat([cad[["monitoring_location_id"]], ll], axis=1),
                        on="monitoring_location_id", how="left")
    for c in ("drainage_area", "contributing_drainage_area"):
        if c in cat.columns:
            cat[c.replace("drainage_area", "area_km2")] = pd.to_numeric(cat[c], errors="coerce") * MI2_PARA_KM2
    ini = cat["q_ini"].clip(lower=pd.Timestamp("1980-01-01"))
    fim = cat["q_fim"].clip(upper=pd.Timestamp("2023-12-31"))
    cat["anos_1980_2023"] = ((fim - ini).dt.days / 365.25).clip(lower=0).round(1)
    cat["n_series_diarias"] = cat["monitoring_location_id"].map(n_series_por_est)

    msg("\n[3] RESUMO DO CATÁLOGO")
    msg(f"  estações com vazão média diária: {len(cat)}")
    msg(f"  com período definido: {int(cat['q_ini'].notna().sum())}")
    msg(f"  com algum ano em 1980–2023: {int((cat['anos_1980_2023'] > 0).sum())}")
    msg(f"  com coordenadas: {int(cat['lat'].notna().sum()) if 'lat' in cat else 0}")
    if "area_km2" in cat.columns:
        msg(f"  com área de drenagem: {int(cat['area_km2'].notna().sum())}")
    if "site_type_code" in cat.columns:
        msg("  tipos de local: " + ", ".join(f"{k}={v}" for k, v in cat["site_type_code"].value_counts().items()))

    if MODO_TESTE:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        msg("\nCOLUNAS DO CADASTRO DEVOLVIDAS: " + str(list(cad.columns)))
        msg("\nPRIMEIRAS LINHAS DO CATÁLOGO:")
        msg(cat.head(8).to_string())
        msg("\nTeste concluído. Nada foi gravado. Cole esta saída para conferência.")
        return

    saida = config.INTERMEDIARIOS / "e1_vazao"
    saida.mkdir(parents=True, exist_ok=True)
    arq = saida / "e1_02_catalogo_estacoes_vazao.csv"
    cat.to_csv(arq, index=False)
    msg(f"\nCatálogo: {arq}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_02_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
