"""
e2_01_diagnostico_clima.py — Etapa E2 (clima), passo 1 (diagnóstico; não altera nada).

O QUE FAZ
  Lê as forçantes climáticas diárias do IWAND (NLDAS-2, 11 variáveis, 1.877 postos) e:
    1. confere UNIDADES pelos valores (ex.: pressão ~10⁵ → Pa; temperatura entre
       −40 e 40 → °C; chuva anual de centenas a milhares de mm → mm/dia);
    2. conta valores fora de faixas plausíveis e valores negativos por variável;
    3. testa a consistência da umidade: umidade relativa calculada de SPFH, PRES e TMP
       (dias com UR > 100% são esperados em médias diárias, mas devem ser poucos);
    4. calcula, só para diagnóstico, o ponto de orvalho (de SPFH + PRES) e a
       velocidade do vento (de UGRD + VGRD) — a derivação definitiva é o e2_02;
    5. resume por posto: chuva anual, PEVAP anual, temperatura média, etc.
  As forçantes de que o dHSPF precisa (manual do HSPF, catálogo PERLND/IMPLND, EXTNL):
    PREC (mm/intervalo), AIRTMP/GATMP (°C), DTMPG (ponto de orvalho, °C),
    WINMOV (km/intervalo), SOLRAD (Ly/intervalo), CLOUD (décimos, 0–10),
    PETINP (mm/intervalo).

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/climate_forcings/Climate_<ID>.csv
SAÍDA    dados/01_intermediarios/e2_clima/e2_01_estatisticas_variaveis.csv
         dados/01_intermediarios/e2_clima/e2_01_resumo_por_posto.csv
         docs/logs/e2_01_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e2_01_diagnostico_clima.py
  (lê ~2,6 GB; alguns minutos)
"""
from datetime import datetime

import numpy as np
import pandas as pd

import config

VARS = ["APCP", "DLWRF", "DSWRF", "PRES", "TMP", "CONVfrac", "UGRD", "VGRD", "SPFH", "PEVAP", "CAPE"]
# faixas plausíveis para MÉDIAS/TOTAIS DIÁRIOS (fora delas = suspeito, só contagem)
FAIXA = {"APCP": (0, 500), "DLWRF": (50, 550), "DSWRF": (0, 450), "PRES": (50_000, 110_000),
         "TMP": (-50, 50), "CONVfrac": (0, 1), "UGRD": (-30, 30), "VGRD": (-30, 30),
         "SPFH": (0, 0.04), "PEVAP": (-20, 30), "CAPE": (0, 8000)}
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def ponto_orvalho(q, p):
    """Ponto de orvalho (°C) a partir de umidade específica q (kg/kg) e pressão p (Pa).
    e = q·p / (0,622 + 0,378·q); inversa da fórmula de Magnus (Bolton 1980):
    es(T) = 611,2·exp(17,67·T / (T + 243,5)) Pa. Só diagnóstico; fórmula a confirmar no e2_02."""
    e = q * p / (0.622 + 0.378 * q)
    x = np.log(np.maximum(e, 1e-3) / 611.2)
    return 243.5 * x / (17.67 - x)


def pressao_saturacao(t):
    return 611.2 * np.exp(17.67 * t / (t + 243.5))


def main():
    msg(f"e2_01_diagnostico_clima.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    arqs = sorted((config.IWAND_CSV / "climate_forcings").glob("Climate_*.csv"))
    msg(f"Arquivos de clima: {len(arqs)}")

    est = {v: {"min": np.inf, "max": -np.inf, "soma": 0.0, "n": 0, "neg": 0, "fora": 0,
               "medianas": []} for v in VARS}
    por_posto = []
    for i, arq in enumerate(arqs, 1):
        gid = arq.stem[len("Climate_"):]
        df = pd.read_csv(arq)
        for v in VARS:
            x = df[v].to_numpy(dtype=float)
            e = est[v]
            e["min"] = min(e["min"], np.nanmin(x))
            e["max"] = max(e["max"], np.nanmax(x))
            e["soma"] += np.nansum(x)
            e["n"] += int(np.isfinite(x).sum())
            e["neg"] += int((x < 0).sum())
            lo, hi = FAIXA[v]
            e["fora"] += int(((x < lo) | (x > hi)).sum())
            e["medianas"].append(np.nanmedian(x))
        t, q, p = df["TMP"].to_numpy(float), df["SPFH"].to_numpy(float), df["PRES"].to_numpy(float)
        ur = (q * p / (0.622 + 0.378 * q)) / pressao_saturacao(t)
        td = ponto_orvalho(q, p)
        vento = np.hypot(df["UGRD"].to_numpy(float), df["VGRD"].to_numpy(float))
        anos = len(df) / 365.25
        por_posto.append({
            "Gauge-ID": gid, "n_dias": len(df),
            "chuva_mm_ano": df["APCP"].sum() / anos,
            "pevap_mm_ano": df["PEVAP"].sum() / anos,
            "pevap_dias_negativos": int((df["PEVAP"] < 0).sum()),
            "tmp_media_C": t.mean(), "tmp_min_C": t.min(), "tmp_max_C": t.max(),
            "pres_media_Pa": p.mean(), "dswrf_media_Wm2": df["DSWRF"].mean(),
            "ur_mediana": np.median(ur), "dias_ur_acima_100": int((ur > 1.0).sum()),
            "dias_ur_acima_105": int((ur > 1.05).sum()),
            "td_menos_t_mediana_C": np.median(td - t), "dias_td_acima_t": int((td > t).sum()),
            "vento_medio_ms": vento.mean(), "vento_p99_ms": np.percentile(vento, 99),
            # precisão gravada no CSV: SPFH só com 3 casas decimais (passo 0,001 kg/kg)?
            "spfh_3_casas": bool(np.allclose(q * 1000, np.round(q * 1000), atol=1e-6)),
            "spfh_valores_distintos": int(np.unique(q).size),
            "spfh_dias_zero": int((q == 0).sum()),
        })
        if i % 100 == 0 or i == len(arqs):
            print(f"\r  lidos {i}/{len(arqs)}", end="", flush=True)
    print()

    E = pd.DataFrame([{
        "variavel": v, "min": e["min"], "mediana_das_medianas": np.median(e["medianas"]),
        "media": e["soma"] / e["n"], "max": e["max"], "n_negativos": e["neg"],
        "faixa_plausivel": f"{FAIXA[v][0]}..{FAIXA[v][1]}", "n_fora_da_faixa": e["fora"],
    } for v, e in est.items()])
    P = pd.DataFrame(por_posto)

    pd.set_option("display.width", 220)
    msg("\n[1] ESTATÍSTICAS POR VARIÁVEL (todos os postos, todos os dias)")
    msg(E.to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    msg("\n[2] CONFERÊNCIA DE UNIDADES (pelos valores; distribuição entre os postos)")
    def faixa(c, f="{:.1f}"):
        s = P[c]
        return f"p1 {f.format(s.quantile(.01))} | mediana {f.format(s.median())} | p99 {f.format(s.quantile(.99))}"
    msg(f"  chuva anual (mm/ano), se APCP = mm/dia: {faixa('chuva_mm_ano', '{:.0f}')}")
    msg(f"  PEVAP anual (mm/ano), se PEVAP = mm/dia: {faixa('pevap_mm_ano', '{:.0f}')}")
    msg(f"  temperatura média (°C?): {faixa('tmp_media_C')}")
    msg(f"  pressão média (Pa?): {faixa('pres_media_Pa', '{:.0f}')}")
    msg(f"  radiação de onda curta média (W/m²?): {faixa('dswrf_media_Wm2')}")

    msg("\n[3] CONSISTÊNCIA DA UMIDADE (de SPFH, PRES e TMP diários)")
    msg(f"  UR mediana por posto: {faixa('ur_mediana', '{:.2f}')}")
    msg(f"  dias com UR > 100%: total {int(P['dias_ur_acima_100'].sum()):,} "
        f"({100 * P['dias_ur_acima_100'].sum() / P['n_dias'].sum():.2f}% dos dias); "
        f"> 105%: {int(P['dias_ur_acima_105'].sum()):,}".replace(",", "."))
    msg(f"  ponto de orvalho − temperatura, mediana por posto (°C): {faixa('td_menos_t_mediana_C')}")
    msg(f"  dias com ponto de orvalho > temperatura: {int(P['dias_td_acima_t'].sum()):,}".replace(",", "."))
    msg(f"  postos com SPFH gravada só com 3 casas decimais: {int(P['spfh_3_casas'].sum())} de {len(P)}")
    msg(f"  valores distintos de SPFH por posto: {faixa('spfh_valores_distintos', '{:.0f}')}")
    msg(f"  dias com SPFH = 0 (arredondamento): {int(P['spfh_dias_zero'].sum()):,} em "
        f"{int((P['spfh_dias_zero'] > 0).sum())} postos".replace(",", "."))

    msg("\n[4] OUTROS")
    msg(f"  PEVAP negativo: {int(P['pevap_dias_negativos'].sum()):,} dias em "
        f"{int((P['pevap_dias_negativos'] > 0).sum())} postos".replace(",", "."))
    msg(f"  velocidade do vento (da média diária das componentes), média por posto (m/s): {faixa('vento_medio_ms', '{:.2f}')}")
    msg("  ATENÇÃO: velocidade calculada de componentes JÁ MÉDIAS no dia subestima a velocidade")
    msg("  média real (direções opostas se cancelam). Tamanho do efeito: não medido (exigiria dados horários).")

    saida = config.INTERMEDIARIOS / "e2_clima"
    saida.mkdir(parents=True, exist_ok=True)
    E.to_csv(saida / "e2_01_estatisticas_variaveis.csv", index=False)
    P.to_csv(saida / "e2_01_resumo_por_posto.csv", index=False)
    msg(f"\nTabelas: {saida / 'e2_01_estatisticas_variaveis.csv'}")
    msg(f"        {saida / 'e2_01_resumo_por_posto.csv'}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e2_01_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
