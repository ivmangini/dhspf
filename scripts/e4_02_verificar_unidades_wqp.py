"""
e4_02_verificar_unidades_wqp.py — Etapa E4 (nitrato), passo 2: verificar a conversão de unidade.

PERGUNTA
  No e4_01, 53% dos registros do IWAND são múltiplos exatos de 0,226 (fator NO3 → NO3-N
  arredondado), sobretudo em agências estaduais. Esses valores eram mesmo "como NO3"
  (conversão correta) ou já eram "como N" (conversão errada, valor 4,42× menor)?

O QUE FAZ
  1. Sorteia (semente fixa) até N_POR_AGENCIA postos de cada agência da lista.
  2. Baixa do Water Quality Portal os resultados ORIGINAIS de nutrientes desses postos
     (dataretrieval.wqp.get_results; um arquivo bruto por posto, nunca editado).
  3. Fica com as características com "nitrate" no nome e, para cada dia com UM ÚNICO
     registro original, compara com o valor do IWAND: razão = IWAND / original.
       razão ≈ 1     → valor original usado sem conversão
       razão ≈ 0,226 → valor original multiplicado por 0,226
     e cruza a razão com a unidade, a especiação ("as N", "as NO3") e a fração originais.
  Só lê e compara; não altera o nitrato do IWAND.

MODO_TESTE = True: só 1 posto USGS e 1 MNPCA, e mostra as colunas devolvidas pelo WQP
                   (para eu conferir os nomes antes da rodada completa).

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/in_situ_data/WQP_US_NO3.csv
         internet (Water Quality Portal)
SAÍDA    dados/00_brutos/wqp/resultados_<posto>.csv            (bruto do WQP, por posto)
         dados/01_intermediarios/e4_nitrato/e4_02_comparacao.csv  (registro a registro)
         dados/01_intermediarios/e4_nitrato/e4_02_resumo.csv
         docs/logs/e4_02_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e4_02_verificar_unidades_wqp.py
"""
import inspect
import time
from datetime import datetime

import numpy as np
import pandas as pd

import config

MODO_TESTE = False
AGENCIAS = ["USGS", "MNPCA", "INSTOR_WQX", "21IOWA_WQX", "21GAEPD_WQX", "SDDENR_WQX", "ARDEQH2O_WQX"]
N_POR_AGENCIA = 5
SEMENTE = 42
COL = "Nitrate(mg-N/l)"
BRUTOS_WQP = config.BRUTOS / "wqp"
CANDIDATAS = {   # nomes possíveis das colunas do WQP (formato antigo e novo)
    "posto": ["MonitoringLocationIdentifier", "Location_Identifier"],
    "data": ["ActivityStartDate", "Activity_StartDate"],
    "carac": ["CharacteristicName", "Result_Characteristic"],
    "valor": ["ResultMeasureValue", "Result_Measure"],
    "unidade": ["ResultMeasure/MeasureUnitCode", "Result_MeasureUnit"],
    "especiacao": ["MethodSpeciationName", "Result_MethodSpeciation", "ResultMethodSpeciation"],
    "fracao": ["ResultSampleFractionText", "Result_SampleFraction"],
    "deteccao": ["ResultDetectionConditionText", "Result_ResultDetectionCondition"],
    "metodo": ["ResultAnalyticalMethod/MethodIdentifier", "ResultAnalyticalMethod_Identifier"],
    "metodo_nome": ["ResultAnalyticalMethod/MethodName", "ResultAnalyticalMethod_Name"],
    "pcode": ["USGSPCode", "USGSpcode"],
}
PALAVRAS = {"especiacao": "peciation", "metodo": "AnalyticalMethod", "unidade": "MeasureUnit",
            "valor": "Measure", "data": "StartDate", "carac": "Characteristic"}
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def coluna(df, chave):
    for c in CANDIDATAS[chave]:
        if c in df.columns:
            return c
    p = PALAVRAS.get(chave)          # formato WQX 3.0: nomes não confirmados, busca por palavra
    if p:
        achou = [c for c in df.columns if p.lower() in c.lower()]
        if chave == "metodo":
            achou = [c for c in achou if "ident" in c.lower()]
        if chave == "valor":
            achou = [c for c in achou if c.lower().startswith("result") and "unit" not in c.lower()]
        if achou:
            return achou[0]
    return None


def baixar(wqp, gid):
    """Tenta primeiro o formato WQX 3.0 (legacy=False), que deve trazer a especiação
    ("as N"/"as NO3") numa coluna própria; se falhar, usa o formato antigo (legacy=True)."""
    for formato, kw in (("wqx3", {"legacy": False, "dataProfile": "fullPhysChem"}), ("legado", {"legacy": True})):
        arq = BRUTOS_WQP / (f"resultados_{gid}.csv" if formato == "legado" else f"resultados_wqx3_{gid}.csv")
        if arq.exists():
            return pd.read_csv(arq, low_memory=False), f"{formato} (cache)"
        for tentativa in range(2):
            try:
                r = wqp.get_results(siteid=gid, characteristicType="Nutrient",
                                    startDateLo="01-01-1980", startDateHi="08-07-2023", **kw)
                df = r[0] if isinstance(r, tuple) else r
                if df is None or df.empty:
                    break
                df.to_csv(arq, index=False)
                return df, formato
            except Exception as e:
                msg(f"    {formato}, tentativa {tentativa + 1} falhou: {type(e).__name__}: {str(e)[:150]}")
                time.sleep(5 * (tentativa + 1))
    return None, "falhou"


def reconstruir(n, iw_posto):
    """Testa regras de conversão: para cada dia, a média diária dos valores originais
    convertidos pela regra reproduz o valor do IWAND (±2%)?
    'correta' usa a especiação do WQX 3.0 (as NO3 → ×0,226; as N → ×1)."""
    esp = n["especiacao"].str.strip().str.lower()
    regras = {
        "nenhuma (×1)": np.ones(len(n)),
        "tudo ×0,226": np.full(len(n), 0.226),
        "correta pela especiação": np.where(esp.eq("as no3"), 0.226, 1.0),
    }
    alvo = iw_posto.set_index("Date")[COL]
    out = {}
    for nome, f in regras.items():
        diario = (n["valor_orig"] * f).groupby(n["data"]).mean()
        comum = diario.index.intersection(alvo.index)
        ok = np.isclose(diario[comum], alvo[comum], rtol=0.02, atol=1e-6) if len(comum) else np.array([])
        out[nome] = (int(ok.sum()), len(comum))
    return out


def main():
    msg(f"e4_02_verificar_unidades_wqp.py — {datetime.now():%Y-%m-%d %H:%M:%S}  MODO_TESTE={MODO_TESTE}")
    from dataretrieval import wqp
    msg(f"wqp.get_results{inspect.signature(wqp.get_results)}")
    BRUTOS_WQP.mkdir(parents=True, exist_ok=True)

    iw = pd.read_csv(config.IWAND_CSV / "in_situ_data" / "WQP_US_NO3.csv", usecols=["Gauge-ID", "Date", COL])
    iw["agencia"] = iw["Gauge-ID"].str.split("-").str[0]
    rng = np.random.default_rng(SEMENTE)
    escolhidos = []
    for ag in (AGENCIAS[:2] if MODO_TESTE else AGENCIAS):
        postos = np.sort(iw.loc[iw["agencia"] == ag, "Gauge-ID"].unique())
        n = 1 if MODO_TESTE else min(N_POR_AGENCIA, len(postos))
        escolhidos += [(ag, g) for g in rng.choice(postos, n, replace=False)]
    msg(f"Postos sorteados ({len(escolhidos)}): " + ", ".join(g for _, g in escolhidos))

    comps, regras_tot = [], []
    for ag, gid in escolhidos:
        msg(f"\n  {gid} ({ag})")
        df, st = baixar(wqp, gid)
        if df is None or df.empty:
            msg(f"    sem dados do WQP ({st})")
            continue
        c = {k: coluna(df, k) for k in CANDIDATAS}
        msg(f"    {st}: {len(df)} linhas; colunas identificadas: {c}")
        if MODO_TESTE:
            msg(f"    todas as colunas: {list(df.columns)}")
        if None in (c["data"], c["carac"], c["valor"]):
            msg("    faltam colunas essenciais; pulo este posto")
            continue
        n = df[df[c["carac"]].astype(str).str.contains("itrate", case=False)].copy()
        n["valor_orig"] = pd.to_numeric(n[c["valor"]], errors="coerce")
        n["data"] = pd.to_datetime(n[c["data"]], errors="coerce").dt.strftime("%Y-%m-%d")
        for k in ("unidade", "especiacao", "fracao", "deteccao", "metodo", "metodo_nome", "pcode"):
            n[k] = n[c[k]].astype(str) if c[k] else "(coluna ausente)"
        n["caracteristica"] = n[c["carac"]].astype(str)
        msg("    características com 'nitrate': " + "; ".join(f"{k} ({v})" for k, v in n["caracteristica"].value_counts().items()))
        msg("    unidade | especiação: " + "; ".join(f"{a} | {b} ({v})" for (a, b), v in n.groupby(["unidade", "especiacao"]).size().items()))
        msg("    especiação | método (nome): " + "; ".join(
            f"{a} | {b} ({v})" for (a, b), v in n.groupby(["especiacao", "metodo_nome"], dropna=False).size().sort_values(ascending=False).head(6).items()))
        if c["pcode"]:
            msg("    USGSPCode: " + "; ".join(f"{a} ({v})" for a, v in n["pcode"].value_counts().head(6).items()))
        n = n.dropna(subset=["valor_orig", "data"])
        rec = reconstruir(n, iw.loc[iw["Gauge-ID"] == gid, ["Date", COL]])
        msg("    regra que reproduz o IWAND (dias que batem / dias em comum): "
            + "; ".join(f"{k}: {a}/{b}" for k, (a, b) in rec.items()))
        regras_tot.append({"agencia": ag, "Gauge-ID": gid, **{k: a for k, (a, b) in rec.items()},
                           "dias_em_comum": max(b for a, b in rec.values())})
        unico = n.groupby("data").filter(lambda g: len(g) == 1)
        m = unico.merge(iw.loc[iw["Gauge-ID"] == gid, ["Date", COL]], left_on="data", right_on="Date", how="inner")
        m = m[m["valor_orig"] > 0]
        m["razao_iwand_original"] = m[COL] / m["valor_orig"]
        m["Gauge-ID"], m["agencia"] = gid, ag
        msg(f"    dias com 1 registro original e valor no IWAND: {len(m)}")
        if len(m):
            msg(f"    razão IWAND/original: mediana {m['razao_iwand_original'].median():.4f}; "
                f"≈1 (±2%): {int(np.isclose(m['razao_iwand_original'], 1, rtol=0.02).sum())}; "
                f"≈0,226 (±2%): {int(np.isclose(m['razao_iwand_original'], 0.226, rtol=0.02).sum())}; "
                f"outras: {int((~np.isclose(m['razao_iwand_original'], 1, rtol=0.02) & ~np.isclose(m['razao_iwand_original'], 0.226, rtol=0.02)).sum())}")
        comps.append(m[["agencia", "Gauge-ID", "data", "caracteristica", "unidade", "especiacao", "fracao",
                        "deteccao", "metodo", "metodo_nome", "valor_orig", COL, "razao_iwand_original"]])

    saida = config.INTERMEDIARIOS / "e4_nitrato"
    saida.mkdir(parents=True, exist_ok=True)
    if comps:
        C = pd.concat(comps, ignore_index=True)
        C["classe_razao"] = np.select(
            [np.isclose(C["razao_iwand_original"], 1, rtol=0.02), np.isclose(C["razao_iwand_original"], 0.226, rtol=0.02)],
            ["≈1 (sem conversão)", "≈0,226 (×0,226)"], "outra")
        R = C.groupby(["agencia", "unidade", "especiacao", "classe_razao"]).size().rename("dias").reset_index()
        pd.set_option("display.width", 220, "display.max_colwidth", 40)
        msg("\nRESUMO: dias por agência × unidade original × especiação × razão IWAND/original")
        msg(R.to_string(index=False))
        sufixo = "_teste" if MODO_TESTE else ""
        G = pd.DataFrame(regras_tot)
        frac = lambda c: G[c] / G["dias_em_comum"].where(G["dias_em_comum"] > 0)
        G["veredito"] = np.select(
            [frac("correta pela especiação") >= 0.9,
             (frac("tudo ×0,226") >= 0.9) & (frac("correta pela especiação") < 0.1)],
            ["IWAND correto", "IWAND ×0,226 indevido"], "indefinido")
        msg("\nREGRAS DE CONVERSÃO: dias em que cada regra reproduz o IWAND, por posto")
        msg(G.to_string(index=False))
        G.to_csv(saida / f"e4_02_regras{sufixo}.csv", index=False)
        msg("\nVEREDITO POR AGÊNCIA (nº de postos)")
        msg(G.groupby(["agencia", "veredito"]).size().unstack(fill_value=0).to_string())
        C.to_csv(saida / f"e4_02_comparacao{sufixo}.csv", index=False)
        R.to_csv(saida / f"e4_02_resumo{sufixo}.csv", index=False)
        msg(f"\nTabelas em {saida}")
    msg(f"Brutos do WQP em {BRUTOS_WQP}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e4_02_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
