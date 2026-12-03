"""
e1_06_diagnostico_vazao.py — Etapa E1c, passo 2 (diagnóstico de qualidade da vazão).

O QUE FAZ  (só cálculo local; não altera nada)
  Lê as séries cruas baixadas pelo e1_05 e conta, EM DIAS:
    - dias com valor, vazios, zero, negativos, repetidos; dias provisórios;
    - dias com cada qualificador do USGS (ESTIMATED, ICE, EQUIP, ...);
    - lacunas (dias sem registro) e a maior lacuna por estação.
  E mostra o EFEITO de cada regra de limpeza possível no que importa para o modelo:
  quantos postos de nitrato ficam com N amostras que têm vazão NO MESMO DIA.
  Não decide nada: as regras são escolhidas pelo usuário e aplicadas no e1_07.

ENTRADA  dados/00_brutos/nwis/vazao_diaria/*.csv               (e1_05)
         dados/01_intermediarios/e1_vazao/e1_04_lista_vazao.csv (E1b)
         IWAND in_situ_data/WQP_US_NO3.csv
SAÍDA    dados/01_intermediarios/e1_vazao/e1_06_diagnostico_por_estacao.csv
         dados/01_intermediarios/e1_vazao/e1_06_cenarios_limpeza.csv
         docs/logs/e1_06_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e1_06_diagnostico_vazao.py
"""
import re
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
INI, FIM = "1980-01-01", "2023-12-31"
LIMIARES = [50, 200]
# Cenários de limpeza: dias marcados com estes qualificadores viram "sem vazão".
CENARIOS = {
    "0_nada removido (só valores vazios)": set(),
    "1_remove ICE": {"ICE"},
    "2_remove ICE, EQUIP, UNAVAIL, BACKWATER": {"ICE", "EQUIP", "UNAVAIL", "BACKWATER"},
    "3_remove todos os ESTIMATED": {"ESTIMATED"},
    "4_remove ESTIMATED + ICE + EQUIP + UNAVAIL + BACKWATER + FORCEINTERPOLATION":
        {"ESTIMATED", "ICE", "EQUIP", "UNAVAIL", "BACKWATER", "FORCEINTERPOLATION"},
}
# ---------------------------------------------------------------------------

linhas_log = []
DIR_Q = config.BRUTOS_NWIS / "vazao_diaria"


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def arq_estacao(est):
    return DIR_Q / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', est)}.csv"


def flags(s):
    """"['ESTIMATED', 'ICE']" -> {'ESTIMATED', 'ICE'}; vazio/None -> set()."""
    if not isinstance(s, str) or s in ("", "None", "nan", "[]"):
        return frozenset()
    return frozenset(re.findall(r"[A-Z][A-Z_]+", s))


def ler(est):
    arq = arq_estacao(est)
    if not arq.exists():
        return None
    try:
        df = pd.read_csv(arq, dtype=str)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if df.empty:
        return df
    df["data"] = pd.to_datetime(df["time"], errors="coerce").dt.normalize()
    df["q"] = pd.to_numeric(df["value"], errors="coerce")
    df["fl"] = df["qualifier"].map(flags) if "qualifier" in df else frozenset()
    return df[(df["data"] >= INI) & (df["data"] <= FIM)]


def main():
    msg(f"e1_06_diagnostico_vazao.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    E1 = config.INTERMEDIARIOS / "e1_vazao"
    lista = pd.read_csv(E1 / "e1_04_lista_vazao.csv", dtype={"Gauge-ID": str, "estacao": str})
    estacoes = sorted(lista["estacao"].unique())
    no3 = pd.read_csv(config.IWAND_CSV / "in_situ_data" / "WQP_US_NO3.csv",
                      usecols=["Gauge-ID", "Date"], dtype={"Gauge-ID": str})
    no3["Date"] = pd.to_datetime(no3["Date"]).dt.normalize()
    datas_no3 = {g: d.values for g, d in no3.groupby("Gauge-ID")["Date"]}
    cal = pd.date_range(INI, FIM, freq="D")
    msg(f"Estações: {len(estacoes)} | postos de nitrato na lista: {len(lista)} | calendário: {len(cal)} dias")

    linhas, cont_flags = [], Counter()
    dias_validos = {nome: {} for nome in CENARIOS}   # estação -> conjunto de datas com vazão
    tot = Counter()
    for i, est in enumerate(estacoes, 1):
        df = ler(est)
        if df is None or df.empty:
            linhas.append({"estacao": est, "n_registros": 0})
            for nome in CENARIOS:
                dias_validos[nome][est] = np.array([], dtype="datetime64[ns]")
            continue
        dup = int(df["data"].duplicated().sum())
        n_series = df["time_series_id"].nunique() if "time_series_id" in df else 1
        prov = int((df["approval_status"].astype(str) != "Approved").sum()) if "approval_status" in df else 0
        for fs in df["fl"]:
            cont_flags.update(fs)
        tot["registros"] += len(df)
        tot["vazio"] += int(df["q"].isna().sum())
        tot["zero"] += int((df["q"] == 0).sum())
        tot["negativo"] += int((df["q"] < 0).sum())
        tot["provisorio"] += prov
        # lacunas: dias do intervalo [primeiro, último] sem registro com valor
        com_valor = np.sort(df.loc[df["q"].notna(), "data"].unique())
        if len(com_valor):
            span = pd.date_range(com_valor[0], com_valor[-1], freq="D")
            falt = len(span) - len(com_valor)
            dif = np.diff(com_valor).astype("timedelta64[D]").astype(int) - 1 if len(com_valor) > 1 else np.array([0])
            maior = int(dif.max()) if len(dif) else 0
            n_lac = int((dif > 0).sum())
        else:
            span, falt, maior, n_lac = [], 0, 0, 0
        linhas.append({
            "estacao": est, "n_registros": len(df), "n_series": int(n_series), "dias_repetidos": dup,
            "ini": com_valor[0] if len(com_valor) else pd.NaT, "fim": com_valor[-1] if len(com_valor) else pd.NaT,
            "dias_com_valor": len(com_valor), "dias_faltando_no_intervalo": falt,
            "n_lacunas": n_lac, "maior_lacuna_dias": maior,
            "n_vazio": int(df["q"].isna().sum()), "n_zero": int((df["q"] == 0).sum()),
            "n_negativo": int((df["q"] < 0).sum()), "n_provisorio": prov,
            **{f"n_{f}": int(df["fl"].map(lambda s, f=f: f in s).sum())
               for f in ["ESTIMATED", "ICE", "EQUIP", "FORCEINTERPOLATION", "REVISED",
                         "BACKWATER", "UNAVAIL", "LESSTHAN", "ZEROFLOW", "DRY"]},
        })
        for nome, remover in CENARIOS.items():
            ok = df["q"].notna()
            if remover:
                ok &= ~df["fl"].map(lambda s, r=remover: bool(s & r))
            dias_validos[nome][est] = np.unique(df.loc[ok, "data"].values)
        if i % 50 == 0 or i == len(estacoes):
            print(f"\r  estações lidas: {i}/{len(estacoes)}", end="", flush=True)
    print()
    D = pd.DataFrame(linhas)

    # ---------------- resumo em dias ----------------
    msg("\n[1] TOTAL DE DIAS (todas as estações, 1980–2023)")
    r = tot["registros"]
    msg(f"  registros diários: {r:,}".replace(",", "."))
    for k in ("vazio", "zero", "negativo", "provisorio"):
        msg(f"  {k:<11} {tot[k]:>10,} dias ({100 * tot[k] / r:.3f}%)".replace(",", "."))
    msg("\n  qualificadores (dias em que aparece; um dia pode ter vários):")
    for f, n in cont_flags.most_common():
        msg(f"    {f:<22} {n:>10,} dias ({100 * n / r:.3f}%)".replace(",", "."))

    ok = D[D["n_registros"] > 0]
    msg("\n[2] POR ESTAÇÃO")
    msg(f"  com dados: {len(ok)} | sem dados: {int((D['n_registros'] == 0).sum())}")
    msg(f"  com mais de uma série: {int((ok['n_series'] > 1).sum())} | com dias repetidos: "
        f"{int((ok['dias_repetidos'] > 0).sum())} → {ok.loc[ok['dias_repetidos'] > 0, 'estacao'].tolist()}")
    msg(f"  dias com valor: mediana {ok['dias_com_valor'].median():.0f}; "
        f"estações com o calendário completo (16.071): {int((ok['dias_com_valor'] == len(cal)).sum())}")
    msg(f"  estações com alguma lacuna no meio da série: {int((ok['n_lacunas'] > 0).sum())}; "
        f"maior lacuna (mediana entre as que têm): "
        f"{ok.loc[ok['n_lacunas'] > 0, 'maior_lacuna_dias'].median():.0f} dias")
    for lim in (30, 365):
        msg(f"  estações com lacuna > {lim} dias: {int((ok['maior_lacuna_dias'] > lim).sum())}")
    msg(f"  estações com valor negativo: {int((ok['n_negativo'] > 0).sum())} "
        f"(total {int(ok['n_negativo'].sum())} dias); com zero: {int((ok['n_zero'] > 0).sum())} "
        f"(total {int(ok['n_zero'].sum())} dias)")
    neg = ok[ok["n_negativo"] > 0].sort_values("n_negativo", ascending=False)
    if len(neg):
        msg("  estações com mais dias negativos: " + ", ".join(
            f"{e}={n}" for e, n in zip(neg["estacao"].head(8), neg["n_negativo"].head(8))))

    # ---------------- efeito de cada cenário ----------------
    msg("\n[3] EFEITO DE CADA REGRA NOS POSTOS DE NITRATO")
    msg("  (amostras de nitrato com vazão válida NO MESMO DIA, por posto)")
    cen = []
    for nome in CENARIOS:
        n_mesmo_dia = []
        for _, row in lista.iterrows():
            dn = datas_no3.get(row["Gauge-ID"], np.array([], dtype="datetime64[ns]"))
            n_mesmo_dia.append(int(np.isin(dn, dias_validos[nome].get(row["estacao"], [])).sum()))
        n = np.array(n_mesmo_dia)
        lin = {"cenario": nome, "mediana_amostras": float(np.median(n))}
        for lim in LIMIARES:
            lin[f"postos_>={lim}"] = int((n >= lim).sum())
        cen.append(lin)
        lista[f"n_{nome.split('_')[0]}"] = n
    C = pd.DataFrame(cen)
    msg(C.to_string(index=False))
    msg(f"  (dos {len(lista)} postos da lista da E1b; no cenário 0 estes números substituem o 'teto' da E1a/E1b)")

    D.to_csv(E1 / "e1_06_diagnostico_por_estacao.csv", index=False)
    C.to_csv(E1 / "e1_06_cenarios_limpeza.csv", index=False)
    lista.to_csv(E1 / "e1_06_amostras_mesmo_dia_por_posto.csv", index=False)
    msg(f"\nTabelas: {E1 / 'e1_06_diagnostico_por_estacao.csv'}")
    msg(f"        {E1 / 'e1_06_cenarios_limpeza.csv'}")
    msg(f"        {E1 / 'e1_06_amostras_mesmo_dia_por_posto.csv'}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e1_06_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
