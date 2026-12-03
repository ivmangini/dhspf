"""
e4_01_diagnostico_nitrato.py — Etapa E4 (nitrato), passo 1 (diagnóstico; não altera nada).

O QUE FAZ
  Lê o nitrato diário do IWAND (WQP; já agregado por média diária pelos autores, segundo
  Chang et al. 2026) e o resumo por posto, e mostra:
    1. estrutura: colunas, datas, duplicatas (posto, data), coordenadas e estado constantes
       por posto, conferência contra o resumo (Records, Start, End, percentis);
    2. negativos e zeros: lista completa (posto, data, valor);
    3. valores altos: contagem acima de 10, 20, 50 e 100 mg-N/L (10 mg-N/L é o limite
       de água potável da EPA para nitrato-N; serve só de referência de escala, não de corte);
    4. valores atípicos dentro de cada posto: distância em log10 da mediana do posto,
       em unidades de MAD (desvio absoluto mediano), para limiares 3, 4, 5 e 6;
    5. "assinaturas" de unidade (hipótese a investigar, não conclusão): fração de valores
       que são números redondos quando expressos como mg NO3/L (valor ÷ 0,22590 com até
       2 casas), sinal de que foram convertidos de NO3 para NO3-N; e fração de valores
       que são redondos já em mg-N/L (até 2 casas). Postos que misturam muito as duas
       podem ter registros com unidade trocada;
    6. valor mínimo repetido por posto (possível limite de detecção relatado como valor);
    7. cobertura no tempo: amostras por ano e por mês; anos com amostra por posto;
       maior lacuna entre amostras por posto.

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/in_situ_data/WQP_US_NO3.csv
         dados/00_brutos/iwand/IWAND-Nitrogen-CSV/in_situ_data/WQP_US_NO3_Summary.csv
SAÍDA    dados/01_intermediarios/e4_nitrato/e4_01_negativos_zeros.csv
         dados/01_intermediarios/e4_nitrato/e4_01_valores_altos.csv       (> 20 mg-N/L)
         dados/01_intermediarios/e4_nitrato/e4_01_atipicos_mad.csv        (|z| > 4)
         dados/01_intermediarios/e4_nitrato/e4_01_resumo_por_posto.csv
         dados/01_intermediarios/e4_nitrato/e4_01_amostras_por_ano_mes.csv
         docs/logs/e4_01_<data-hora>.txt

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e4_01_diagnostico_nitrato.py
"""
from datetime import datetime

import numpy as np
import pandas as pd

import config

COL = "Nitrate(mg-N/l)"
FATOR_N_NO3 = 14.0067 / 62.0049        # mg-N por mg de NO3 (= 0,22590, massas atômicas)
FATOR_ARRED = 0.226                     # mesmo fator arredondado a 3 casas (testado também)
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def redondo(x, casas):
    return np.isclose(x * 10 ** casas, np.round(x * 10 ** casas), atol=1e-6, rtol=0)


def main():
    msg(f"e4_01_diagnostico_nitrato.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    pasta = config.IWAND_CSV / "in_situ_data"
    d = pd.read_csv(pasta / "WQP_US_NO3.csv")
    s = pd.read_csv(pasta / "WQP_US_NO3_Summary.csv")
    pd.set_option("display.width", 220)

    # 1. estrutura
    msg(f"\n[1] ESTRUTURA")
    msg(f"  colunas: {list(d.columns)}")
    msg(f"  linhas: {len(d):,}".replace(",", "."))
    d["data"] = pd.to_datetime(d["Date"], errors="coerce")
    msg(f"  datas inválidas: {int(d['data'].isna().sum())}; de {d['data'].min().date()} a {d['data'].max().date()}")
    msg(f"  duplicatas (posto, data): {int(d.duplicated(['Gauge-ID', 'data']).sum())}; NaN no valor: {int(d[COL].isna().sum())}")
    g = d.groupby("Gauge-ID")
    msg(f"  postos: {g.ngroups}; com mais de uma coordenada: {int((g[['Lat', 'Lon']].nunique() > 1).any(axis=1).sum())}; "
        f"com mais de um estado: {int((g['State'].nunique() > 1).sum())}")
    r = pd.DataFrame({"n": g.size(), "ini": g["data"].min(), "fim": g["data"].max(), "p50": g[COL].median()})
    s2 = s.set_index("Gauge-ID")
    comp = r.join(s2[["Records", "Start", "End", "50th(mg-N/l)"]], how="outer")
    msg(f"  resumo × dados: Records ≠ n em {int((comp['Records'] != comp['n']).sum())}; "
        f"Start ≠ início em {int((pd.to_datetime(comp['Start']) != comp['ini']).sum())}; "
        f"End ≠ fim em {int((pd.to_datetime(comp['End']) != comp['fim']).sum())}; "
        f"mediana difere (> 1e-6) em {int((~np.isclose(comp['50th(mg-N/l)'], comp['p50'], atol=1e-6)).sum())}")

    # 2. negativos e zeros
    nz = d[d[COL] <= 0][["Gauge-ID", "Date", COL]].sort_values(["Gauge-ID", "Date"])
    msg(f"\n[2] NEGATIVOS E ZEROS: {int((d[COL] < 0).sum())} negativos e {int((d[COL] == 0).sum())} zeros "
        f"em {nz['Gauge-ID'].nunique()} postos")
    msg(nz.to_string(index=False))

    # 3. valores altos
    msg("\n[3] VALORES ALTOS (mg-N/L) — referência de escala: limite de água potável da EPA = 10")
    for lim in (10, 20, 50, 100):
        m = d[COL] > lim
        msg(f"  > {lim:>3}: {int(m.sum()):6d} registros em {d.loc[m, 'Gauge-ID'].nunique():4d} postos")
    altos = d[d[COL] > 20][["Gauge-ID", "Date", COL]].sort_values(COL, ascending=False)
    msg("  10 maiores:")
    msg(altos.head(10).to_string(index=False))

    # 4. atípicos por posto (log10, MAD)
    pos = d[d[COL] > 0].copy()
    pos["lg"] = np.log10(pos[COL])
    med = pos.groupby("Gauge-ID")["lg"].transform("median")
    mad = pos.groupby("Gauge-ID")["lg"].transform(lambda x: np.median(np.abs(x - np.median(x))))
    pos["z"] = (pos["lg"] - med) / (1.4826 * mad.replace(0, np.nan))
    msg("\n[4] ATÍPICOS DENTRO DO POSTO (|log10(valor) − mediana| / (1,4826·MAD))")
    msg(f"  postos com MAD = 0 (valores quase todos iguais): {int(pos.groupby('Gauge-ID')['z'].apply(lambda z: z.isna().all()).sum())}")
    for lim in (3, 4, 5, 6):
        a, b = pos["z"] > lim, pos["z"] < -lim
        msg(f"  |z| > {lim}: acima {int(a.sum()):6d}, abaixo {int(b.sum()):6d} "
            f"({100 * (a | b).sum() / len(pos):.2f}% dos registros > 0; {pos.loc[a | b, 'Gauge-ID'].nunique()} postos)")
    atip = pos.loc[pos["z"].abs() > 4, ["Gauge-ID", "Date", COL, "z"]].sort_values("z", key=np.abs, ascending=False)

    # 5. assinaturas de unidade
    v = pos[COL].to_numpy()
    pos["redondo_n"] = redondo(v, 2)
    msg("\n[5] ASSINATURAS DE UNIDADE (hipótese; registros > 0)")
    msg(f"  'redondos em mg-N/L' (≤ 2 casas): {100 * pos['redondo_n'].mean():.1f}%")
    for nome, fat in (("0,22590", FATOR_N_NO3), ("0,226", FATOR_ARRED)):
        c = f"redondo_no3_{fat:.5f}"
        pos[c] = redondo(v / fat, 2) & ~pos["redondo_n"]
        msg(f"  'redondos em mg NO3/L' com fator {nome} (valor ÷ fator com ≤ 2 casas, e não redondo em N): "
            f"{100 * pos[c].mean():.1f}% dos registros; postos com > 50% assim: "
            f"{int((pos.groupby('Gauge-ID')[c].mean() > 0.5).sum())}")
    cno3 = f"redondo_no3_{FATOR_ARRED:.5f}"
    f = pos.groupby("Gauge-ID")[["redondo_n", cno3]].mean().rename(columns={cno3: "redondo_no3_fator0226"})
    misto = f[(f["redondo_no3_fator0226"] > 0.2) & (f["redondo_n"] > 0.2)]
    msg(f"  postos com > 20% de cada tipo (mistura de unidades de origem?): {len(misto)}")
    msg(f"  postos com > 50% 'redondos em N': {int((f['redondo_n'] > 0.5).sum())}")

    # 6. mínimo repetido
    mn = pos.groupby("Gauge-ID")[COL].min()
    rep = pos.merge(mn.rename("vmin"), left_on="Gauge-ID", right_index=True)
    nrep = rep[np.isclose(rep[COL], rep["vmin"])].groupby("Gauge-ID").size()
    frac_rep = (nrep / pos.groupby("Gauge-ID").size()).fillna(0)
    msg("\n[6] VALOR MÍNIMO REPETIDO (possível limite de detecção)")
    for lim in (0.05, 0.10, 0.25):
        msg(f"  postos com ≥ {int(100 * lim)}% dos registros iguais ao próprio mínimo: {int((frac_rep >= lim).sum())}")
    msg("  valores mínimos mais comuns entre postos (valor: nº de postos):")
    msg("  " + ", ".join(f"{k:.5g}: {n}" for k, n in mn.round(6).value_counts().head(10).items()))

    # 7. cobertura temporal
    d["ano"], d["mes"] = d["data"].dt.year, d["data"].dt.month
    ano = d.groupby("ano").size()
    mes = d.groupby("mes").size()
    msg("\n[7] COBERTURA NO TEMPO")
    msg("  amostras por ano: " + ", ".join(f"{a}:{n}" for a, n in ano.items()))
    msg("  amostras por mês: " + ", ".join(f"{m}:{n}" for m, n in mes.items()))
    anos_posto = d.groupby("Gauge-ID")["ano"].nunique()
    d = d.sort_values(["Gauge-ID", "data"])
    lac = d.groupby("Gauge-ID")["data"].apply(lambda x: x.diff().dt.days.max())
    msg(f"  anos com amostra por posto: p1 {anos_posto.quantile(.01):.0f} | mediana {anos_posto.median():.0f} | max {anos_posto.max()}")
    msg(f"  maior lacuna por posto (dias): mediana {lac.median():.0f} | p90 {lac.quantile(.9):.0f} | max {lac.max():.0f}")

    # 8. assinatura por agência (prefixo do Gauge-ID)
    pos["agencia"] = pos["Gauge-ID"].str.split("-").str[0]
    ag = pos.groupby("agencia").agg(registros=(COL, "size"), postos=("Gauge-ID", "nunique"),
                                    frac_redondo_N=("redondo_n", "mean"), frac_redondo_NO3=(cno3, "mean"))
    msg("\n[8] ASSINATURA POR AGÊNCIA (15 maiores em nº de registros)")
    msg(ag.sort_values("registros", ascending=False).head(15).to_string(float_format=lambda x: f"{x:.3f}"))

    # 9. mesmo estado: postos USGS × postos de outras agências com assinatura 'NO3'
    fp = pos.groupby("Gauge-ID").agg(estado=("State", "first"), p50=(COL, "median"), fno3=(cno3, "mean"))
    fp["grupo"] = np.where(fp.index.str.startswith("USGS-"), "USGS",
                           np.where(fp["fno3"] > 0.5, "outra_assinatura_NO3", "outra_resto"))
    t = fp.groupby(["estado", "grupo"])["p50"].agg(["median", "size"]).unstack()
    t = t[(t[("size", "USGS")] >= 3) & (t[("size", "outra_assinatura_NO3")] >= 3)]
    t[("razao", "USGS/NO3")] = t[("median", "USGS")] / t[("median", "outra_assinatura_NO3")]
    msg("\n[9] MEDIANA DAS MEDIANAS POR POSTO (mg-N/L), MESMO ESTADO (≥ 3 postos em cada grupo)")
    msg("  Atenção: os grupos não são pareados (rios diferentes); serve só de indício.")
    msg(t.to_string(float_format=lambda x: f"{x:.2f}"))
    msg(f"  1/0,226 = {1 / FATOR_ARRED:.2f} (razão esperada se o fator tivesse sido aplicado a valores já em N)")

    # saídas
    saida = config.INTERMEDIARIOS / "e4_nitrato"
    saida.mkdir(parents=True, exist_ok=True)
    nz.to_csv(saida / "e4_01_negativos_zeros.csv", index=False)
    altos.to_csv(saida / "e4_01_valores_altos.csv", index=False)
    atip.to_csv(saida / "e4_01_atipicos_mad.csv", index=False)
    R = r.join(f).join(frac_rep.rename("frac_igual_ao_minimo")).join(anos_posto.rename("anos_com_amostra")) \
         .join(lac.rename("maior_lacuna_dias")).join(pos.groupby("Gauge-ID")["z"].apply(lambda z: int((z.abs() > 4).sum())).rename("n_atipicos_z4"))
    R.reset_index().to_csv(saida / "e4_01_resumo_por_posto.csv", index=False)
    d.groupby(["ano", "mes"]).size().rename("n").reset_index().to_csv(saida / "e4_01_amostras_por_ano_mes.csv", index=False)
    msg(f"\nTabelas em {saida}")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e4_01_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
