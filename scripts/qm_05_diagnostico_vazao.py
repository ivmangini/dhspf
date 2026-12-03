r"""
qm_05_diagnostico_vazao.py — Projeto dHSPF, frente D34 (diagnóstico da vazão MHPI)
2026-11-28

Compara, por bacia, a vazão simulada pelo produto δHBV2.0 com a observada e com a LSTM
usada no preenchimento da vo_03, antes de qualquer pickle derivado.

Séries (todas em mm/dia, [911, 16071], calendário 1980-01-01..2023-12-31):
  OBS   alvo q_mm_dia do pickle original (só dias observados)
  UH    δHBV2.0UH no posto            (qm_01; 680 bacias)
  DMC   δHBV2.0dMC no posto           (qm_01; 680 bacias; sem 2020)
  MERIT δHBV2.0dMC na rede MERIT      (qm_04; 140 bacias fora do produto de postos)
  LSTM  vo_02_sim_lstm_ep300 (treino 1980–2007 nas 911 bacias; 1º dia 1980-12-31)

Períodos:
  principal  2008-01-01..2017-12-31  fora do treino da LSTM e do δHBV2.0 (1980-10..1995-09)
  referência 1981-01-01..2007-12-31  DENTRO do treino da LSTM (vantagem da LSTM; só referência)

Métricas por bacia e período (só dias com OBS e a simulação válidas; mínimo MIN_DIAS):
  NSE, KGE (Gupta 2009: r, alfa = σs/σo, beta = μs/μo), PBIAS (%) = 100·Σ(s−o)/Σo,
  r de Pearson, NSE de log(q + 0,01·média_obs) para vazões baixas.
Comparação pareada nos MESMOS dias: MHPI × LSTM (fração de bacias em que o MHPI tem
NSE maior e diferença mediana).

Sem BLAS (np.corrcoef derrubou o processo fora do env ativado; ver qm_01).
SOMENTE LEITURA. Saída numa pasta nova; recusa sobrescrever.
Saídas (modelo/saidas/n_vazao_mhpi/qm_05_diagnostico/):
  qm_05_metricas_por_bacia.csv (formato longo: idx, serie, periodo, métricas),
  qm_05_resumo.txt

Rodar (env dhspf-dados; ~3 GB de RAM por causa do pickle):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_05_diagnostico_vazao.py
"""

import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
QM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi")
UH = os.path.join(QM, "qm_01_serie", "q_mhpi_uh_mm_dia.npy")
DMC = os.path.join(QM, "qm_01_serie", "q_mhpi_dmc_mm_dia.npy")
TAB01 = os.path.join(QM, "qm_01_serie", "qm_01_tabela_bacias.csv")
MERIT = os.path.join(QM, "qm_04_serie_merit", "q_mhpi_merit_dmc_mm_dia.npy")
TAB04 = os.path.join(QM, "qm_04_serie_merit", "qm_04_tabela_bacias.csv")
LSTM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_02_sim_lstm_ep300", "sim",
                    "streamflow.npy")
SAIDA = os.path.join(QM, "qm_05_diagnostico")
CAL_INI, CAL_FIM, N_DIAS = "1980-01-01", "2023-12-31", 16071
INICIO_LSTM = "1980-12-31"           # alinhamento verificado na vo_03
PERIODOS = {"principal_2008_2017": ("2008-01-01", "2017-12-31"),
            "referencia_1981_2007": ("1981-01-01", "2007-12-31")}
MIN_DIAS = 365
# ---------------------------------------------------------

linhas = []


def msg(t=""):
    print(t, flush=True)
    linhas.append(str(t))


def metricas(s, o):
    """s, o: [n_bacias, n_dias] com NaN. Retorna dict de arrays [n_bacias]."""
    m = np.isfinite(s) & np.isfinite(o)
    n = m.sum(1)
    S = np.where(m, s, 0.0).astype(np.float64)
    O = np.where(m, o, 0.0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mo, ms = O.sum(1) / n, S.sum(1) / n
        do, ds = np.where(m, O - mo[:, None], 0), np.where(m, S - ms[:, None], 0)
        vo, vs = (do ** 2).sum(1), (ds ** 2).sum(1)
        cov = (do * ds).sum(1)
        nse = 1 - ((S - O) ** 2 * m).sum(1) / vo
        r = cov / np.sqrt(vo * vs)
        alfa, beta = np.sqrt(vs / vo), ms / mo
        kge = 1 - np.sqrt((r - 1) ** 2 + (alfa - 1) ** 2 + (beta - 1) ** 2)
        pbias = 100 * (S - O).sum(1) / O.sum(1)
        eps = 0.01 * mo[:, None]
        lo = np.where(m, np.log(np.maximum(O, 0) + eps), 0)
        ls = np.where(m, np.log(np.maximum(S, 0) + eps), 0)
        mlo = lo.sum(1) / n
        lnse = 1 - ((ls - lo) ** 2 * m).sum(1) / ((np.where(m, lo - mlo[:, None], 0)) ** 2).sum(1)
    out = {"n_dias": n, "NSE": nse, "KGE": kge, "PBIAS": pbias, "r": r, "alfa": alfa,
           "beta": beta, "NSE_log": lnse}
    ruim = n < MIN_DIAS
    for k in out:
        if k != "n_dias":
            out[k] = np.where(ruim, np.nan, out[k])
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"ERRO: {SAIDA} já existe e não está vazia. Nada foi sobrescrito.")
    msg(f"qm_05_diagnostico_vazao.py — {datetime.now().isoformat(timespec='seconds')}")

    cal = pd.date_range(CAL_INI, CAL_FIM, freq="D")
    assert len(cal) == N_DIAS
    with open(PICKLE, "rb") as f:
        _, target, _ = pickle.load(f)
    obs = target[:, :, 0].astype(np.float32)
    del target
    obs = np.where(obs < 0, np.nan, obs)          # D12: negativos marcados; fora das métricas

    lstm_raw = np.load(LSTM)[:, :, 0].T           # [911, 15706]
    lstm = np.full((911, N_DIAS), np.nan, dtype=np.float32)
    j0 = cal.get_loc(pd.Timestamp(INICIO_LSTM))
    assert j0 + lstm_raw.shape[1] == N_DIAS
    lstm[:, j0:] = lstm_raw

    series = {"UH": np.load(UH), "DMC": np.load(DMC), "MERIT": np.load(MERIT), "LSTM": lstm}
    t1 = pd.read_csv(TAB01)
    t4 = pd.read_csv(TAB04)
    base = t1[["idx", "Gauge-ID", "tipo", "no_produto", "WSHDBDSqKM"]].copy()
    base["classe_merit"] = t4["classe"].where(t4["selecionada"] == "s", "")
    grupos = {"680_postos": base["no_produto"].eq("s").values,
              "140_merit": base["classe_merit"].ne("").values}
    msg(f"  grupos: 680_postos={grupos['680_postos'].sum()}, 140_merit={grupos['140_merit'].sum()}")

    # Conferência do alinhamento da LSTM (vo_03 obteve NSE mediano 0,730 em 2008–2017)
    p0, p1 = PERIODOS["principal_2008_2017"]
    jj = (cal >= p0) & (cal <= p1)
    chk = metricas(lstm[:, jj], obs[:, jj])["NSE"]
    msg(f"  conferência LSTM: NSE mediano 2008–2017 (911 bacias) = {np.nanmedian(chk):.3f} (vo_03: 0,730)")
    if not 0.70 <= np.nanmedian(chk) <= 0.76:
        sys.exit("PARADO: alinhamento da LSTM não reproduz a vo_03.")

    reg = []
    for per, (a, b) in PERIODOS.items():
        jj = (cal >= a) & (cal <= b)
        o = obs[:, jj]
        for nome, s in series.items():
            mt = metricas(s[:, jj], o)
            d = base[["idx"]].copy()
            d["serie"], d["periodo"] = nome, per
            for k, v in mt.items():
                d[k] = v
            reg.append(d)
        # Pareado nos MESMOS dias: MHPI × LSTM
        for nome in ["UH", "DMC", "MERIT"]:
            s = series[nome][:, jj]
            mask = np.isfinite(s) & np.isfinite(series["LSTM"][:, jj])
            sm = np.where(mask, s, np.nan)
            lm = np.where(mask, series["LSTM"][:, jj], np.nan)
            for lado, arr in [(f"{nome}_par", sm), (f"LSTM_par_{nome}", lm)]:
                mt = metricas(arr, o)
                d = base[["idx"]].copy()
                d["serie"], d["periodo"] = lado, per
                for k, v in mt.items():
                    d[k] = v
                reg.append(d)
    M = pd.concat(reg, ignore_index=True)

    # ── Resumo ──
    def med(serie, per, grupo, col):
        x = M[(M.serie == serie) & (M.periodo == per)].set_index("idx")[col]
        return x[grupos[grupo]]

    for per in PERIODOS:
        msg(f"\n══ Período {per} ══")
        for grupo, sers in [("680_postos", ["UH", "DMC", "LSTM"]), ("140_merit", ["MERIT", "LSTM"])]:
            msg(f"  {grupo}")
            msg(f"    {'série':6s} {'n':>4s} {'NSE med':>8s} {'NSE p25':>8s} {'KGE med':>8s} "
                f"{'PBIAS med':>9s} {'r med':>6s} {'NSElog':>7s} {'NSE<0':>6s}")
            for sn in sers:
                nse = med(sn, per, grupo, "NSE")
                ok = nse.notna()
                msg(f"    {sn:6s} {ok.sum():4d} {nse.median():8.3f} {nse.quantile(.25):8.3f} "
                    f"{med(sn, per, grupo, 'KGE').median():8.3f} {med(sn, per, grupo, 'PBIAS').median():9.1f} "
                    f"{med(sn, per, grupo, 'r').median():6.3f} {med(sn, per, grupo, 'NSE_log').median():7.3f} "
                    f"{int((nse[ok] < 0).sum()):6d}")
            for sn in sers[:-1]:
                a_ = med(f"{sn}_par", per, grupo, "NSE")
                l_ = med(f"LSTM_par_{sn}", per, grupo, "NSE")
                ok = a_.notna() & l_.notna()
                dif = (a_ - l_)[ok]
                msg(f"    pareado {sn} × LSTM (mesmos dias, n={ok.sum()}): {sn} melhor em "
                    f"{(dif > 0).mean():.0%} | ΔNSE mediano {dif.median():+.3f} | "
                    f"{sn} NSE med {a_[ok].median():.3f} × LSTM {l_[ok].median():.3f}")

    # Por tipo e faixa de área (período principal, UH × LSTM)
    msg("\n══ Período principal, por tipo e área (NSE mediano) ══")
    per = "principal_2008_2017"
    tab = base.copy()
    for sn in ["UH", "DMC", "MERIT", "LSTM"]:
        tab[sn] = M[(M.serie == sn) & (M.periodo == per)].set_index("idx")["NSE"].values
    tab["faixa_area"] = pd.cut(tab["WSHDBDSqKM"], [0, 100, 1000, 10000, 1e7],
                               labels=["<100", "100–1k", "1k–10k", ">10k"])
    g = tab[grupos["680_postos"]].groupby(["tipo", "faixa_area"], observed=True)[["UH", "DMC", "LSTM"]]
    msg(g.median().round(3).assign(n=g.size()).to_string())
    g = tab[grupos["140_merit"]].groupby("faixa_area", observed=True)[["MERIT", "LSTM"]]
    msg("\n140_merit por área:")
    msg(g.median().round(3).assign(n=g.size()).to_string())

    os.makedirs(SAIDA, exist_ok=True)
    M = M.merge(base, on="idx", how="left")
    M.to_csv(os.path.join(SAIDA, "qm_05_metricas_por_bacia.csv"), index=False)
    with open(os.path.join(SAIDA, "qm_05_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for n in sorted(os.listdir(SAIDA)):
        msg(f"  {n}: {os.path.getsize(os.path.join(SAIDA, n)):,} B")


if __name__ == "__main__":
    main()
