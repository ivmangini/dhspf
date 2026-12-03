r"""
qm_09_comparar_no3.py — Projeto dHSPF, frente D34 (comparação definitiva de NO3: qm × vo_07)
2026-11-29

Compara o NO3-N simulado pelo HspfQobs (M3) com vazão MHPI (qm_07, teste ep100) e com vazão
observada preenchida (vo_07, teste ep100), no período de teste 2008–2017, nos MESMOS pares
(dia, bacia): só onde a observação de NO3 e as duas simulações existem.

Por bacia (≥ MIN_PARES pares): NSE, RMSE, Pearson r, PBIAS; diferença qm − vo_07.
Grupos: 733 bacias com MHPI (UH 680, MERIT 53) e 178 só LSTM; tipo E1a/E1b; faixa de área.
Testes: fração de bacias em que qm é melhor; Wilcoxon pareado (H0: mediana ΔNSE = 0);
IC 95% bootstrap (2.000 reamostragens de bacias) da mediana de ΔNSE.
Ligação com a vazão: Spearman entre ΔNSE_NO3 e o NSE da vazão MHPI usada (qm_05, 2008–2017)
e entre ΔNSE_NO3 e a diferença de NSE de vazão MHPI − LSTM.
Dentro das 733: pares em dias de vazão MHPI (Q_MARCA 0/1) × dias completados pela LSTM (2).

Sem BLAS (Pearson e Spearman à mão; ver qm_01). SOMENTE LEITURA; saída nova, recusa sobrescrever.
Entradas:
  modelo/saidas/n_vazao_mhpi/qm_07_M3/teste_ep100_*/sim/no3_conc*.npy   (o mais recente)
  modelo/saidas/n_vazao_obs/vo_07_M3/teste_ep100_1044484.ada/sim/no3_conc*.npy
  modelo/saidas/n_vazao_mhpi/qm_06_pickle/qm_06_por_bacia.csv, q_marca.npy
  modelo/saidas/n_vazao_mhpi/qm_05_diagnostico/qm_05_metricas_por_bacia.csv
  modelo/saidas/n_vazao_mhpi/qm_01_serie/qm_01_tabela_bacias.csv (tipo, área)
Saídas (modelo/saidas/n_vazao_mhpi/qm_09_comparacao_no3/):
  qm_09_por_bacia.csv, qm_09_resumo.txt

Rodar (env dhspf-dados):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_09_comparar_no3.py
"""

import glob
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi")
# Par de experimentos (2026-11-30): EXP_QM / TESTE_VO por variável de ambiente;
# padrão = par M3 original. Ex. A2_nse:
#   set EXP=A2_nse & set TESTE_VO=vo_07_A2_nse\teste_ep100_1045055.ada
EXP = os.environ.get("EXP", "M3")
TESTE_QM = sorted(glob.glob(os.path.join(QM, f"qm_07_{EXP}", "teste_ep100_*")))
TESTE_VO = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs",
                        os.environ.get("TESTE_VO", os.path.join("vo_07_M3", "teste_ep100_1044484.ada")))
POR_BACIA06 = os.path.join(QM, "qm_06_pickle", "qm_06_por_bacia.csv")
MARCA06 = os.path.join(QM, "qm_06_pickle", "q_marca.npy")
MET05 = os.path.join(QM, "qm_05_diagnostico", "qm_05_metricas_por_bacia.csv")
TAB01 = os.path.join(QM, "qm_01_serie", "qm_01_tabela_bacias.csv")
SAIDA = os.path.join(QM, "qm_09_comparacao_no3" + ("" if EXP == "M3" else f"_{EXP}"))
TESTE_INI, TESTE_FIM, CAL_INI = "2008-01-01", "2017-12-31", "1980-01-01"
MIN_PARES = 20
N_BOOT, SEMENTE = 2000, 42
# ---------------------------------------------------------

linhas = []


def msg(t=""):
    print(t, flush=True)
    linhas.append(str(t))


def carrega(pasta):
    c = np.load(os.path.join(pasta, "sim", "no3_conc.npy"))[..., 0]       # [dia, bacia]
    o = np.load(os.path.join(pasta, "sim", "no3_conc_obs.npy"))
    return c, o[-c.shape[0]:]                                               # tira o aquecimento


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return (x * y).sum() / d if d > 0 else np.nan


def ranks(v):
    from scipy.stats import rankdata
    return rankdata(v)


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return pearson(ranks(x[m]), ranks(y[m])), int(m.sum())


def metricas_bacia(s, o, m):
    nb = s.shape[1]
    out = {k: np.full(nb, np.nan) for k in ["NSE", "RMSE", "r", "PBIAS"]}
    n = m.sum(0)
    for j in range(nb):
        k = m[:, j]
        if n[j] < MIN_PARES:
            continue
        a, b = s[k, j].astype(np.float64), o[k, j].astype(np.float64)
        if b.std() > 0:
            out["NSE"][j] = 1 - ((a - b) ** 2).sum() / ((b - b.mean()) ** 2).sum()
            out["r"][j] = pearson(a, b)
        out["RMSE"][j] = np.sqrt(((a - b) ** 2).mean())
        out["PBIAS"][j] = 100 * (a - b).sum() / b.sum() if b.sum() > 0 else np.nan
    out["n_pares"] = n
    return out


def boot_mediana(d, rng):
    d = d[np.isfinite(d)]
    meds = np.median(rng.choice(d, size=(N_BOOT, d.size), replace=True), axis=1)
    return np.percentile(meds, [2.5, 97.5])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"ERRO: {SAIDA} já existe e não está vazia. Nada foi sobrescrito.")
    if not TESTE_QM:
        sys.exit(f"ERRO: nenhuma pasta teste_ep100_* em qm_07_{EXP}.")
    if not os.path.isdir(TESTE_VO):
        sys.exit(f"ERRO: pasta de teste do vo não encontrada: {TESTE_VO}")
    from scipy.stats import wilcoxon

    tq = TESTE_QM[-1]
    msg(f"qm_09_comparar_no3.py — {datetime.now().isoformat(timespec='seconds')}")
    msg(f"  qm: {tq}\n  vo: {TESTE_VO}")
    cq, oq = carrega(tq)
    cv, ov = carrega(TESTE_VO)
    assert cq.shape == cv.shape == (3653, 911), (cq.shape, cv.shape)
    ambos = np.isfinite(oq) & np.isfinite(ov)
    assert np.allclose(oq[ambos], ov[ambos]), "observações de NO3 diferem entre os testes"
    m = np.isfinite(cq) & np.isfinite(cv) & ambos
    o = np.where(m, oq, np.nan)
    msg(f"  pares comuns (dia, bacia): {int(m.sum()):,} (qm {int((np.isfinite(cq) & np.isfinite(oq)).sum()):,}; "
        f"vo {int((np.isfinite(cv) & np.isfinite(ov)).sum()):,})")

    # Marca da vazão no período de teste
    cal = pd.date_range(CAL_INI, periods=16071, freq="D")
    jj = (cal >= TESTE_INI) & (cal <= TESTE_FIM)
    assert jj.sum() == 3653
    marca = np.load(MARCA06)[:, jj].T                                       # [dia, bacia]

    # ── Por bacia ──
    mq, mv = metricas_bacia(cq, o, m), metricas_bacia(cv, o, m)
    b = pd.read_csv(POR_BACIA06)[["idx", "Gauge-ID", "fonte_q", "WSHDBDSqKM"]]
    b = b.merge(pd.read_csv(TAB01)[["idx", "tipo"]], on="idx")
    b["n_pares"] = mq["n_pares"]
    for k in ["NSE", "RMSE", "r", "PBIAS"]:
        b[f"{k}_qm"], b[f"{k}_vo"] = mq[k], mv[k]
    b["dNSE"] = b["NSE_qm"] - b["NSE_vo"]
    b["dRMSE"] = b["RMSE_qm"] - b["RMSE_vo"]
    b["dr"] = b["r_qm"] - b["r_vo"]
    b["grupo"] = np.where(b["fonte_q"] == "LSTM", "178_LSTM", "733_MHPI")
    b["faixa_area"] = pd.cut(b["WSHDBDSqKM"], [0, 100, 1000, 10000, 1e7],
                             labels=["<100", "100–1k", "1k–10k", ">10k"]).astype(str)

    # NSE da vazão (qm_05, 2008–2017): série MHPI usada e LSTM
    m5 = pd.read_csv(MET05)
    m5 = m5[m5["periodo"] == "principal_2008_2017"].pivot(index="idx", columns="serie", values="NSE")
    b["NSEq_UH"], b["NSEq_MERIT"], b["NSEq_LSTM"] = (m5.reindex(b["idx"])[c].values
                                                    for c in ["UH", "MERIT", "LSTM"])
    b["NSEq_mhpi"] = np.where(b["fonte_q"] == "UH", b["NSEq_UH"],
                              np.where(b["fonte_q"] == "MERIT", b["NSEq_MERIT"], np.nan))
    b["dNSEq_mhpi_lstm"] = b["NSEq_mhpi"] - b["NSEq_LSTM"]

    rng = np.random.default_rng(SEMENTE)

    def bloco(rot, sel):
        s = b[sel & b["dNSE"].notna()]
        if len(s) < 5:
            msg(f"  {rot}: n={len(s)} (poucas bacias)")
            return
        d = s["dNSE"].values
        ic = boot_mediana(d, rng)
        p = wilcoxon(d).pvalue
        msg(f"  {rot:22s} n={len(s):3d} | NSE med qm {s.NSE_qm.median():+.3f} × vo {s.NSE_vo.median():+.3f} | "
            f"ΔNSE med {np.median(d):+.3f} [IC95 {ic[0]:+.3f}; {ic[1]:+.3f}] | qm melhor {np.mean(d > 0):.0%} | "
            f"Wilcoxon p={p:.3g} | ΔRMSE med {s.dRMSE.median():+.3f} | Δr med {s.dr.median():+.3f}")

    msg(f"\n1. Por bacia, mesmos pares (≥ {MIN_PARES}); Δ = qm − vo_07")
    bloco("911", b["idx"] >= 0)
    bloco("733 MHPI", b["grupo"] == "733_MHPI")
    bloco("  UH (680)", b["fonte_q"] == "UH")
    bloco("  MERIT (53)", b["fonte_q"] == "MERIT")
    bloco("178 só LSTM", b["grupo"] == "178_LSTM")

    msg("\n2. 733 MHPI por tipo e área")
    for t in ["E1a", "E1b"]:
        bloco(f"  {t}", (b["grupo"] == "733_MHPI") & (b["tipo"] == t))
    for f in ["<100", "100–1k", "1k–10k", ">10k"]:
        bloco(f"  área {f}", (b["grupo"] == "733_MHPI") & (b["faixa_area"] == f))

    msg("\n3. Ligação com a qualidade da vazão (733 MHPI; Spearman)")
    s = b[b["grupo"] == "733_MHPI"]
    rho, n = spearman(s["NSEq_mhpi"].values, s["dNSE"].values)
    msg(f"  ΔNSE_NO3 × NSE da vazão MHPI:           rho {rho:+.3f} (n={n})")
    rho, n = spearman(s["dNSEq_mhpi_lstm"].values, s["dNSE"].values)
    msg(f"  ΔNSE_NO3 × (NSE vazão MHPI − LSTM):     rho {rho:+.3f} (n={n})")
    for lim in [0.0, 0.5]:
        bloco(f"  NSE vazão MHPI < {lim}", (b["grupo"] == "733_MHPI") & (b["NSEq_mhpi"] < lim))
        bloco(f"  NSE vazão MHPI ≥ {lim}", (b["grupo"] == "733_MHPI") & (b["NSEq_mhpi"] >= lim))

    msg("\n4. Pares agrupados (733 MHPI) por origem da vazão no dia")
    sel = (b["grupo"] == "733_MHPI").values[None, :]
    for cod, rot in ((0, "UH"), (1, "MERIT"), (2, "LSTM (lacunas)")):
        k = m & sel & (marca == cod)
        if k.sum() == 0:
            msg(f"  {rot:15s} pares 0")
            continue
        for nome, c in (("qm", cq), ("vo", cv)):
            e = c[k] - o[k]
            msg(f"  {rot:15s} {nome} pares {int(k.sum()):6d} RMSE {np.sqrt(np.mean(e ** 2)):.4f} "
                f"Pearson {pearson(c[k].astype(np.float64), o[k].astype(np.float64)):.4f} "
                f"viés {np.mean(e):+.4f} mg/L")

    msg("\n5. Pares agrupados (mesmos pares)")
    for rot, g in (("911", np.ones(911, bool)), ("733 MHPI", (b["grupo"] == "733_MHPI").values),
                   ("178 LSTM", (b["grupo"] == "178_LSTM").values)):
        k = m & g[None, :]
        for nome, c in (("qm", cq), ("vo", cv)):
            e = c[k] - o[k]
            msg(f"  {rot:9s} {nome} pares {int(k.sum()):6d} RMSE {np.sqrt(np.mean(e ** 2)):.4f} "
                f"Pearson {pearson(c[k].astype(np.float64), o[k].astype(np.float64)):.4f} viés {np.mean(e):+.4f}")

    os.makedirs(SAIDA, exist_ok=True)
    b.to_csv(os.path.join(SAIDA, "qm_09_por_bacia.csv"), index=False)
    with open(os.path.join(SAIDA, "qm_09_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for nme in sorted(os.listdir(SAIDA)):
        msg(f"  {nme}: {os.path.getsize(os.path.join(SAIDA, nme)):,} B")


if __name__ == "__main__":
    main()
