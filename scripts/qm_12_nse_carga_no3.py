r"""
qm_12_nse_carga_no3.py — Projeto dHSPF, frente D34 (NSE da CARGA de NO3: qm × vo_07)
2026-11-30

Igual ao qm_09, mas para a carga diária de NO3-N (kg-N/ha/dia) em vez da concentração.
  carga simulada  = no3_conc simulada × vazão de entrada do modelo (sim/streamflow) × 0,01
                    (= no3_load do HspfQobs; razão conferida 0,9992 — só arredondamento de
                    conversão de unidades no modelo)
  carga observada = NO3 medido × vazão MEDIDA × 0,01
                    (vazão medida = dias com marca 0 na vo_03 = q_mm_dia observada do pickle)
  0,01: mg/L × mm/dia → kg/ha/dia (1 mm em 1 ha = 10.000 L; 10^6 mg/kg)
No qm, a carga simulada usa a vazão δHBV2.0 → o erro da vazão MHPI entra na carga; no vo_07,
nos dias de vazão medida, a vazão simulada = a medida (só o erro de concentração entra).

Mesmos pares (dia, bacia) nos dois modelos, teste 2008–2017; NSE por bacia (≥ 20 pares);
grupos, IC bootstrap e Wilcoxon como no qm_09 (funções importadas de qm_09_comparar_no3.py).

Variáveis de ambiente: EXP (padrão A2_nse) e TESTE_VO (padrão vo_07_A2_nse/teste_ep100_1045055.ada).
SOMENTE LEITURA. Saída nova, recusa sobrescrever:
  modelo/saidas/n_vazao_mhpi/qm_12_carga_<EXP>/qm_12_por_bacia.csv, qm_12_resumo.txt
  (colunas NSE_qm, NSE_vo, dNSE, grupo... no mesmo formato do qm_09, para o mapa qm_10)

Rodar (Anaconda Prompt, env dhspf-dados ativado):
  cd C:\Users\Ivan\Desktop\HSPF
  set EXP=A2_nse
  python scripts\qm_12_nse_carga_no3.py
"""

import glob
import importlib.util
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.environ.get("EXP", "A2_nse")
QM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi")
TESTE_QM = sorted(glob.glob(os.path.join(QM, f"qm_07_{EXP}", "teste_ep100_*")))
TESTE_VO = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs",
                        os.environ.get("TESTE_VO", os.path.join("vo_07_A2_nse", "teste_ep100_1045055.ada")))
VO3 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_03_vazao_preenchida")
POR_BACIA06 = os.path.join(QM, "qm_06_pickle", "qm_06_por_bacia.csv")
TAB01 = os.path.join(QM, "qm_01_serie", "qm_01_tabela_bacias.csv")
SAIDA = os.path.join(QM, f"qm_12_carga_{EXP}")
I0_TESTE, N_TESTE = 10227, 3653          # 2008-01-01 no calendário 1980-01-01; 10 anos
MG_L_MM_PARA_KG_HA = 0.01
SEMENTE = 42

linhas = []


def msg(t=""):
    print(t, flush=True)
    linhas.append(str(t))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"ERRO: {SAIDA} já existe e não está vazia. Nada foi sobrescrito.")
    if not TESTE_QM or not os.path.isdir(TESTE_VO):
        sys.exit(f"ERRO: teste qm ({EXP}) ou vo ({TESTE_VO}) não encontrado.")
    from scipy.stats import wilcoxon
    spec = importlib.util.spec_from_file_location("qm09", os.path.join(RAIZ, "scripts", "qm_09_comparar_no3.py"))
    qm09 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qm09)

    tq = TESTE_QM[-1]
    msg(f"qm_12_nse_carga_no3.py — {datetime.now().isoformat(timespec='seconds')} — EXP={EXP}")
    msg(f"  qm: {tq}\n  vo: {TESTE_VO}")

    def carga_sim(pasta):
        c = np.load(os.path.join(pasta, "sim", "no3_conc.npy"))[..., 0]
        q = np.load(os.path.join(pasta, "sim", "streamflow.npy"))[..., 0]
        return c * q * MG_L_MM_PARA_KG_HA

    lq, lv = carga_sim(tq), carga_sim(TESTE_VO)
    _, oq = qm09.carrega(tq)
    _, ov = qm09.carrega(TESTE_VO)
    assert lq.shape == lv.shape == (N_TESTE, 911)
    ambos = np.isfinite(oq) & np.isfinite(ov)
    assert np.allclose(oq[ambos], ov[ambos])
    qobs = np.load(os.path.join(VO3, "q_preenchida_mm_dia.npy"))[:, I0_TESTE:I0_TESTE + N_TESTE].T
    marca = np.load(os.path.join(VO3, "q_marca.npy"))[:, I0_TESTE:I0_TESTE + N_TESTE].T
    qobs = np.where(marca == 0, qobs, np.nan)                  # só vazão medida
    lobs = oq * qobs * MG_L_MM_PARA_KG_HA
    m = np.isfinite(lq) & np.isfinite(lv) & np.isfinite(lobs) & ambos
    o = np.where(m, lobs, np.nan)
    msg(f"  pares comuns com NO3 e vazão medidos: {int(m.sum()):,} "
        f"(perdidos por falta de vazão medida no dia: {int((ambos & np.isfinite(lq) & np.isfinite(lv) & ~np.isfinite(qobs)).sum()):,})")

    mq, mv = qm09.metricas_bacia(lq, o, m), qm09.metricas_bacia(lv, o, m)
    b = pd.read_csv(POR_BACIA06)[["idx", "Gauge-ID", "fonte_q", "WSHDBDSqKM"]]
    b = b.merge(pd.read_csv(TAB01)[["idx", "tipo"]], on="idx")
    b["n_pares"] = mq["n_pares"]
    for k in ["NSE", "RMSE", "r", "PBIAS"]:
        b[f"{k}_qm"], b[f"{k}_vo"] = mq[k], mv[k]
    b["dNSE"] = b["NSE_qm"] - b["NSE_vo"]
    b["dRMSE"] = b["RMSE_qm"] - b["RMSE_vo"]
    b["dr"] = b["r_qm"] - b["r_vo"]
    b["grupo"] = np.where(b["fonte_q"] == "LSTM", "178_LSTM", "733_MHPI")
    rng = np.random.default_rng(SEMENTE)

    msg(f"\nNSE da carga por bacia, mesmos pares (≥ {qm09.MIN_PARES}); Δ = qm − vo_07")
    for rot, sel in (("911", b["idx"] >= 0), ("733 MHPI", b["grupo"] == "733_MHPI"),
                     ("  UH (680)", b["fonte_q"] == "UH"), ("  MERIT (53)", b["fonte_q"] == "MERIT"),
                     ("178 só LSTM", b["grupo"] == "178_LSTM")):
        s = b[sel & b["dNSE"].notna()]
        d = s["dNSE"].values
        ic = qm09.boot_mediana(d, rng)
        msg(f"  {rot:13s} n={len(s):3d} | NSE med qm {s.NSE_qm.median():+.3f} × vo {s.NSE_vo.median():+.3f} | "
            f"ΔNSE med {np.median(d):+.3f} [IC95 {ic[0]:+.3f}; {ic[1]:+.3f}] | qm melhor {np.mean(d > 0):.0%} | "
            f"Wilcoxon p={wilcoxon(d).pvalue:.3g} | PBIAS med qm {s.PBIAS_qm.median():+.1f}% × vo {s.PBIAS_vo.median():+.1f}%")

    msg("\nPares agrupados (mesmos pares)")
    for rot, g in (("733 MHPI", (b["grupo"] == "733_MHPI").values), ("178 LSTM", (b["grupo"] == "178_LSTM").values)):
        k = m & g[None, :]
        for nome, c in (("qm", lq), ("vo", lv)):
            e = c[k] - o[k]
            msg(f"  {rot:9s} {nome} pares {int(k.sum()):6d} RMSE {np.sqrt(np.mean(e ** 2)):.4f} kg/ha/d "
                f"Pearson {qm09.pearson(c[k].astype(np.float64), o[k].astype(np.float64)):.4f} viés {np.mean(e):+.5f}")

    os.makedirs(SAIDA, exist_ok=True)
    b.to_csv(os.path.join(SAIDA, "qm_12_por_bacia.csv"), index=False)
    with open(os.path.join(SAIDA, "qm_12_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    for nme in sorted(os.listdir(SAIDA)):
        msg(f"  {nme}: {os.path.getsize(os.path.join(SAIDA, nme)):,} B")


if __name__ == "__main__":
    main()
