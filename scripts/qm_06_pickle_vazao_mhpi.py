r"""
qm_06_pickle_vazao_mhpi.py — Projeto dHSPF, frente D34 (pickle derivado com vazão MHPI)
2026-11-28

Monta um pickle DERIVADO com o MESMO formato do vo_06 (forcings [911, 16071, 21], mesma
ordem de variáveis), trocando só a vazão de entrada pela vazão simulada δHBV2.0, para rodar
o mesmo HspfQobs (M3) sem mudar código. NÃO altera o pickle original nem saídas vo_.

Composição de Q_TOT (decisões do usuário, 2026-11-28):
  - 680 bacias no produto de postos ...... δHBV2.0UH no posto (qm_01)           marca 0
  - 53 bacias com MERIT e área > 10.000 km² δHBV2.0dMC na rede MERIT (qm_04)   marca 1
  - 178 bacias restantes e lacunas das séries MHPI (2021–2023 em todas; blocos de ~46 dias
    na MERIT) ........................... LSTM pura (vo_02, sem dia observado)   marca 2
  - sem valor (antes de 1980-12-31 nas bacias sem UH) ............ NaN         marca 3
  LSTM negativa → 0 (mesma regra da vo_03).
  Q_MARCA (entrada da NN no vo_07) passa a significar: 0 UH, 1 MERIT, 2 LSTM, 3 sem valor.

Partição rápido/base: as MESMAS funções do vo_05 (importadas do arquivo, não copiadas):
  LH a=0,925, 3 passadas, reflexão 30 d; IH N=5, f=0,9; de 1980-12-31 a 2023-12-31;
  pontas do IH sem base → LH do mesmo dia (como no vo_06).

Pickle (como vo_06):
  forcings = 14 originais + Q_TOT, Q_RAP_LH, Q_BAS_LH, Q_RAP_IH, Q_BAS_IH, Q_MARCA, NLOAD
  target   = [q_mm_dia OBSERVADA (sem mudança), NO3] com NO3 → NaN onde Q_TOT = 0 ou ausente
  attributes = original

Conferências: rápido + base = total (tol 1e-3); sem NaN a partir de 1980-12-31; Q_TOT igual
à fonte declarada em cada dia (UH, MERIT ou LSTM).

Entradas (só leitura):
  dados/02_modelo_input/iwand_nitrogen.pkl, metadados_pickle.json
  modelo/saidas/n_vazao_mhpi/qm_01_serie/q_mhpi_uh_mm_dia.npy, qm_01_tabela_bacias.csv
  modelo/saidas/n_vazao_mhpi/qm_04_serie_merit/q_mhpi_merit_dmc_mm_dia.npy, qm_04_tabela_bacias.csv
  modelo/saidas/n_vazao_obs/vo_02_sim_lstm_ep300/sim/streamflow.npy
  scripts/vo_05_particao_rapido_base.py (funções filtro_lh, filtro_ih)
Saídas (modelo/saidas/n_vazao_mhpi/qm_06_pickle/; recusa sobrescrever):
  iwand_nitrogen_qm.pkl, q_tot_mm_dia.npy, q_marca.npy, qm_06_por_bacia.csv,
  qm_06_metadados.json, qm_06_resumo.txt

Rodar no PC (env dhspf-dados ou dmgb_cuda; ~3 GB de RAM livre):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\qm_06_pickle_vazao_mhpi.py
"""

import gc
import hashlib
import importlib.util
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos e parâmetros (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
META_IN = os.path.join(RAIZ, "dados", "02_modelo_input", "metadados_pickle.json")
QM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_mhpi")
UH = os.path.join(QM, "qm_01_serie", "q_mhpi_uh_mm_dia.npy")
TAB01 = os.path.join(QM, "qm_01_serie", "qm_01_tabela_bacias.csv")
MERIT = os.path.join(QM, "qm_04_serie_merit", "q_mhpi_merit_dmc_mm_dia.npy")
TAB04 = os.path.join(QM, "qm_04_serie_merit", "qm_04_tabela_bacias.csv")
LSTM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_02_sim_lstm_ep300", "sim",
                    "streamflow.npy")
VO5_SCRIPT = os.path.join(RAIZ, "scripts", "vo_05_particao_rapido_base.py")
SAIDA = os.path.join(QM, "qm_06_pickle")
INICIO_DADOS, INICIO_VALIDO = "1980-01-01", "1980-12-31"
AREA_MIN_MERIT = 10_000.0      # km² (decisão do usuário: MERIT só > 10.000 km²)
NOMES_ORIG = ["PREC", "GATMP", "DTMPG", "WINMOV", "SOLRAD", "PETINP", "DEP_N", "FERTAG_N",
              "FERTDEV_N", "FIX_N", "HUMAN_N", "LVST_N", "UPTAKE_N", "SURPLUS_N"]
NOMES_NOVOS = ["Q_TOT", "Q_RAP_LH", "Q_BAS_LH", "Q_RAP_IH", "Q_BAS_IH", "Q_MARCA", "NLOAD"]
TOL = 1e-3
# ---------------------------------------------------------------------


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"[ERRO] Pasta de saída já existe e não está vazia: {SAIDA}")
    entradas = [PICKLE, META_IN, UH, TAB01, MERIT, TAB04, LSTM, VO5_SCRIPT]
    for p_ in entradas:
        if not os.path.exists(p_):
            sys.exit(f"[ERRO] Arquivo não encontrado: {p_}")
    os.makedirs(SAIDA, exist_ok=True)
    log = []

    def p(m=""):
        print(m, flush=True)
        log.append(str(m))

    p(f"qm_06_pickle_vazao_mhpi.py — {datetime.now().isoformat(timespec='seconds')}")

    # Funções de partição do vo_05 (mesmo código, importado)
    spec = importlib.util.spec_from_file_location("vo05", VO5_SCRIPT)
    vo05 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vo05)
    p(f"Partição: funções de {os.path.basename(VO5_SCRIPT)} (LH a={vo05.LH_A}, {vo05.LH_PASSADAS} "
      f"passadas, reflexão {vo05.LH_REFLEXAO} d; IH N={vo05.IH_N}, f={vo05.IH_F})")

    # ── 1. Composição de Q_TOT ──
    uh, merit = np.load(UH), np.load(MERIT)
    nb, nt = uh.shape
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")
    i0 = datas.get_loc(pd.Timestamp(INICIO_VALIDO))
    lstm_raw = np.load(LSTM)[:, :, 0].T
    assert i0 + lstm_raw.shape[1] == nt, "alinhamento da LSTM"
    lstm = np.full((nb, nt), np.nan, dtype=np.float32)
    lstm[:, i0:] = np.maximum(lstm_raw, 0.0)
    n_lstm_neg = int((lstm_raw < 0).sum())
    del lstm_raw

    t1, t4 = pd.read_csv(TAB01), pd.read_csv(TAB04)
    assert (t1["idx"].values == np.arange(nb)).all() and (t4["idx"].values == np.arange(nb)).all()
    fonte = np.full(nb, "LSTM", dtype=object)
    usa_uh = t1["no_produto"].eq("s").values
    usa_merit = (t4["selecionada"].eq("s") & (t4["WSHDBDSqKM"] > AREA_MIN_MERIT)).values
    assert not (usa_uh & usa_merit).any()
    fonte[usa_uh], fonte[usa_merit] = "UH", "MERIT"
    p(f"Bacias: UH {usa_uh.sum()}, MERIT (> {AREA_MIN_MERIT:,.0f} km²) {usa_merit.sum()}, "
      f"só LSTM {(fonte == 'LSTM').sum()}")

    q = np.full((nb, nt), np.nan, dtype=np.float32)
    marca = np.full((nb, nt), 3, dtype=np.uint8)
    for sel, serie, cod in ((usa_uh, uh, 0), (usa_merit, merit, 1)):
        ok = sel[:, None] & np.isfinite(serie)
        q[ok], marca[ok] = serie[ok], cod
    falta = ~np.isfinite(q) & np.isfinite(lstm)
    q[falta], marca[falta] = lstm[falta], 2
    del uh, merit
    if not np.all(np.isfinite(q[:, i0:])):
        sys.exit("[ERRO] Q_TOT com NaN a partir de 1980-12-31.")
    if np.any(q[:, i0:] < 0):
        sys.exit("[ERRO] Q_TOT negativa.")
    v = slice(i0, None)
    for cod, rot in ((0, "UH"), (1, "MERIT"), (2, "LSTM")):
        p(f"  dias-bacia (desde {INICIO_VALIDO}) marca {cod} {rot}: {int((marca[:, v] == cod).sum()):,}")
    for nome, sel in (("UH", usa_uh), ("MERIT", usa_merit)):
        m2 = (marca[sel][:, v] == 2)
        p(f"  bacias {nome}: dias completados pela LSTM por bacia: mediana {np.median(m2.sum(1)):.0f}, "
          f"máx {m2.sum(1).max()} (2021–2023 = 1.095 dias)")
    p(f"  LSTM negativa → 0: {n_lstm_neg:,} dias-bacia")
    np.save(os.path.join(SAIDA, "q_tot_mm_dia.npy"), q)
    np.save(os.path.join(SAIDA, "q_marca.npy"), marca)

    # ── 2. Partição (vo_05) ──
    Q = q[:, i0:].astype(np.float64)
    p("Partição LH ...")
    bl = vo05.filtro_lh(Q)
    p("Partição IH ...")
    bi = np.vstack([vo05.filtro_ih(Q[i]) for i in range(nb)])
    assert np.all(np.isfinite(bl)) and np.all(bl >= -1e-9) and np.all(bl <= Q + 1e-9), "LH fora de [0, Q]"
    m = np.isfinite(bi)
    assert np.all(bi[m] >= 0) and np.all(bi[m] <= Q[m] + 1e-9), "IH fora de [0, Q]"

    def completa(x):
        out = np.full((nb, nt), np.nan, dtype=np.float32)
        out[:, i0:] = x
        return out

    base_lh, rap_lh = completa(bl), completa(Q - bl)
    base_ih0, rap_ih0 = completa(bi), completa(Q - bi)
    falta_ih = np.isnan(base_ih0) & np.isfinite(base_lh)
    base_ih = np.where(falta_ih, base_lh, base_ih0).astype(np.float32)
    rap_ih = np.where(falta_ih, rap_lh, rap_ih0).astype(np.float32)
    bfi = bl.sum(1) / Q.sum(1)
    del Q, bl, bi, base_ih0, rap_ih0
    gc.collect()
    err = {k: float(np.nanmax(np.abs(r[:, v] + b[:, v] - q[:, v])))
           for k, (r, b) in {"LH": (rap_lh, base_lh), "IH": (rap_ih, base_ih)}.items()}
    if max(err.values()) > TOL:
        sys.exit(f"[ERRO] rápido + base ≠ total: {err}")
    p(f"Conferência rápido+base−total: LH {err['LH']:.2e}, IH {err['IH']:.2e} mm/dia; "
      f"IH pontas → LH: {int(falta_ih.sum()):,} dias-bacia")
    p(f"BFI LH (desde {INICIO_VALIDO}): mediana {np.median(bfi):.3f}; p10 {np.quantile(bfi, .1):.3f}; "
      f"p90 {np.quantile(bfi, .9):.3f}")

    # ── 3. Pickle ──
    with open(META_IN, encoding="utf-8") as f:
        meta_in = json.load(f)
    if list(meta_in["forcings"]["variaveis"]) != NOMES_ORIG:
        sys.exit("[ERRO] ordem das forçantes do pickle original difere da esperada.")
    with open(PICKLE, "rb") as f:
        forc, target, attr = pickle.load(f)
    assert forc.shape == (nb, nt, len(NOMES_ORIG))
    # Preenche um array já alocado (evita o pico de memória de np.concatenate)
    n0 = len(NOMES_ORIG)
    forc_qm = np.empty((nb, nt, n0 + len(NOMES_NOVOS)), dtype=np.float32)
    forc_qm[:, :, :n0] = forc
    forc_qm[:, :, n0 + 6] = np.maximum(forc[:, :, NOMES_ORIG.index("SURPLUS_N")], 0.0)
    del forc
    gc.collect()
    for k, arr in enumerate([q, rap_lh, base_lh, rap_ih, base_ih, marca.astype(np.float32)]):
        forc_qm[:, :, n0 + k] = arr
    del rap_lh, base_lh, rap_ih, base_ih
    gc.collect()

    tgt = target.copy()
    no3 = tgt[:, :, 1]
    tem = np.isfinite(no3)
    q0, qnan = tem & (q == 0), tem & ~np.isfinite(q)
    no3[q0 | qnan] = np.nan
    tgt[:, :, 1] = no3
    p(f"NO3: {int(tem.sum()):,} amostras; NaN por vazão 0: {int(q0.sum()):,}; por vazão ausente: "
      f"{int(qnan.sum()):,}; restam {int(np.isfinite(no3).sum()):,}")
    for cod, rot in ((0, "UH"), (1, "MERIT"), (2, "LSTM")):
        p(f"   NO3 restante em dias de vazão {rot}: {int((np.isfinite(no3) & (marca == cod)).sum()):,}")
    if not np.array_equal(np.nan_to_num(tgt[:, :, 0], nan=-999), np.nan_to_num(target[:, :, 0], nan=-999)):
        sys.exit("[ERRO] q_mm_dia do alvo foi alterada.")

    out = os.path.join(SAIDA, "iwand_nitrogen_qm.pkl")
    with open(out, "wb") as f:
        pickle.dump((forc_qm, tgt.astype(np.float32), attr), f, protocol=4)
    p(f"Gravado: {out} ({os.path.getsize(out):,} bytes); forcings {forc_qm.shape}")

    pd.DataFrame({"idx": np.arange(nb), "Gauge-ID": t1["Gauge-ID"], "fonte_q": fonte,
                  "WSHDBDSqKM": t4["WSHDBDSqKM"],
                  "dias_uh": (marca == 0).sum(1), "dias_merit": (marca == 1).sum(1),
                  "dias_lstm": (marca == 2).sum(1), "BFI_LH": bfi}) \
        .to_csv(os.path.join(SAIDA, "qm_06_por_bacia.csv"), index=False)

    meta = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "decisao": "D34; composição UH(680) + MERIT>10k (53) + LSTM nas demais e lacunas (usuário, 2026-11-28)",
        "script": "scripts/qm_06_pickle_vazao_mhpi.py",
        "formato": "igual ao vo_06 (iwand_nitrogen_vo.pkl)",
        "forcings": {"variaveis": NOMES_ORIG + NOMES_NOVOS, "forma": list(forc_qm.shape),
                     "Q_MARCA": "0 δHBV2.0UH (posto), 1 δHBV2.0dMC (rede MERIT), 2 LSTM vo_02, 3 sem valor",
                     "nan_novas": f"Q_RAP_*/Q_BAS_* = NaN antes de {INICIO_VALIDO}; usar períodos a partir de 1981-01-01"},
        "target": {"q_mm_dia": "observada, sem mudança", "no3_nan_vazao_zero": int(q0.sum()),
                   "no3_nan_vazao_ausente": int(qnan.sum()), "no3_restante": int(np.isfinite(no3).sum())},
        "bacias": {"UH": int(usa_uh.sum()), "MERIT": int(usa_merit.sum()), "LSTM": int((fonte == "LSTM").sum())},
        "lstm_negativa_zerada": n_lstm_neg,
        "ih_pontas_preenchidas_com_lh": int(falta_ih.sum()),
        "sha256": {"pickle_original": sha256(PICKLE), "uh": sha256(UH), "merit": sha256(MERIT),
                   "lstm": sha256(LSTM), "pickle_qm": sha256(out)},
    }
    with open(os.path.join(SAIDA, "qm_06_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(SAIDA, "qm_06_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    p("CONCLUIDO")


if __name__ == "__main__":
    main()
