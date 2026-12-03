r"""
vo_05_particao_rapido_base.py — Projeto dHSPF, frente "vazão observada como entrada"
(passo 3, decisão D31 em claude/dhspf_decisoes.md; 2026-11-24)

Gera a partição diária da vazão preenchida (vo_03, D30) em componente de BASE e RÁPIDA:
  principal     : Lyne-Hollick (LH), a = 0,925, 3 passadas (ida, volta, ida), reflexão de
                  30 dias no início e no fim (padrão de Ladson et al. 2013), valor inicial de
                  cada passada = vazão (rápido inicial = 0), rápido limitado a [0, Q].
  sensibilidade : Institute of Hydrology (IH), blocos contínuos de 5 dias, f = 0,9,
                  interpolação log-linear entre pontos de virada, base = min(interp., Q),
                  piso 1e-4 mm/d antes do log; NaN antes do 1º e depois do último ponto de virada.
Ambos rodam de 1980-12-31 (1º dia da LSTM) a 2023-12-31; 1980-01-01..1980-12-30 = NaN.
A partição é calculada sobre a série inteira (observada + interpolada + LSTM); a marca do
vo_03 continua valendo para saber de onde veio cada dia.

Fontes das fórmulas: claude/dhspf_avaliacao_vazao_obs.md (passo 0 e passo 3).
Ponto a verificar: valor de a recomendado por Ladson et al. (2013) (0,925 × 0,98).

SOMENTE LEITURA das entradas; saídas numa pasta nova (recusa sobrescrever).
Entradas:
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/q_preenchida_mm_dia.npy, q_marca.npy
Saídas (modelo/saidas/n_vazao_obs/vo_05_particao/):
  base_lh_mm_dia.npy, rapido_lh_mm_dia.npy   float32 [911, 16071]
  base_ih_mm_dia.npy, rapido_ih_mm_dia.npy   float32 [911, 16071]
  vo_05_por_bacia.csv (BFI por filtro: todos os dias e só observados), vo_05_metadados.json, vo_05_resumo.txt

Rodar no PC:  cd C:\Users\Ivan\Desktop\HSPF  &&  python scripts\vo_05_particao_rapido_base.py
"""

import hashlib
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos e parâmetros (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VO3 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_03_vazao_preenchida")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_05_particao")
INICIO_DADOS = "1980-01-01"
INICIO_VALIDO = "1980-12-31"
LH_A, LH_PASSADAS, LH_REFLEXAO = 0.925, 3, 30
IH_N, IH_F, Q_PISO = 5, 0.9, 1e-4
# ---------------------------------------------------------------------


def filtro_lh(Q, a=LH_A, passadas=LH_PASSADAS, r=LH_REFLEXAO):
    """Q: [bacia, dia] sem NaN. Lyne-Hollick com reflexão de r dias (Ladson et al. 2013)."""
    Q = Q.astype(np.float64)
    if r > 0:
        y = np.concatenate([Q[:, r:0:-1], Q, Q[:, -2:-r - 2:-1]], axis=1)
    else:
        y = Q.copy()
    for p in range(passadas):
        if p % 2 == 1:
            y = y[:, ::-1]
        quick = np.zeros(y.shape[0])
        base = np.empty_like(y)
        base[:, 0] = y[:, 0]
        for k in range(1, y.shape[1]):
            quick = a * quick + 0.5 * (1 + a) * (y[:, k] - y[:, k - 1])
            quick = np.clip(quick, 0.0, y[:, k])
            base[:, k] = y[:, k] - quick
        y = base[:, ::-1] if p % 2 == 1 else base
    return y[:, r:r + Q.shape[1]] if r > 0 else y


def filtro_ih(q, n=IH_N, f=IH_F, piso=Q_PISO):
    nt = q.size
    nb = nt // n
    pos = np.argmin(q[:nb * n].reshape(nb, n), axis=1) + np.arange(nb) * n
    mins = q[pos]
    tp = np.zeros(nb, dtype=bool)
    if nb >= 3:
        tp[1:-1] = f * mins[1:-1] <= np.minimum(mins[:-2], mins[2:])
    base = np.full(nt, np.nan)
    pt = pos[tp]
    if pt.size >= 2:
        x = np.arange(pt[0], pt[-1] + 1)
        base[x] = np.minimum(np.exp(np.interp(x, pt, np.log(np.maximum(q[pt], piso)))), q[x])
    return base


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    fq, fm = os.path.join(VO3, "q_preenchida_mm_dia.npy"), os.path.join(VO3, "q_marca.npy")
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"[ERRO] Pasta de saída já existe e não está vazia: {SAIDA}")
    for p in (fq, fm):
        if not os.path.exists(p):
            sys.exit(f"[ERRO] Arquivo não encontrado: {p}")
    os.makedirs(SAIDA, exist_ok=True)
    log = []

    def p(m=""):
        print(m, flush=True)
        log.append(m)

    p(f"vo_05_particao_rapido_base.py — {datetime.now().isoformat(timespec='seconds')}")
    q = np.load(fq).astype(np.float64)
    marca = np.load(fm)
    nb, nt = q.shape
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")
    i0 = datas.get_loc(pd.Timestamp(INICIO_VALIDO))
    Q = q[:, i0:]
    if not np.all(np.isfinite(Q)) or np.any(Q < 0):
        sys.exit("[ERRO] série preenchida com NaN ou negativo a partir de 1980-12-31.")

    p(f"LH: a={LH_A}, passadas={LH_PASSADAS}, reflexão={LH_REFLEXAO} d ...")
    bl = filtro_lh(Q)
    p(f"IH: N={IH_N}, f={IH_F}, piso={Q_PISO} ...")
    bi = np.vstack([filtro_ih(Q[i]) for i in range(nb)])

    # checagens
    assert np.all(np.isfinite(bl)), "LH com valor não finito"
    assert np.all(bl >= -1e-9) and np.all(bl <= Q + 1e-9), "LH fora de [0, Q]"
    m = np.isfinite(bi)
    assert np.all(bi[m] >= 0) and np.all(bi[m] <= Q[m] + 1e-9), "IH fora de [0, Q]"

    def completa(x):
        out = np.full((nb, nt), np.nan, dtype=np.float32)
        out[:, i0:] = x
        return out

    base_lh, base_ih = completa(bl), completa(bi)
    rap_lh, rap_ih = completa(Q - bl), completa(Q - bi)
    for nome, arr in (("base_lh", base_lh), ("rapido_lh", rap_lh), ("base_ih", base_ih),
                      ("rapido_ih", rap_ih)):
        np.save(os.path.join(SAIDA, f"{nome}_mm_dia.npy"), arr)

    obs = marca[:, i0:] == 0
    linhas = []
    for i in range(nb):
        lin = {"idx": i}
        for nome, b in (("LH", bl[i]), ("IH", bi[i])):
            for rot, sel in (("tudo", np.ones(Q.shape[1], bool)), ("obs", obs[i])):
                mm = sel & np.isfinite(b)
                s = Q[i][mm].sum()
                lin[f"BFI_{nome}_{rot}"] = float(b[mm].sum() / s) if mm.any() and s > 0 else np.nan
        lin["dias_nan_IH"] = int((~np.isfinite(bi[i])).sum())
        linhas.append(lin)
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(SAIDA, "vo_05_por_bacia.csv"), index=False)

    for c in ("BFI_LH_tudo", "BFI_LH_obs", "BFI_IH_tudo", "BFI_IH_obs"):
        x = df[c]
        p(f"{c}: mediana {x.median():.3f}; p10 {x.quantile(.1):.3f}; p90 {x.quantile(.9):.3f}")
    p(f"IH: dias sem base (pontas) por bacia: mediana {df['dias_nan_IH'].median():.0f}; "
      f"máx {df['dias_nan_IH'].max()}")

    meta = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"), "decisao": "D31",
        "script": "scripts/vo_05_particao_rapido_base.py",
        "forma": [nb, nt], "dimensoes": ["bacia (idx do pickle)", "dia"],
        "calendario": [str(datas[0].date()), str(datas[-1].date())],
        "valido_desde": INICIO_VALIDO, "unidade": "mm/dia",
        "principal": {"filtro": "Lyne-Hollick", "a": LH_A, "passadas": LH_PASSADAS,
                      "reflexao_dias": LH_REFLEXAO},
        "sensibilidade": {"filtro": "Institute of Hydrology", "N": IH_N, "f": IH_F,
                          "interpolacao": "log-linear", "piso_mm_dia": Q_PISO},
        "entrada": {"q_preenchida": fq, "sha256": sha256(fq), "marca": fm},
    }
    with open(os.path.join(SAIDA, "vo_05_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    p(f"Saídas em: {SAIDA}")
    with open(os.path.join(SAIDA, "vo_05_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    p("CONCLUIDO")


if __name__ == "__main__":
    main()
