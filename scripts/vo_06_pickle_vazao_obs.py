r"""
vo_06_pickle_vazao_obs.py — Projeto dHSPF, frente "vazão observada como entrada"
(passo 4, decisão D33-5 em claude/dhspf_decisoes.md; 2026-11-24)

Monta um pickle DERIVADO para o dMG (IwandLoader), sem alterar o pickle original:
  forcings [911, 16071, 21] = as 14 originais (mesma ordem) +
     14 Q_TOT     vazão preenchida (vo_03; D30), mm/dia
     15 Q_RAP_LH  componente rápida, Lyne-Hollick (vo_05; D31), mm/dia
     16 Q_BAS_LH  componente de base, Lyne-Hollick, mm/dia
     17 Q_RAP_IH  componente rápida, IH (sensibilidade), mm/dia
     18 Q_BAS_IH  componente de base, IH, mm/dia
     19 Q_MARCA   origem da vazão: 0 obs., 1 interpolada, 2 LSTM, 3 sem valor (float)
     20 NLOAD     max(SURPLUS_N, 0), kg-N/ha/dia (D33-2)
  target [911, 16071, 2] = [q_mm_dia, NO3_mgNL] como no original, exceto:
     NO3 -> NaN nos dias com Q_TOT = 0 (concentração indefinida) e nos dias sem Q_TOT.
  attributes = original (sem mudança).

Valores ausentes nas forçantes novas (documentados, não inventados):
  - 1980-01-01..1980-12-30: Q_RAP_*/Q_BAS_* = NaN (a partição começa em 1980-12-31) e
    Q_TOT só tem os dias observados/interpolados (sem LSTM, D30). Os configs devem usar
    períodos que começam em 1981-01-01 ou depois (o loader só lê o período pedido).
  - IH sem base antes do 1º e depois do último ponto de virada (pontas da série): os dias
    são preenchidos com a partição LH do mesmo dia (contagem registrada nos metadados).

SOMENTE LEITURA das entradas; saída numa pasta nova (recusa sobrescrever).
Entradas:
  dados/02_modelo_input/iwand_nitrogen.pkl, metadados_pickle.json
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/q_preenchida_mm_dia.npy, q_marca.npy
  modelo/saidas/n_vazao_obs/vo_05_particao/{base,rapido}_{lh,ih}_mm_dia.npy
Saídas (modelo/saidas/n_vazao_obs/vo_06_pickle/):
  iwand_nitrogen_vo.pkl, vo_06_metadados.json, vo_06_resumo.txt

Rodar no PC (precisa de ~3 GB de RAM livre):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\vo_06_pickle_vazao_obs.py
"""

import hashlib
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
META_IN = os.path.join(RAIZ, "dados", "02_modelo_input", "metadados_pickle.json")
VO3 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_03_vazao_preenchida")
VO5 = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_05_particao")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_06_pickle")
INICIO_DADOS = "1980-01-01"
INICIO_VALIDO = "1980-12-31"
NOMES_ORIG = ["PREC", "GATMP", "DTMPG", "WINMOV", "SOLRAD", "PETINP", "DEP_N", "FERTAG_N",
              "FERTDEV_N", "FIX_N", "HUMAN_N", "LVST_N", "UPTAKE_N", "SURPLUS_N"]
NOMES_NOVOS = ["Q_TOT", "Q_RAP_LH", "Q_BAS_LH", "Q_RAP_IH", "Q_BAS_IH", "Q_MARCA", "NLOAD"]
TOL = 1e-3   # mm/dia, conferência rápido + base = total (float32)
# ---------------------------------------------------------


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    arqs = {"q": os.path.join(VO3, "q_preenchida_mm_dia.npy"), "marca": os.path.join(VO3, "q_marca.npy"),
            "base_lh": os.path.join(VO5, "base_lh_mm_dia.npy"), "rap_lh": os.path.join(VO5, "rapido_lh_mm_dia.npy"),
            "base_ih": os.path.join(VO5, "base_ih_mm_dia.npy"), "rap_ih": os.path.join(VO5, "rapido_ih_mm_dia.npy")}
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"[ERRO] Pasta de saída já existe e não está vazia: {SAIDA}")
    for p in [PICKLE, META_IN, *arqs.values()]:
        if not os.path.exists(p):
            sys.exit(f"[ERRO] Arquivo não encontrado: {p}")
    os.makedirs(SAIDA, exist_ok=True)
    log = []

    def p(m=""):
        print(m, flush=True)
        log.append(m)

    p(f"vo_06_pickle_vazao_obs.py — {datetime.now().isoformat(timespec='seconds')}")
    with open(META_IN, encoding="utf-8") as f:
        meta_in = json.load(f)
    nomes_meta = meta_in.get("forcings", {}).get("variaveis") if isinstance(meta_in.get("forcings"), dict) else None
    if nomes_meta is not None and list(nomes_meta) != NOMES_ORIG:
        sys.exit(f"[ERRO] Ordem das forçantes no metadados difere da esperada: {nomes_meta}")

    with open(PICKLE, "rb") as f:
        forc, target, attr = pickle.load(f)
    nb, nt, nf = forc.shape
    if nf != len(NOMES_ORIG):
        sys.exit(f"[ERRO] Pickle com {nf} forçantes; esperado {len(NOMES_ORIG)}.")
    p(f"Pickle original: forcings {forc.shape}, target {target.shape}, attributes {attr.shape}")

    a = {k: np.load(v) for k, v in arqs.items()}
    for k, v in a.items():
        if v.shape != (nb, nt):
            sys.exit(f"[ERRO] {k} com forma {v.shape}; esperado {(nb, nt)}.")
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")
    i0 = datas.get_loc(pd.Timestamp(INICIO_VALIDO))

    q = a["q"].astype(np.float32)
    marca = a["marca"]
    # IH: pontas sem base -> LH do mesmo dia
    falta_ih = np.isnan(a["base_ih"]) & np.isfinite(a["base_lh"])
    base_ih = np.where(falta_ih, a["base_lh"], a["base_ih"]).astype(np.float32)
    rap_ih = np.where(falta_ih, a["rap_lh"], a["rap_ih"]).astype(np.float32)
    nload = np.maximum(forc[:, :, NOMES_ORIG.index("SURPLUS_N")], 0.0).astype(np.float32)

    # conferências
    v = slice(i0, None)
    err = {}
    for nome, (r, b) in {"LH": (a["rap_lh"], a["base_lh"]), "IH": (rap_ih, base_ih)}.items():
        err[nome] = float(np.nanmax(np.abs(r[:, v] + b[:, v] - q[:, v])))
        if not err[nome] <= TOL:
            sys.exit(f"[ERRO] rápido + base ≠ total ({nome}): máx {err[nome]:.3g} mm/dia")
    for k in ("q", "base_lh", "rap_lh"):
        if not np.all(np.isfinite(a[k][:, v])):
            sys.exit(f"[ERRO] {k} com NaN a partir de {INICIO_VALIDO}.")
    if not np.all(np.isfinite(base_ih[:, v])):
        sys.exit("[ERRO] base IH com NaN após preencher pontas.")
    obs = marca == 0
    dif_obs = float(np.nanmax(np.abs(q[obs] - target[:, :, 0][obs])))
    if dif_obs > 1e-5:
        sys.exit(f"[ERRO] Q_TOT difere da vazão observada do pickle nos dias observados: {dif_obs}")
    p(f"Conferências: rápido+base−total máx LH {err['LH']:.2e}, IH {err['IH']:.2e} mm/dia; "
      f"Q_TOT = vazão observada nos dias marca 0 (máx dif {dif_obs:.1e})")

    # forçantes novas
    novas = np.stack([q, a["rap_lh"].astype(np.float32), a["base_lh"].astype(np.float32),
                      rap_ih, base_ih, marca.astype(np.float32), nload], axis=-1)
    forc_vo = np.concatenate([forc, novas], axis=-1)
    del novas

    # alvo: NO3 -> NaN onde Q_TOT = 0 ou ausente
    tgt = target.copy()
    no3 = tgt[:, :, 1]
    tem = np.isfinite(no3)
    q0 = tem & (q == 0)
    qnan = tem & ~np.isfinite(q)
    no3[q0 | qnan] = np.nan
    tgt[:, :, 1] = no3
    p(f"NO3: {int(tem.sum()):,} amostras; NaN por vazão 0: {int(q0.sum()):,} "
      f"(em {int(q0.any(axis=1).sum())} bacias); NaN por vazão ausente (1980): {int(qnan.sum()):,}; "
      f"restam {int(np.isfinite(no3).sum()):,}")
    for k_m, rot in ((0, "observada"), (1, "interpolada"), (2, "LSTM")):
        p(f"   NO3 restante em dias de vazão {rot}: {int((np.isfinite(no3) & (marca == k_m)).sum()):,}")
    p(f"IH: dias de ponta preenchidos com LH: {int(falta_ih.sum()):,}")
    p(f"NLOAD: dias-bacia com SURPLUS_N < 0 (→ 0): {int((forc[:, :, 13] < 0).sum()):,}")

    out = os.path.join(SAIDA, "iwand_nitrogen_vo.pkl")
    with open(out, "wb") as f:
        pickle.dump((forc_vo.astype(np.float32), tgt.astype(np.float32), attr), f, protocol=4)
    p(f"Gravado: {out} ({os.path.getsize(out):,} bytes); forcings {forc_vo.shape}")

    meta = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"), "decisao": "D33-5",
        "script": "scripts/vo_06_pickle_vazao_obs.py",
        "forcings": {"variaveis": NOMES_ORIG + NOMES_NOVOS, "forma": list(forc_vo.shape),
                     "unidades_novas": {"Q_*": "mm/dia", "Q_MARCA": "0 obs, 1 interp, 2 LSTM, 3 sem valor",
                                        "NLOAD": "kg-N/ha/dia = max(SURPLUS_N, 0)"},
                     "nan_novas": f"Q_RAP_*/Q_BAS_* = NaN antes de {INICIO_VALIDO}; Q_TOT só observada/interpolada em 1980; usar períodos a partir de 1981-01-01"},
        "target": {"variaveis": ["q_mm_dia", "NO3_mgNL"],
                   "no3_nan_vazao_zero": int(q0.sum()), "no3_nan_vazao_ausente": int(qnan.sum()),
                   "no3_restante": int(np.isfinite(no3).sum())},
        "ih_pontas_preenchidas_com_lh": int(falta_ih.sum()),
        "sha256": {"pickle_original": sha256(PICKLE), **{k: sha256(v) for k, v in arqs.items()},
                   "pickle_vo": sha256(out)},
    }
    with open(os.path.join(SAIDA, "vo_06_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(os.path.join(SAIDA, "vo_06_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    p("CONCLUIDO")


if __name__ == "__main__":
    main()
