r"""
vo_03_montar_vazao_preenchida.py — Projeto dHSPF, frente "vazão observada como entrada"
(passo 2, decisão D30 em claude/dhspf_decisoes.md; 2026-11-23)

Monta a série diária de vazão "observada preenchida" para as 911 bacias do IWAND:
  1. dias com vazão observada (target[...,0] do pickle) -> mantidos;            marca 0
  2. lacunas INTERNAS de até MAX_INTERP dias            -> interpolação linear;  marca 1
  3. demais dias sem vazão                              -> LSTM (vo_02);          marca 2
  4. dias sem vazão e sem LSTM (aquecimento de 1980)    -> NaN;                   marca 3
Valores negativos da LSTM são trocados por 0 (contagem registrada).

NÃO altera o pickle nem os arquivos do pipeline de dados (o modelo só lê dados\).

Alinhamento da LSTM (verificado em 2026-11-23): o dMG retira 365 dias de aquecimento de
uma simulação iniciada em 1980-01-01; como 1980 tem 366 dias, o 1º dia simulado é
1980-12-31 (15.706 dias até 2023-12-31). Conferência: com esse alinhamento o NSE mediano
em 2008–2017 reproduz o teste da D25 (0,730) e a correlação com aquela simulação é 1,0.
O script repete a conferência do NSE (dias observados, 2008–2017) e aborta se a mediana
ficar abaixo de NSE_MIN.

Entradas (só leitura):
  dados/02_modelo_input/iwand_nitrogen.pkl
  modelo/saidas/n_vazao_obs/vo_02_sim_lstm_ep300/sim/streamflow.npy   [15706, 911, 1]
Saídas (pasta nova; recusa sobrescrever):
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/q_preenchida_mm_dia.npy  float32 [911, 16071]
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/q_marca.npy              uint8   [911, 16071]
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/vo_03_por_bacia.csv
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/vo_03_metadados.json
  modelo/saidas/n_vazao_obs/vo_03_vazao_preenchida/vo_03_resumo.txt
Ordem das bacias = pickle (idx 0..910); calendário 1980-01-01..2023-12-31.

Rodar no PC (dmgb_cuda ou dhspf-dados):
  cd C:\Users\Ivan\Desktop\HSPF
  python scripts\vo_03_montar_vazao_preenchida.py
"""

import hashlib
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
LSTM = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_02_sim_lstm_ep300", "sim",
                    "streamflow.npy")
SAIDA = os.path.join(RAIZ, "modelo", "saidas", "n_vazao_obs", "vo_03_vazao_preenchida")
INICIO_DADOS = "1980-01-01"
INICIO_LSTM = "1980-12-31"      # ver "Alinhamento" no cabeçalho
MAX_INTERP = 7                  # D30: lacunas internas de até 7 dias -> interpolação
NSE_MIN = 0.70                  # conferência de alinhamento (mediana 2008–2017)
TESTE = ("2008-01-01", "2017-12-31")
# ---------------------------------------------------------------------


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def preencher_bacia(q_obs, q_lstm, max_interp):
    """q_obs, q_lstm: 1-D float64 do mesmo tamanho (NaN onde ausente). Devolve (q, marca)."""
    n = q_obs.size
    q = q_obs.copy()
    marca = np.full(n, 3, dtype=np.uint8)
    ok = np.isfinite(q_obs)
    marca[ok] = 0
    idx = np.flatnonzero(ok)
    if idx.size >= 2:
        # lacunas internas: entre dois dias observados consecutivos no índice
        saltos = np.diff(idx) - 1
        for k in np.flatnonzero((saltos >= 1) & (saltos <= max_interp)):
            a, b = idx[k], idx[k + 1]
            x = np.arange(a + 1, b)
            q[x] = q_obs[a] + (q_obs[b] - q_obs[a]) * (x - a) / (b - a)
            marca[x] = 1
    falta = marca == 3
    usa = falta & np.isfinite(q_lstm)
    q[usa] = q_lstm[usa]
    marca[usa] = 2
    return q, marca


def nse(p, o):
    m = np.isfinite(p) & np.isfinite(o)
    if m.sum() < 30:
        return np.nan
    oo = o[m]
    den = ((oo - oo.mean()) ** 2).sum()
    return np.nan if den == 0 else 1 - ((p[m] - oo) ** 2).sum() / den


def main():
    if os.path.exists(SAIDA) and os.listdir(SAIDA):
        sys.exit(f"[ERRO] Pasta de saída já existe e não está vazia: {SAIDA}")
    for p in (PICKLE, LSTM):
        if not os.path.exists(p):
            sys.exit(f"[ERRO] Arquivo não encontrado: {p}")
    os.makedirs(SAIDA, exist_ok=True)
    log = []

    def p(m=""):
        print(m)
        log.append(m)

    p(f"vo_03_montar_vazao_preenchida.py — {datetime.now().isoformat(timespec='seconds')}")
    with open(PICKLE, "rb") as f:
        _fo, target, _at = pickle.load(f)
    del _fo, _at
    nb, nt, _ = target.shape
    q_obs = target[:, :, 0].astype(np.float64)          # [bacia, dia]
    no3 = np.isfinite(target[:, :, 1])
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")

    lstm = np.load(LSTM)
    if lstm.ndim == 3:
        lstm = lstm[..., 0]
    if lstm.shape[1] != nb:
        sys.exit(f"[ERRO] LSTM com {lstm.shape[1]} bacias; pickle com {nb}.")
    i_ini = datas.get_loc(pd.Timestamp(INICIO_LSTM))
    if i_ini + lstm.shape[0] != nt:
        sys.exit(f"[ERRO] LSTM com {lstm.shape[0]} dias a partir de {INICIO_LSTM} não termina "
                 f"em {datas[-1].date()}.")
    q_lstm = np.full((nb, nt), np.nan)
    q_lstm[:, i_ini:] = lstm.T.astype(np.float64)
    n_neg = int((q_lstm < 0).sum())
    b_neg = int((q_lstm < 0).any(axis=1).sum())
    p(f"LSTM: {lstm.shape} desde {INICIO_LSTM}; negativos {n_neg:,} dias em {b_neg} bacias "
      f"(mín {np.nanmin(q_lstm):.4f}) -> 0")
    q_lstm = np.where(q_lstm < 0, 0.0, q_lstm)

    # Conferência de alinhamento: NSE da LSTM nos dias observados do teste
    a, b = datas.get_loc(pd.Timestamp(TESTE[0])), datas.get_loc(pd.Timestamp(TESTE[1])) + 1
    nse_t = np.array([nse(q_lstm[i, a:b], q_obs[i, a:b]) for i in range(nb)])
    med = float(np.nanmedian(nse_t))
    p(f"Conferência: NSE mediano da LSTM em {TESTE[0]}..{TESTE[1]} = {med:.3f} "
      f"({int(np.isfinite(nse_t).sum())} bacias finitas; D25 = 0,732)")
    if not med >= NSE_MIN:
        sys.exit(f"[ERRO] NSE mediano {med:.3f} < {NSE_MIN}: verificar alinhamento da LSTM.")

    q = np.empty((nb, nt), dtype=np.float32)
    marca = np.empty((nb, nt), dtype=np.uint8)
    linhas = []
    for i in range(nb):
        qi, mi = preencher_bacia(q_obs[i], q_lstm[i], MAX_INTERP)
        q[i], marca[i] = qi, mi
        obs = mi == 0
        lin = {"idx": i}
        for k, nome in enumerate(["obs", "interp", "lstm", "nan"]):
            lin[f"dias_{nome}"] = int((mi == k).sum())
            lin[f"no3_{nome}"] = int((no3[i] & (mi == k)).sum())
        # razão só nos dias observados com LSTM disponível (a partir de INICIO_LSTM);
        # corrigido em 2026-11-23: a 1ª versão incluía 1980 e dava NaN em 579 bacias
        obs_l = obs & np.isfinite(q_lstm[i])
        mo = q_obs[i][obs_l].mean() if obs_l.any() else np.nan
        ml = q_lstm[i][obs_l].mean() if obs_l.any() else np.nan
        lin["razao_media_lstm_obs"] = float(ml / mo) if (obs_l.any() and mo > 0) else np.nan
        lin["nse_lstm_teste"] = float(nse_t[i])
        linhas.append(lin)
    df = pd.DataFrame(linhas)

    # Checagens
    assert np.array_equal(q[marca == 0], q_obs[marca == 0].astype(np.float32)), "observada alterada"
    assert np.all(np.isfinite(q[marca != 3])), "valor não finito fora da marca 3"
    assert np.all(q[marca != 3] >= 0), "valor negativo na série preenchida"
    assert np.all(np.isnan(q[marca == 3])), "marca 3 com valor"

    np.save(os.path.join(SAIDA, "q_preenchida_mm_dia.npy"), q)
    np.save(os.path.join(SAIDA, "q_marca.npy"), marca)
    df.to_csv(os.path.join(SAIDA, "vo_03_por_bacia.csv"), index=False)

    tot = {k: int((marca == j).sum()) for j, k in enumerate(["obs", "interp", "lstm", "nan"])}
    tno3 = {k: int((no3 & (marca == j)).sum()) for j, k in enumerate(["obs", "interp", "lstm", "nan"])}
    p(f"Dias (bacia-dia): {tot}")
    p(f"Amostras de NO3 por marca: {tno3} (total {int(no3.sum()):,})")
    p(f"Dias NaN (marca 3) fora de 1980: {int((marca[:, i_ini:] == 3).sum())}")
    r = df["razao_media_lstm_obs"]
    p(f"Razão média LSTM/obs nos dias observados: mediana {r.median():.3f}; p10 {r.quantile(.1):.3f}; "
      f"p90 {r.quantile(.9):.3f}")
    p(f"Bacias com algum dia LSTM: {int((df['dias_lstm'] > 0).sum())}; com NO3 em dia LSTM: "
      f"{int((df['no3_lstm'] > 0).sum())}")

    meta = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "decisao": "D30",
        "script": "scripts/vo_03_montar_vazao_preenchida.py",
        "forma": [nb, nt], "dimensoes": ["bacia (idx do pickle)", "dia"],
        "calendario": [str(datas[0].date()), str(datas[-1].date())],
        "unidade": "mm/dia",
        "marcas": {"0": "observada", "1": f"interpolação linear (lacuna interna <= {MAX_INTERP} d)",
                   "2": "LSTM D25 ep300 (negativos -> 0)", "3": "sem valor (aquecimento da LSTM)"},
        "lstm": {"arquivo": LSTM, "inicio": INICIO_LSTM, "negativos_zerados": n_neg,
                 "nse_mediano_teste": med},
        "sha256_pickle": sha256(PICKLE), "sha256_lstm": sha256(LSTM),
        "contagens_dias": tot, "contagens_no3": tno3,
    }
    with open(os.path.join(SAIDA, "vo_03_metadados.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    p(f"Saídas em: {SAIDA}")
    with open(os.path.join(SAIDA, "vo_03_resumo.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    p("CONCLUIDO")


if __name__ == "__main__":
    main()
