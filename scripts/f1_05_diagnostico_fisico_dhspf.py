r"""
f1_05_diagnostico_fisico_dhspf.py — Projeto dHSPF, Fase 1

Diagnóstico físico das saídas internas do dHSPF no teste (2008–2017), a partir da
pasta sim/ gravada pelo dMG em mode=test (ex.: teste_ep100_1042124.ada/sim/).
Responde, por bacia e em mediana entre bacias:
  1. partição do escoamento: superficial (srflow), interfluxo (ssflow), base (gwflow)
     como fração da vazão total; BFI do modelo vs atributo de BFI do IWAND;
  2. evapotranspiração: AET/PET (saídas do modelo) e AET/P;
  3. coeficiente de escoamento Q/P do modelo vs observado (mesmos dias);
  4. neve: SWE máximo, SWE médio em fevereiro vs agosto;
  5. perda profunda (deep_loss) como fração de P;
  6. fechamento aproximado do balanço: P - AET - Q - deep_loss - ΔS (S = UZS+LZS+AGWS+SWE;
     interceptação e armazenamento superficial não estão em sim/, então o resíduo não é 0).

Hipóteses (a verificar; o script imprime evidências):
  - arrays de fluxo em mm/dia, forma [tempo, bacia] ou [tempo, bacia, 1], 3653 dias
    (teste sem o aquecimento); streamflow_obs inclui o aquecimento (4018 dias);
  - estados (UZS, LZS, AGWS, SWE) em mm.
Entradas (só leitura): sim/*.npy, iwand_nitrogen.pkl, gage_id.npy,
conf/observations/iwand_nitrogen.yaml. Saída: pasta nova com diagnostico_por_bacia.csv.

Rodar no CENAPAD (env dhspf_cenapad):
  $PY scripts/f1_05_diagnostico_fisico_dhspf.py <pasta_sim> <pasta_saida>
Caminhos relativos são resolvidos a partir da RAIZ (variável de ambiente HSPF_RAIZ ou
a pasta acima de scripts/).
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd
import yaml

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
GAGE = os.path.join(RAIZ, "dados", "02_modelo_input", "gage_id.npy")
YAML_OBS = os.path.join(RAIZ, "modelo", "generic_deltamodel-master", "conf", "observations",
                        "iwand_nitrogen.yaml")
INICIO_DADOS = "1980-01-01"
TESTE = ("2008-01-01", "2017-12-31")
# ---------------------------------------------------------


def abs_path(p):
    return p if os.path.isabs(p) else os.path.join(RAIZ, p)


def carregar(sim, nome, n_dias, n_bac):
    arq = os.path.join(sim, f"{nome}.npy")
    if not os.path.exists(arq):
        print(f"  [aviso] ausente: {nome}.npy")
        return None
    a = np.load(arq).astype(np.float64)
    a = np.squeeze(a)
    if a.ndim == 2 and a.shape == (n_bac, n_dias):
        a = a.T
    print(f"  {nome:22s} forma {a.shape}")
    return a


def med(x):
    x = np.asarray(x, dtype=float)
    return np.nanmedian(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan


def main():
    if len(sys.argv) != 3:
        raise SystemExit("uso: f1_05_diagnostico_fisico_dhspf.py <pasta_sim> <pasta_saida>")
    sim, saida = abs_path(sys.argv[1]), abs_path(sys.argv[2])
    if os.path.exists(saida):
        raise SystemExit(f"ERRO: pasta de saída já existe (não sobrescrever): {saida}")
    print(f"RAIZ:  {RAIZ}\nsim:   {sim}\nsaída: {saida}")

    obs_cfg = yaml.safe_load(open(YAML_OBS, encoding="utf-8"))
    forc_names, attr_names = obs_cfg["all_forcings"], obs_cfg["all_attributes"]
    with open(PICKLE, "rb") as f:
        forcings, target, attributes = pickle.load(f)
    gage = np.load(GAGE, allow_pickle=True).astype(str)
    n_bac = forcings.shape[0]
    datas = pd.date_range(INICIO_DADOS, periods=forcings.shape[1], freq="D")
    jan = (datas >= TESTE[0]) & (datas <= TESTE[1])
    d_teste = datas[jan]
    n_dias = int(jan.sum())
    print(f"pickle: {n_bac} bacias; teste {TESTE[0]}..{TESTE[1]} = {n_dias} dias")

    P = forcings[:, jan, forc_names.index("PREC")].T.astype(np.float64)   # [t, b] mm/d
    Qobs = target[:, jan, 0].T.astype(np.float64)                          # [t, b] mm/d

    print("\nArquivos de sim/:")
    v = {k: carregar(sim, k, n_dias, n_bac) for k in
         ["streamflow", "srflow", "ssflow", "gwflow", "AET_hydro", "PET_hydro", "deep_loss",
          "SWE", "UZS", "LZS", "AGWS", "BFI", "streamflow_obs"]}
    Q = v["streamflow"]
    if Q is None or Q.shape != (n_dias, n_bac):
        raise SystemExit(f"ERRO: streamflow com forma {None if Q is None else Q.shape}, "
                         f"esperado ({n_dias}, {n_bac}); verificar alinhamento antes de seguir.")

    # conferência de alinhamento: streamflow_obs (com aquecimento) vs alvo do pickle
    so = v["streamflow_obs"]
    if so is not None and so.shape[0] >= n_dias:
        so_t = so[-n_dias:]
        ok = np.isfinite(so_t) & np.isfinite(Qobs)
        dif = np.nanmax(np.abs(so_t[ok] - Qobs[ok])) if ok.any() else np.nan
        print(f"\n[{'OK' if dif < 1e-3 else 'ATENÇÃO'}] streamflow_obs (últimos {n_dias} dias) vs alvo do "
              f"pickle: máx |dif| = {dif:.2e} mm/d em {ok.sum()} valores")

    df = pd.DataFrame({"idx": np.arange(n_bac), "Gauge-ID": gage})
    soma = lambda a: np.nansum(a, axis=0)
    Qs = soma(Q)
    for k, nome in [("srflow", "frac_superficial"), ("ssflow", "frac_interfluxo"), ("gwflow", "frac_base")]:
        if v[k] is not None:
            df[nome] = soma(v[k]) / Qs
    if {"frac_superficial", "frac_interfluxo", "frac_base"} <= set(df):
        df["soma_frac"] = df["frac_superficial"] + df["frac_interfluxo"] + df["frac_base"]
    if v["BFI"] is not None:
        df["BFI_modelo"] = np.ravel(v["BFI"])[:n_bac]
    cand = [a for a in attr_names if "BFI" in a.upper()]
    print(f"\natributos com 'BFI' no nome: {cand}")
    for a in cand:
        df[f"attr_{a}"] = attributes[:, attr_names.index(a)]

    if v["AET_hydro"] is not None:
        df["AET_anual_mm"] = soma(v["AET_hydro"]) / n_dias * 365.25
        df["AET_P"] = soma(v["AET_hydro"]) / soma(P)
        if v["PET_hydro"] is not None:
            df["PET_modelo_anual_mm"] = soma(v["PET_hydro"]) / n_dias * 365.25
            df["AET_PET"] = soma(v["AET_hydro"]) / soma(v["PET_hydro"])
    df["P_anual_mm"] = soma(P) / n_dias * 365.25

    # Q/P nos dias com observação (mesmos dias para modelo e observado)
    m = np.isfinite(Qobs)
    Pm = np.where(m, P, np.nan)
    df["QP_obs"] = np.nansum(np.where(m, Qobs, np.nan), axis=0) / np.nansum(Pm, axis=0)
    df["QP_modelo"] = np.nansum(np.where(m, Q, np.nan), axis=0) / np.nansum(Pm, axis=0)
    df["dias_obs"] = m.sum(axis=0)
    df.loc[df["dias_obs"] < 365, ["QP_obs", "QP_modelo"]] = np.nan

    if v["deep_loss"] is not None:
        df["deep_loss_P"] = soma(v["deep_loss"]) / soma(P)
    if v["SWE"] is not None:
        S = v["SWE"]
        df["SWE_max_mm"] = np.nanmax(S, axis=0)
        df["SWE_fev_mm"] = np.nanmean(S[d_teste.month == 2], axis=0)
        df["SWE_ago_mm"] = np.nanmean(S[d_teste.month == 8], axis=0)

    # balanço aproximado
    est = [v[k] for k in ["UZS", "LZS", "AGWS", "SWE"] if v[k] is not None]
    if v["AET_hydro"] is not None and len(est) == 4:
        Stot = sum(est)
        dS = Stot[-1] - Stot[0]
        res = soma(P) - soma(v["AET_hydro"]) - Qs - (soma(v["deep_loss"]) if v["deep_loss"] is not None else 0) - dS
        df["residuo_balanco_P"] = res / soma(P)

    os.makedirs(saida)
    df.to_csv(os.path.join(saida, "diagnostico_por_bacia.csv"), index=False)

    print("\n=== Medianas entre bacias (teste 2008–2017) ===")
    for c in df.columns[2:]:
        x = df[c].to_numpy(dtype=float)
        if np.isfinite(x).any():
            print(f"  {c:24s} mediana {med(x):10.4f}   p10 {np.nanpercentile(x, 10):10.4f}   "
                  f"p90 {np.nanpercentile(x, 90):10.4f}")

    if "BFI_modelo" in df and cand:
        for a in cand:
            ok = np.isfinite(df["BFI_modelo"]) & np.isfinite(df[f"attr_{a}"])
            r = df.loc[ok, "BFI_modelo"].corr(df.loc[ok, f"attr_{a}"], method="spearman")
            print(f"\nBFI modelo vs {a}: Spearman {r:.3f} (n={ok.sum()})")
    if "frac_superficial" in df:
        print(f"bacias com escoamento superficial < 1 % da vazão: "
              f"{int((df['frac_superficial'] < 0.01).sum())} de {n_bac}")
    print(f"\nSaída: {os.path.join(saida, 'diagnostico_por_bacia.csv')}")
    print("DIAGNOSTICO_CONCLUIDO")


if __name__ == "__main__":
    main()
