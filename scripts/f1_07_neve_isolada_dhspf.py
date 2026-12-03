r"""
f1_07_neve_isolada_dhspf.py — Projeto dHSPF, Fase 1

Roda só o módulo SNOW do dHSPF (dhspf/models/hspf/snow.py, snow_step), dia a dia,
para poucas bacias, com os parâmetros aprendidos pelo treino A (média no tempo e nos
nmul componentes, de parametros_por_bacia.csv) e as forçantes do pickle (2007–2017).
Objetivo: ver onde a neve fica presa no verão (job 1042140: 711 bacias com SWE médio
de agosto > 1 mm; nenhum parâmetro de neve separa bem esses dois grupos).

Imprime, por bacia:
  - SWE em 31/ago de cada ano;
  - no primeiro verão com pacote residual: série diária (jul–ago) de T do ar, PACKF
    (gelo/neve), PACKW (água líquida), SNOCOV, componentes de derretimento e WYIELD.
Configuração igual à do treino: SNOPFG=1 (grau-dia), HRFG/HR6IND = True, ICEFG=0,
partition_tau=0, delt=1440 min; inicialização como em Hspf._init_states.
Limitação: usa a média dos parâmetros entre os nmul componentes, não cada componente.
Contrafactual (2026-11-22): cada bacia roda duas vezes — parâmetros aprendidos e o
mesmo conjunto com COVIND = COVIND_TESTE (2,0 in, meio da faixa típica 1,0–3,0 in do
TN6; aprendido: mediana 8,7 in, 308 bacias no limite 10). Se a neve de verão sumir só
no contrafactual, o COVIND alto é a causa principal.

Entradas (só leitura; copiar do CENAPAD para as pastas abaixo):
  modelo/saidas/fase1_dhspf_iwand_A/param_ep100_<job>/parametros/parametros_por_bacia.csv
  modelo/saidas/fase1_dhspf_iwand_A/teste_ep100_1042124.ada/diagnostico_fisico/diagnostico_por_bacia.csv
Rodar no PC (dmgb_cuda):  python scripts\f1_07_neve_isolada_dhspf.py [idx1 idx2 ...]
Sem idx: escolhe a pior bacia (maior SWE de agosto) e a bacia mais quente com SWE de agosto > 1 mm.
"""

import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
import yaml

# ---------------- caminhos (editar aqui) ----------------
RAIZ = r"C:\Users\Ivan\Desktop\HSPF"
# parâmetros: a pasta param_ep100_* mais recente que tenha o CSV (job bem-sucedido: 1042142)
_cands = sorted(glob.glob(os.path.join(RAIZ, "modelo", "saidas", "fase1_dhspf_iwand_A",
                                       "param_ep100_*", "parametros", "parametros_por_bacia.csv")))
PARAM = _cands[-1] if _cands else "(nenhum parametros_por_bacia.csv encontrado)"
DIAG = os.path.join(RAIZ, "modelo", "saidas", "fase1_dhspf_iwand_A", "teste_ep100_1042124.ada",
                    "diagnostico_fisico", "diagnostico_por_bacia.csv")
PICKLE = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
YAML_OBS = os.path.join(RAIZ, "modelo", "generic_deltamodel-master", "conf", "observations",
                        "iwand_nitrogen.yaml")
SRC = os.path.join(RAIZ, "modelo", "dhspf", "src")
INICIO_DADOS = "1980-01-01"
PERIODO = ("2007-01-01", "2017-12-31")   # 2007 = aquecimento do teste
# fixos do treino (Hspf.fixed_params, impresso no pre-flight f1_01)
COVIND_TESTE = 2.0   # in
FIXOS = {"SHADE": 0.0, "RDCSN": 0.15, "SNOEVP": 0.1, "CCFACT": 1.0, "MELEV": 0.0}
# ---------------------------------------------------------

sys.path.insert(0, SRC)
from dhspf.models.hspf.snow import SnowFlags, SnowState, snow_step  # noqa: E402

MM_PER_IN = 25.4


def estado_inicial(n):
    z = torch.zeros(n, dtype=torch.float64)
    f = lambda v: torch.full((n,), v, dtype=torch.float64)
    return SnowState(PACKF=z, PACKI=z, PACKW=z, PDEPTH=z, RDENPF=z, COVINX=z, DULL=z,
                     NEGHTS=z, PAKTMP=f(32.0), SNOCOV=z, SKYCLR=f(1.0), XLNMLT=z,
                     HR6FG=f(1.0), DEWTMP=z, SNOTMP=f(32.0), RDNSN=z, COMPCT=z, VAP=z,
                     SNOWEP=z, MOSTHT=z, MNEGHS=z, NEGHT=z, GMELTR=z, PACKWC=z,
                     OLDPREC=z, ALBEDO=z)


def simular(i, p, T_c, Pmm, d, flags):
    s = estado_inicial(1)
    reg = []
    for t in range(len(d)):
        tf = torch.tensor([T_c[i, t] * 1.8 + 32.0], dtype=torch.float64)
        pr = torch.tensor([Pmm[i, t] / MM_PER_IN], dtype=torch.float64)
        fz = {"DTMPG": tf, "WINMOV": torch.zeros_like(tf), "SOLRAD": torch.zeros_like(tf)}
        s, fx = snow_step(s, tf, pr, fz, p, 1440.0, True, True, True, flags)
        reg.append({"data": d[t], "T_C": T_c[i, t], "P_mm": Pmm[i, t],
                    "PACKF_mm": float(s.PACKF) * MM_PER_IN, "PACKW_mm": float(s.PACKW) * MM_PER_IN,
                    "SNOCOV": float(s.SNOCOV), "COVINX_mm": float(s.COVINX) * MM_PER_IN,
                    "MOSTHT": float(s.MOSTHT), "GMELTR_mm": float(s.GMELTR) * MM_PER_IN,
                    "PAKTMP_F": float(s.PAKTMP),
                    "WYIELD_mm": float(fx["WYIELD"]) * MM_PER_IN,
                    "SNOWF_mm": float(fx["SNOWF"]) * MM_PER_IN})
    r = pd.DataFrame(reg).set_index("data")
    r["SWE_mm"] = r["PACKF_mm"] + r["PACKW_mm"]
    return r


def main():
    print(f"parâmetros: {PARAM}")
    P = pd.read_csv(PARAM)
    D = pd.read_csv(DIAG)
    cfg = yaml.safe_load(open(YAML_OBS, encoding="utf-8"))
    fn = cfg["all_forcings"]
    with open(PICKLE, "rb") as fh:
        forc, _, _ = pickle.load(fh)
    datas = pd.date_range(INICIO_DADOS, periods=forc.shape[1], freq="D")
    j = (datas >= PERIODO[0]) & (datas <= PERIODO[1])
    d = datas[j]
    T_c = forc[:, j, fn.index("GATMP")]
    Pmm = forc[:, j, fn.index("PREC")]

    if len(sys.argv) > 1:
        idxs = [int(a) for a in sys.argv[1:]]
    else:
        Tm = T_c[:, d >= "2008-01-01"].mean(1)
        com = D["SWE_ago_mm"] > 1
        pior = int(D.loc[com, "SWE_ago_mm"].idxmax())
        quente = int(pd.Series(Tm)[com.values].idxmax())
        idxs = [pior, quente]
    print("bacias:", idxs)

    flags = SnowFlags(SNOPFG=1, ICEFG=0, CLOUDFG=0, partition_tau=0.0)
    nomes = ["KMELT", "TBASE", "MGMELT", "SNOWCF", "COVIND", "TSNOW", "MWATER"]
    for i in idxs:
        lin = P.loc[P["idx"] == i].iloc[0]
        p = {k: torch.tensor([float(lin[f"{k}__media"])], dtype=torch.float64) for k in nomes}
        p.update({k: torch.tensor([v], dtype=torch.float64) for k, v in FIXOS.items()})
        print(f"\n=== bacia idx {i} ({lin.get('Gauge-ID', '')}); T média {T_c[i].mean():.1f} °C; "
              f"P anual {Pmm[i].mean() * 365.25:.0f} mm")
        print("   parâmetros (média):", {k: round(float(lin[f'{k}__media']), 4) for k in nomes})
        for rotulo, pp in [("aprendido", p), (f"COVIND={COVIND_TESTE}", {**p, "COVIND": torch.tensor([COVIND_TESTE], dtype=torch.float64)})]:
            r = simular(i, pp, T_c, Pmm, d, flags)
            print(f"   [{rotulo}] SWE em 31/ago:",
                  {a: round(r.loc[f"{a}-08-31", "SWE_mm"], 1) for a in range(2007, 2018)},
                  f"| SWE máx {r['SWE_mm'].max():.0f} mm")
            sobra = [a for a in range(2007, 2018) if r.loc[f"{a}-08-31", "SWE_mm"] > 1]
            if not sobra:
                print(f"   [{rotulo}] sem pacote residual em 31/ago")
                continue
            a = sobra[0]
            jan = r.loc[f"{a}-07-01":f"{a}-08-31"]
            with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
                print(f"   [{rotulo}] verão {a} (a cada 4 dias):")
                print(jan.iloc[::4].to_string())
            tag = "aprendido" if rotulo == "aprendido" else "covind2"
            saida = os.path.join(os.path.dirname(PARAM), f"neve_isolada_idx{i}_{tag}.csv")
            if not os.path.exists(saida):
                r.to_csv(saida)
                print(f"   série completa: {saida}")
    print("\nNEVE_ISOLADA_CONCLUIDO")


if __name__ == "__main__":
    main()
