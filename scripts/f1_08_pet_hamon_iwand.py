r"""
f1_08_pet_hamon_iwand.py — Projeto dHSPF, Fase 1 (teste de PET, 2026-11-22)

Gera uma CÓPIA do pickle do IWAND em que a forçante PETINP (NLDAS-2 PEVAP, evaporação
potencial de superfície livre) é substituída por PET diária de Hamon calculada a partir da
temperatura diária GATMP e da latitude (atributo Lat) de cada bacia.
O pickle original NÃO é alterado; o novo arquivo recusa sobrescrever um existente.
O nome da coluna continua PETINP (mesma ordem de forçantes), para que o IwandLoader, o
arquivo de observações e o config não mudem; a troca fica registrada no .json ao lado.

Fórmula — forma de Hamon do modelo de balanço hídrico mensal do USGS (McCabe e Markstrom
2007, OFR 2007-1088), aplicada aqui ao passo diário:
    PET [mm/dia] = 13,97 * D^2 * Wt
    D  = duração astronômica do dia em unidades de 12 h
         (delta = 0,409*sin(2*pi*J/365 - 1,39); omega_s = arccos(-tan(lat)tan(delta)); D = 2*omega_s/pi;
          fórmulas astronômicas padrão, FAO-56 eqs. 24, 25, 34)
    Wt = densidade de vapor saturado [g/m3] / 100 = 4,95 * exp(0,062*T) / 100
    T  = GATMP [°C] (média diária)
ATENÇÃO: a forma (13,97; 4,95; 0,062) foi escrita de memória e NÃO foi conferida no PDF do
OFR 2007-1088 (não acessível nesta sessão). A conferência numérica é a comparação da média
anual 2000–2014 com o atributo TOT_WBM_PET (que vem do WBM do USGS, Wolock e McCabe 2017, com
forçante PRISM mensal): razão mediana perto de 1 sustenta a forma; longe de 1, não usar
antes de conferir a fonte. Para referência, o script também imprime a forma
0,1651*D*rho_s (Hamon 1963, rho_s pela equação de Tetens), sem usá-la.

Entradas (só leitura): dados/02_modelo_input/iwand_nitrogen.pkl; observations/iwand_nitrogen.yaml.
Saídas: dados/02_modelo_input/iwand_nitrogen_hamon.pkl e iwand_nitrogen_hamon.json (metadados).
Rodar no PC (dmgb_cuda):  python scripts\f1_08_pet_hamon_iwand.py
"""

import hashlib
import json
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

# ---------------- caminhos (editar aqui) ----------------
RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENTRADA = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen.pkl")
SAIDA = os.path.join(RAIZ, "dados", "02_modelo_input", "iwand_nitrogen_hamon.pkl")
YAML_OBS = os.path.join(RAIZ, "modelo", "generic_deltamodel-master", "conf", "observations",
                        "iwand_nitrogen.yaml")
INICIO_DADOS = "1980-01-01"
PERIODO_WBM = ("2000-01-01", "2014-12-31")   # período do atributo TOT_WBM_PET
COEF = 13.97
# ---------------------------------------------------------


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def daylen12(lat_deg, doy):
    """D [t, b]: duração do dia em unidades de 12 h."""
    phi = np.deg2rad(lat_deg)[None, :]
    delta = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)[:, None]
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return 2.0 * ws / np.pi


def hamon(T_c, lat_deg, doy):
    """Forma do WBM (ver cabeçalho): T_c [t, b] °C -> PET [t, b] mm/dia."""
    D = daylen12(lat_deg, doy)
    wt = 4.95 * np.exp(0.062 * T_c) / 100.0
    return COEF * D ** 2 * wt


def hamon_1963(T_c, lat_deg, doy):
    """Só para referência: 0,1651 * D * rho_s, rho_s [g/m3] via Tetens."""
    D = daylen12(lat_deg, doy)
    es = 6.108 * np.exp(17.27 * T_c / (T_c + 237.3))
    rho = 216.7 * es / (T_c + 273.3)
    return 0.1651 * D * rho


def main():
    if os.path.exists(SAIDA):
        raise SystemExit(f"ERRO: já existe (não sobrescrever): {SAIDA}")
    cfg = yaml.safe_load(open(YAML_OBS, encoding="utf-8"))
    fn, an = cfg["all_forcings"], cfg["all_attributes"]
    print(f"lendo {ENTRADA}")
    with open(ENTRADA, "rb") as f:
        forcings, target, attributes = pickle.load(f)
    nb, nt, nf = forcings.shape
    datas = pd.date_range(INICIO_DADOS, periods=nt, freq="D")
    iT, iP = fn.index("GATMP"), fn.index("PETINP")
    lat = attributes[:, an.index("Lat")].astype(np.float64)
    T = forcings[:, :, iT].T.astype(np.float64)                # [t, b]
    if np.isnan(T).any():
        raise SystemExit("ERRO: GATMP com NaN")
    pet = hamon(T, lat, datas.dayofyear.values.astype(np.float64))
    print(f"bacias {nb}; dias {nt}; Lat {lat.min():.2f}..{lat.max():.2f}; "
          f"PET Hamon mín {pet.min():.3f} máx {pet.max():.3f} mm/d; NaN {np.isnan(pet).sum()}")

    j = (datas >= PERIODO_WBM[0]) & (datas <= PERIODO_WBM[1])
    anos = (j.sum() / 365.25)
    ham_anual = pet[j].sum(0) / anos
    nld_anual = forcings[:, j, iP].sum(1) / anos
    wbm = attributes[:, an.index("TOT_WBM_PET")].astype(np.float64)
    tav = attributes[:, an.index("TOT_WBM_TAV")].astype(np.float64)
    tm = T[j].mean(0)
    h63_anual = hamon_1963(T, lat, datas.dayofyear.values.astype(np.float64))[j].sum(0) / anos
    r_h = ham_anual / wbm
    r_n = nld_anual / wbm
    corr = pd.Series(ham_anual).corr(pd.Series(wbm))
    print(f"\nmédia anual {PERIODO_WBM[0][:4]}–{PERIODO_WBM[1][:4]} (medianas entre bacias):")
    print(f"  Hamon calculado {np.median(ham_anual):7.0f} mm | NLDAS PETINP {np.median(nld_anual):7.0f} mm "
          f"| atributo TOT_WBM_PET {np.median(wbm):7.0f} mm")
    print(f"  razão Hamon/WBM: mediana {np.median(r_h):.3f}  p10 {np.percentile(r_h,10):.3f}  "
          f"p90 {np.percentile(r_h,90):.3f}  | Pearson(Hamon, WBM) = {corr:.3f}")
    print(f"  razão NLDAS/WBM: mediana {np.median(r_n):.3f}")
    print(f"  (referência, não usada) forma 0,1651*D*rho_s: mediana {np.median(h63_anual):.0f} mm; "
          f"razão/WBM {np.median(h63_anual / wbm):.3f}")
    print(f"  temperatura: GATMP média {np.median(tm):.2f} °C | TOT_WBM_TAV {np.median(tav):.2f} °C "
          f"(diferença mediana {np.median(tm - tav):+.2f} °C)")

    novo = forcings.copy()
    novo[:, :, iP] = pet.T.astype(forcings.dtype)
    with open(SAIDA, "wb") as f:
        pickle.dump((novo, target, attributes), f, protocol=pickle.HIGHEST_PROTOCOL)
    meta = {
        "criado": datetime.now().isoformat(timespec="seconds"),
        "script": os.path.basename(__file__),
        "origem": ENTRADA, "sha256_origem": sha256(ENTRADA),
        "saida": SAIDA, "sha256_saida": sha256(SAIDA),
        "mudanca": "forçante PETINP (coluna %d) substituída por PET de Hamon diária; demais dados idênticos" % iP,
        "formula": "PET = 13.97*D^2*Wt; D = duração astronômica do dia/12 h (FAO-56); "
                   "Wt = 4.95*exp(0.062*T)/100; T = GATMP (forma do WBM USGS, escrita de memória; ver cabeçalho)",
        "verificacao_WBM_2000_2014": {
            "hamon_mediana_mm": float(np.median(ham_anual)), "nldas_mediana_mm": float(np.median(nld_anual)),
            "wbm_mediana_mm": float(np.median(wbm)), "razao_hamon_wbm_mediana": float(np.median(r_h)),
            "razao_hamon_wbm_p10": float(np.percentile(r_h, 10)),
            "razao_hamon_wbm_p90": float(np.percentile(r_h, 90)), "pearson_hamon_wbm": float(corr)},
    }
    with open(SAIDA.replace(".pkl", ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    # conferência: todo o resto idêntico
    with open(SAIDA, "rb") as f:
        a, b, c = pickle.load(f)
    outras = [k for k in range(nf) if k != iP]
    ok = (np.array_equal(a[:, :, outras], forcings[:, :, outras], equal_nan=True)
          and np.array_equal(b, target, equal_nan=True) and np.array_equal(c, attributes, equal_nan=True))
    print(f"\n[{'OK' if ok else 'ERRO'}] demais forçantes, alvo e atributos idênticos ao original")
    print(f"salvo: {SAIDA}\nmetadados: {SAIDA.replace('.pkl', '.json')}")
    print("HAMON_CONCLUIDO" if ok else "HAMON_COM_ERRO")


if __name__ == "__main__":
    main()
