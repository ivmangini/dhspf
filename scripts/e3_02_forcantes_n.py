"""
e3_02_forcantes_n.py — Etapa E3 (forçantes de N), passo 2: arquivos anuais e diários uniformes.

DECISÕES APLICADAS (usuário, 2026-11-10; ver docs/log_pipeline.md)
  - Opção "4 + 1": guardar o ANUAL como veio e gerar também uma série DIÁRIA UNIFORME
    (valor anual ÷ nº de dias daquele ano: 365 ou 366). O total anual fecha exatamente.
    A escolha final de como o N entra no modelo fica para a Fase 3.
  - As 8 variáveis, incluindo SURPLUS_N como veio (negativos mantidos).
  - Postos com balanço que não fecha: só marcados para a E6 (nada alterado).

UNIDADES
  anual:  kg-N/ha/ano (como no IWAND, Tabela 4 de Chang et al. 2026)
  diário: kg-N/ha/dia

ORDEM DOS POSTOS: a mesma de dados/01_intermediarios/e2_clima/e2_03_postos.csv (o script confere).

ENTRADA  dados/00_brutos/iwand/IWAND-Nitrogen-CSV/nitrogen_forcings/Nitrogen_<ID>.csv
         dados/01_intermediarios/e2_clima/e2_03_postos.csv
SAÍDA    dados/01_intermediarios/e3_nitrogenio/e3_02_n_anual.npy         float32 [posto, ano, var]
         dados/01_intermediarios/e3_nitrogenio/e3_02_n_diario_uniforme.npy float32 [posto, dia, var]
         dados/01_intermediarios/e3_nitrogenio/e3_02_marcas_por_posto.csv  (para a E6)
         dados/01_intermediarios/e3_nitrogenio/e3_02_metadados.json
         docs/logs/e3_02_<data-hora>.txt
  Não sobrescreve saídas existentes.

COMO RODAR
  conda activate dhspf-dados
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e3_02_forcantes_n.py
"""
import json
from datetime import datetime

import numpy as np
import pandas as pd

import config

VARS = ["DEP_N", "FERTAG_N", "FERTDEV_N", "FIX_N", "HUMAN_N", "LVST_N", "UPTAKE_N", "SURPLUS_N"]
ENTRADAS = VARS[:6]
ANOS = np.arange(1980, 2024)
DIAS = pd.date_range("1980-01-01", "2023-12-31", freq="D")
TOL_BALANCO = 0.005      # arredondamento de 3 casas
linhas_log = []


def msg(t=""):
    print(t, flush=True)
    linhas_log.append(str(t))


def main():
    msg(f"e3_02_forcantes_n.py — {datetime.now():%Y-%m-%d %H:%M:%S}")
    ordem = pd.read_csv(config.INTERMEDIARIOS / "e2_clima" / "e2_03_postos.csv")
    ids = ordem["Gauge-ID"].tolist()
    pasta = config.IWAND_CSV / "nitrogen_forcings"
    faltam = [g for g in ids if not (pasta / f"Nitrogen_{g}.csv").exists()]
    if faltam:
        raise SystemExit(f"{len(faltam)} postos da E2 sem arquivo de N, ex.: {faltam[:3]}")
    msg(f"Postos (ordem da E2): {len(ids)}; anos: {ANOS[0]}–{ANOS[-1]}; dias: {len(DIAS)}")

    saida = config.INTERMEDIARIOS / "e3_nitrogenio"
    saida.mkdir(parents=True, exist_ok=True)
    f_an, f_di = saida / "e3_02_n_anual.npy", saida / "e3_02_n_diario_uniforme.npy"
    for f in (f_an, f_di):
        if f.exists():
            raise SystemExit(f"Já existe {f}. Não sobrescrevo; apague-o se quiser rodar de novo.")

    ano_do_dia = DIAS.year.to_numpy() - ANOS[0]                     # índice do ano de cada dia
    dias_no_ano = np.bincount(ano_do_dia, minlength=len(ANOS))      # 365 ou 366
    A = np.lib.format.open_memmap(f_an, mode="w+", dtype=np.float32, shape=(len(ids), len(ANOS), len(VARS)))
    D = np.lib.format.open_memmap(f_di, mode="w+", dtype=np.float32, shape=(len(ids), len(DIAS), len(VARS)))

    marcas = []
    for i, gid in enumerate(ids):
        df = pd.read_csv(pasta / f"Nitrogen_{gid}.csv", parse_dates=["Date"])
        if not np.array_equal(df["Date"].dt.year.to_numpy(), ANOS):
            raise SystemExit(f"Anos diferentes em Nitrogen_{gid}.csv")
        a = df[VARS].to_numpy(np.float64)
        A[i] = a.astype(np.float32)
        D[i] = (a / dias_no_ano[:, None])[ano_do_dia].astype(np.float32)
        res = np.abs(a[:, :6].sum(1) - a[:, 6] - a[:, 7])
        marcas.append({"indice": i, "Gauge-ID": gid,
                       "anos_surplus_negativo": int((a[:, 7] < 0).sum()),
                       "residuo_balanco_max": float(res.max()),
                       "balanco_nao_fecha": bool(res.max() > TOL_BALANCO),
                       "fertag_max": float(a[:, 1].max()), "surplus_max": float(a[:, 7].max())})
        if (i + 1) % 200 == 0 or i + 1 == len(ids):
            print(f"\r  processados {i + 1}/{len(ids)}", end="", flush=True)
    print()
    A.flush(); D.flush()

    # conferência: soma diária por ano = anual
    soma = np.zeros_like(np.asarray(A[:5]), dtype=np.float64)
    for k in range(len(ANOS)):
        soma[:, k] = np.asarray(D[:5, ano_do_dia == k], dtype=np.float64).sum(1)
    erro = np.abs(soma - np.asarray(A[:5], dtype=np.float64)).max()
    msg(f"Conferência (5 primeiros postos): |soma diária do ano − anual| máx = {erro:.2e} kg-N/ha")

    M = pd.DataFrame(marcas)
    M.to_csv(saida / "e3_02_marcas_por_posto.csv", index=False)
    meta = {"variaveis": VARS, "anos": [int(ANOS[0]), int(ANOS[-1])],
            "dias": [str(DIAS[0].date()), str(DIAS[-1].date())],
            "unidades": {"anual": "kg-N/ha/ano", "diario_uniforme": "kg-N/ha/dia"},
            "dimensoes": {"anual": ["posto", "ano", "variavel"], "diario": ["posto", "dia", "variavel"]},
            "metodo_diario": "valor anual / dias do ano (365 ou 366), constante no ano",
            "ordem_postos": "dados/01_intermediarios/e2_clima/e2_03_postos.csv",
            "observacoes": "2018–2023 repetem 2017 (IWAND); SURPLUS_N negativo mantido",
            "decisoes": "opção 4+1, 8 variáveis, SURPLUS mantido, balanço marcado para a E6 (2026-11-10)"}
    (saida / "e3_02_metadados.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    msg("\nMARCAS PARA A E6")
    msg(f"  postos com algum SURPLUS negativo: {int((M['anos_surplus_negativo'] > 0).sum())}")
    msg(f"  postos com balanço que não fecha (> {TOL_BALANCO}): {int(M['balanco_nao_fecha'].sum())}")
    msg(f"  postos com resíduo > 1 kg-N/ha/ano: {int((M['residuo_balanco_max'] > 1).sum())}")
    msg(f"\nSaídas em {saida}:")
    for f in ("e3_02_n_anual.npy", "e3_02_n_diario_uniforme.npy", "e3_02_marcas_por_posto.csv", "e3_02_metadados.json"):
        msg(f"  {f}  ({(saida / f).stat().st_size / 1024 ** 2:.1f} MB)")
    config.LOGS.mkdir(parents=True, exist_ok=True)
    arq_log = config.LOGS / f"e3_02_{datetime.now():%Y%m%d_%H%M%S}.txt"
    arq_log.write_text("\n".join(linhas_log), encoding="utf-8")
    msg(f"log: {arq_log}")


if __name__ == "__main__":
    main()
