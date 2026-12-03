r"""
f0_01_inspecionar_camels.py
===========================
Projeto dHSPF — Fase 0, passo 3: inspeção do pacote CAMELS do MHPI (1-camels.zip).

Objetivo
    Verificar se os arquivos extraídos têm o formato que o HydroLoader do dMG espera
    (src/dmg/core/data/loaders/hydro_loader.py, método read_data):
      - data_path   : pickle com a tupla (forcings, target, attributes)
                      forcings [bacia, tempo, variável]; target [bacia, tempo, variável];
                      attributes [bacia, variável]
      - gage_info   : gage_id.npy, lido com np.load SEM allow_pickle
      - subset_path : 531sub_id.txt, lido com json.load; cruzado com gage_id via np.intersect1d
    E conferir as dimensões contra o camels_531.yaml do dMG:
      período 1980/10/01–2014/09/30 (diário), 6 forçantes, 35 atributos.

Entradas (somente leitura; nada é alterado)
    DIR_CAMELS\camels_daymetv2, gage_id.npy, 531sub_id.txt

Saída
    Log em docs\logs\f0_01_inspecionar_camels_<data>.log

Ambiente
    conda activate dmgb_cuda
    python C:\\Users\\Ivan\\Desktop\\HSPF\\scripts\\f0_01_inspecionar_camels.py

Nota de segurança
    pickle.load executa código do arquivo. A origem é o bucket oficial do MHPI,
    o mesmo arquivo que o HydroLoader carregaria; ainda assim, só rode sobre o
    arquivo baixado da URL registrada no log da Fase 0.
"""

# ----------------------------------------------------------------------------
# CAMINHOS (editar aqui)
# ----------------------------------------------------------------------------
DIR_CAMELS = r"C:\Users\Ivan\Desktop\HSPF\dados\00_brutos\camels\1-camels"
DIR_LOGS = r"C:\Users\Ivan\Desktop\HSPF\docs\logs"

# Valores esperados, copiados de example/conf/observations/camels_531.yaml (dMG)
INICIO = "1980-10-01"
FIM = "2014-09-30"
FORCANTES = ["prcp", "tmean", "pet", "dayl", "srad", "vp"]
N_ATRIBUTOS = 35
# ----------------------------------------------------------------------------

import datetime as dt
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

os.makedirs(DIR_LOGS, exist_ok=True)
carimbo = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
caminho_log = os.path.join(DIR_LOGS, f"f0_01_inspecionar_camels_{carimbo}.log")
_log = open(caminho_log, "w", encoding="utf-8")


def log(msg=""):
    print(msg)
    _log.write(str(msg) + "\n")


def resumo(nome, a):
    a = np.asarray(a)
    log(f"  {nome}: shape={a.shape} dtype={a.dtype}")
    if np.issubdtype(a.dtype, np.floating):
        nan = np.isnan(a).mean() * 100
        log(f"    NaN: {nan:.2f}%  min={np.nanmin(a):.4g}  max={np.nanmax(a):.4g}")


ok = True
log(f"f0_01_inspecionar_camels  —  {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
log(f"Python {sys.version.split()[0]}; numpy {np.__version__}")
log(f"DIR_CAMELS = {DIR_CAMELS}\n")

n_dias = len(pd.date_range(INICIO, FIM, freq="D"))
log(f"Dias esperados {INICIO}..{FIM}: {n_dias}\n")

# 1) Pickle ------------------------------------------------------------------
log("[1] camels_daymetv2 (pickle)")
with open(os.path.join(DIR_CAMELS, "camels_daymetv2"), "rb") as f:
    obj = pickle.load(f)
log(f"  tipo: {type(obj).__name__}, len={len(obj) if hasattr(obj, '__len__') else 'n/a'}")
if not (isinstance(obj, (tuple, list)) and len(obj) == 3):
    log("  ERRO: esperado tupla (forcings, target, attributes)")
    ok = False
else:
    forcings, target, attributes = obj
    resumo("forcings", forcings)
    resumo("target", target)
    resumo("attributes", attributes)
    nb = np.asarray(forcings).shape[0]
    checks = {
        "forcings ndim=3": np.asarray(forcings).ndim == 3,
        "forcings tempo = dias esperados": np.asarray(forcings).shape[1] == n_dias,
        f"forcings variáveis = {len(FORCANTES)}": np.asarray(forcings).shape[2] == len(FORCANTES),
        "target ndim=3": np.asarray(target).ndim == 3,
        "target bacias = forcings": np.asarray(target).shape[0] == nb,
        "target tempo = dias esperados": np.asarray(target).shape[1] == n_dias,
        "attributes bacias = forcings": np.asarray(attributes).shape[0] == nb,
        f"attributes variáveis = {N_ATRIBUTOS}": np.asarray(attributes).shape[1] == N_ATRIBUTOS,
    }
    for k, v in checks.items():
        log(f"  [{'OK ' if v else 'FALHA'}] {k}")
        ok &= v
    # Valores médios por forçante (para conferir a ordem com FORCANTES)
    fc = np.asarray(forcings, dtype=float)
    log("  média por forçante (conferir ordem/unidade):")
    for i, nome in enumerate(FORCANTES[: fc.shape[2]]):
        log(f"    {i} {nome:6s} média={np.nanmean(fc[:, :, i]):.4g}")
    del fc
log()

# 2) gage_id.npy -------------------------------------------------------------
log("[2] gage_id.npy")
try:
    gid = np.load(os.path.join(DIR_CAMELS, "gage_id.npy"))  # como no HydroLoader
    log(f"  np.load sem allow_pickle: OK; shape={gid.shape} dtype={gid.dtype}")
    log(f"  primeiros: {gid[:5]}")
except Exception as e:  # noqa: BLE001
    log(f"  FALHA np.load sem allow_pickle: {e}")
    gid = None
    ok = False
log()

# 3) 531sub_id.txt -----------------------------------------------------------
log("[3] 531sub_id.txt")
try:
    with open(os.path.join(DIR_CAMELS, "531sub_id.txt")) as f:
        sub = json.load(f)  # como no HydroLoader
    log(f"  json.load: OK; tipo={type(sub).__name__}; n={len(sub)}; primeiros={sub[:5]}")
    if gid is not None:
        _, _, idx = np.intersect1d(sub, gid, return_indices=True)
        log(f"  interseção com gage_id: {len(idx)} bacias")
        v = len(idx) == 531
        log(f"  [{'OK ' if v else 'FALHA'}] interseção = 531")
        ok &= v
except Exception as e:  # noqa: BLE001
    log(f"  FALHA json.load: {e}")
    ok = False
log()

log("RESULTADO GERAL: " + ("OK" if ok else "HÁ FALHAS — ver acima"))
log(f"Log salvo em: {caminho_log}")
_log.close()
