"""
e0_02_verificar_ambiente.py — Etapa E0 (inventário e ambiente), passo 2.

O QUE FAZ
  Mostra a versão do Python e dos pacotes usados no projeto no ambiente
  conda ATIVO, e se a GPU está disponível. Não instala nem altera nada.
  Serve para comparar ambientes (ex.: dmgb_cuda x dhspf-dados).

COMO RODAR (Anaconda Prompt)
  conda activate <nome_do_ambiente>
  cd /d C:\\Users\\Ivan\\Desktop\\HSPF\\scripts
  python e0_02_verificar_ambiente.py
"""
import importlib
import importlib.metadata
import importlib.util
import os
import sys

PACOTES = ["numpy", "pandas", "pyarrow", "scipy", "xarray", "netCDF4",
           "geopandas", "shapely", "pyogrio", "dataretrieval", "matplotlib",
           "torch", "dmg", "hydrodl2", "hydra", "omegaconf"]

print(f"Ambiente ativo: {os.environ.get('CONDA_DEFAULT_ENV', '?')}")
print(f"Python {sys.version.split()[0]}  ({sys.executable})")
print("-" * 50)
for p in PACOTES:
    if importlib.util.find_spec(p) is None:
        print(f"{p:<14} NAO INSTALADO")
        continue
    try:
        m = importlib.import_module(p)
        v = getattr(m, "__version__", None)
        if v is None:
            try:
                v = importlib.metadata.version(p)
            except importlib.metadata.PackageNotFoundError:
                v = "?"
        print(f"{p:<14} {v}")
    except Exception as e:  # instalado, mas não importa
        print(f"{p:<14} ERRO ao importar: {type(e).__name__}: {e}")

if importlib.util.find_spec("dataretrieval") is not None:
    try:
        from dataretrieval import waterdata  # noqa: F401  (API nova do USGS, usada na E1)
        print("dataretrieval.waterdata: OK (módulo novo do USGS disponível)")
    except Exception as e:
        print(f"dataretrieval.waterdata: NAO DISPONIVEL ({type(e).__name__}: {e})")

if importlib.util.find_spec("torch") is not None:
    try:
        import torch
        print("-" * 50)
        print(f"GPU disponível: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA do torch: {torch.version.cuda}")
    except Exception as e:
        print(f"torch: ERRO {e}")
