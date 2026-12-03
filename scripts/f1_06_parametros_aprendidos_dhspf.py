r"""
f1_06_parametros_aprendidos_dhspf.py — Projeto dHSPF, Fase 1

Extrai os parâmetros físicos que a rede produz para cada bacia no período de teste,
rodando a avaliação normal do dMG (mode=test) com um "gravador" acoplado ao Hspf.

Como funciona (sem alterar código do dMG nem do dhspf):
  - substitui, só dentro deste processo, Hspf._descale_phy_parameters por uma versão
    que chama a original e guarda, para cada parâmetro, por bacia:
      média no tempo e nos nmul componentes; mín e máx entre os nmul; fração de
      valores a menos de 1 % da faixa do limite inferior / superior;
  - grava apenas a chamada principal de cada lote (dy_list não vazia = fora do
    aquecimento, que usa dy_list=[]);
  - depois chama dmg.__main__.main() com os mesmos argumentos Hydra do f1_04.
Saída: <output_dir>/parametros/parametros_por_bacia.csv e resumo_parametros.csv.

Uso (via scripts/f1_06_parametros_dhspf_cenapad.pbs):
  python f1_06_parametros_aprendidos_dhspf.py <hydra overrides...>
Hipótese verificada no log: o dMG percorre as bacias do teste em ordem e em lotes;
o script confere que o total gravado = número de bacias (911).
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

try:
    from dhspf.models.hspf.hspf import Hspf
except ImportError:  # mesmo recurso da ponte dmg/models/phy_models/hspf.py
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "modelo", "dhspf", "src"))
    from dhspf.models.hspf.hspf import Hspf

REG = {}          # nome -> lista de dicts por lote
ORDEM = []        # tamanho de cada lote gravado
BORDA = 0.01      # fração da faixa considerada "no limite"

_original = Hspf._descale_phy_parameters


def _gravador(self, phy_params, dy_list):
    out = _original(self, phy_params, dy_list)
    if len(dy_list) == 0:      # aquecimento: não gravar
        return out
    with torch.no_grad():
        ngrid = None
        for name, v in out.items():
            lo, hi = self.parameter_bounds[name]
            x = v.detach().float().cpu()               # [t, grid, nmul]
            ngrid = x.shape[1]
            larg = hi - lo
            REG.setdefault(name, []).append({
                "media": x.mean(dim=(0, 2)).numpy(),
                "min_nmul": x.mean(0).min(1).values.numpy(),
                "max_nmul": x.mean(0).max(1).values.numpy(),
                "frac_lim_inf": (x <= lo + BORDA * larg).float().mean(dim=(0, 2)).numpy(),
                "frac_lim_sup": (x >= hi - BORDA * larg).float().mean(dim=(0, 2)).numpy(),
            })
        ORDEM.append(ngrid)
    return out


def salvar(saida, gage_path):
    os.makedirs(saida, exist_ok=False)
    n = sum(ORDEM)
    print(f"lotes gravados: {len(ORDEM)}; bacias gravadas: {n}")
    df = pd.DataFrame({"idx": np.arange(n)})
    if gage_path and os.path.exists(gage_path):
        g = np.load(gage_path, allow_pickle=True).astype(str)
        if len(g) == n:
            df["Gauge-ID"] = g
        else:
            print(f"[ATENÇÃO] gage_id tem {len(g)} bacias, gravadas {n}: ordem não conferida")
    linhas = []
    for name, lotes in REG.items():
        for k in ["media", "min_nmul", "max_nmul", "frac_lim_inf", "frac_lim_sup"]:
            df[f"{name}__{k}"] = np.concatenate([l[k] for l in lotes])
        m = df[f"{name}__media"]
        li, ls = df[f"{name}__frac_lim_inf"], df[f"{name}__frac_lim_sup"]
        linhas.append({"parametro": name, "mediana": m.median(), "p10": m.quantile(0.1),
                       "p90": m.quantile(0.9), "min": m.min(), "max": m.max(),
                       "bacias_>50%_no_lim_inf": int((li > 0.5).sum()),
                       "bacias_>50%_no_lim_sup": int((ls > 0.5).sum())})
    df.to_csv(os.path.join(saida, "parametros_por_bacia.csv"), index=False)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(saida, "resumo_parametros.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print(res.to_string(index=False))


def main():
    Hspf._descale_phy_parameters = _gravador
    saida = None
    gage = None
    for a in sys.argv[1:]:
        if a.startswith("output_dir="):
            saida = a.split("=", 1)[1]
        if a.startswith("observations.gage_info="):
            gage = a.split("=", 1)[1]
    if saida is None:
        raise SystemExit("ERRO: passe output_dir=... entre os argumentos")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import dmg.__main__ as dm
    # dmg/__main__.py define DMG_VERSION só sob `if __name__ == '__main__'`; a config
    # de log do Hydra usa ${oc.env:DMG_VERSION}. Mesmo valor que o dMG usaria.
    os.environ.setdefault("DMG_VERSION", dm.__version__)
    # Importado como módulo, o Hydra resolve config_path='./../../conf/' como módulo
    # Python ('dmg.........conf') e falha; passa a pasta conf/ como caminho absoluto.
    conf = os.path.abspath(os.path.join(os.path.dirname(dm.__file__), "..", "..", "conf"))
    if not os.path.isdir(conf):
        raise SystemExit(f"ERRO: pasta conf/ do dMG não encontrada: {conf}")
    print(f"config-path: {conf}")
    sys.argv = ["dmg", "--config-path", conf] + sys.argv[1:]
    try:
        dm.main()
    except SystemExit:
        pass
    if not ORDEM:
        raise SystemExit("ERRO: nenhum parâmetro gravado (o modelo rodou?)")
    salvar(os.path.join(saida, "parametros"), gage)
    print("PARAMETROS_CONCLUIDO")


if __name__ == "__main__":
    main()
