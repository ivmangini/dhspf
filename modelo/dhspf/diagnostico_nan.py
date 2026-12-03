"""Diagnostico: onde aparece o gradiente nao finito em test_snow_forward_backward[1].

Reproduz exatamente as entradas do teste (mesma semente), lista quais parametros
recebem NaN/inf e roda o detector de anomalias do PyTorch, que mostra a linha do
calculo (forward) que originou o NaN no backward.
"""
import traceback
import warnings

import torch

warnings.filterwarnings('ignore', message='Hspf: provisional')  # mantem os avisos do detector de anomalias
from tests.test_hspf_model import Hspf, _snow_config, _snow_inputs  # noqa: E402


def rodar(model, x, params):
    p = params.detach().clone().requires_grad_(True)
    out = model(x, p)
    out['streamflow'].sum().backward()
    return p.grad, out


for snopfg in (1, 0):
    print(f'\n================ SNOPFG = {snopfg} ================')
    m = Hspf(_snow_config(snopfg), device=torch.device('cpu'))
    x, params = _snow_inputs(m)
    g, out = rodar(m, x, params)
    bad = ~torch.isfinite(g)
    print('gradientes nao finitos:', int(bad.sum()), '| NaN:', int(torch.isnan(g).sum()),
          '| inf:', int(torch.isinf(g).sum()), '| total:', g.numel())
    names = list(m.parameter_bounds)
    n, nmul = len(names), m.nmul
    if bad.any():
        por_param = {}
        for t, b, c in bad.nonzero().tolist():
            nome = names[c // nmul] if c < n * nmul else 'roteamento'
            por_param.setdefault(nome, set()).add(b)
        print('parametros afetados (bacias):', {k: sorted(v) for k, v in por_param.items()})
        tb = sorted({t for t, _, _ in bad.nonzero().tolist()})
        print('passos de tempo com NaN no grad (primeiros 20):', tb[:20])
        for k in ('SWE', 'snowmelt_yield', 'snowfall', 'streamflow'):
            v = out[k]
            print(f'  {k}: min {float(v.min()):.4g} max {float(v.max()):.4g}')
        print('\n--- detector de anomalias (traceback do forward que gerou o NaN) ---')
        torch.autograd.set_detect_anomaly(True)
        try:
            rodar(m, x, params)
            print('o detector NAO disparou (o NaN pode vir de inf*0 fora do grafo)')
        except Exception:
            traceback.print_exc()
        torch.autograd.set_detect_anomaly(False)
