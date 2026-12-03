"""IwandSampler — amostrador do IWAND para o dHSPF (Projeto dHSPF, 2026-11-18; decisão B2).

Igual ao `HydroSampler` do dMG (dmg/core/data/samplers/hydro_sampler.py), mais a
entrada `basin_params` que o `Hspf` aceita em `x_dict['basin_params']` =
{nome: tensor [nbacias]} (unidades inglesas do HSPF; nomes em `Hspf.fixed_params`).

Os valores vêm de atributos FÍSICOS (`c_phy`, crus; ordem = `model.phy.attributes`),
segundo `model.phy.basin_params_from_attributes`, por exemplo:

    basin_params_from_attributes:
      SLSUR: {attribute: TOT_BASIN_SLOPE, factor: 0.01, min: 1.0e-6, max: 10.0}

    valor = clip(atributo * factor, min, max)

TOT_BASIN_SLOPE: "Average slope in percent of all upstream area" (%), Chang et al.
2026, Tabela 2 -> SLSUR (ft/ft) = % / 100. Limites = Min/Max do manual (PWAT-PARM2).

Arquivo novo (`data_sampler: IwandSampler`); o HydroSampler e o resto do dMG não mudam.
Sem `basin_params_from_attributes` no config, o comportamento é idêntico ao HydroSampler.
"""

from typing import Optional

import numpy as np
import torch
from numpy.typing import NDArray

from dmg.core.data.samplers.hydro_sampler import HydroSampler


class IwandSampler(HydroSampler):
    """HydroSampler + `basin_params` (parâmetros fixos por bacia) a partir de `c_phy`."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        phy = config['model'].get('phy') or {}
        self.attr_names = list(phy.get('attributes') or [])
        self.bp_spec = dict(phy.get('basin_params_from_attributes') or {})
        for nome, spec in self.bp_spec.items():
            if spec['attribute'] not in self.attr_names:
                raise ValueError(
                    f"IwandSampler: atributo {spec['attribute']!r} (para {nome}) não está em "
                    f"model.phy.attributes {self.attr_names}")

    def _basin_params(self, c_phy) -> Optional[dict[str, torch.Tensor]]:
        if not self.bp_spec:
            return None
        c = c_phy if torch.is_tensor(c_phy) else torch.as_tensor(np.asarray(c_phy))
        c = c.to(dtype=torch.float32, device=self.device)
        out = {}
        for nome, spec in self.bp_spec.items():
            j = self.attr_names.index(spec['attribute'])
            v = c[:, j] * float(spec.get('factor', 1.0))
            v = torch.clamp(v, min=float(spec.get('min', -float('inf'))),
                            max=float(spec.get('max', float('inf'))))
            out[nome] = v
        return out

    def get_training_sample(
        self,
        dataset: dict[str, NDArray[np.float32]],
        ngrid_train: int,
        nt: int,
    ) -> dict[str, torch.Tensor]:
        sample = super().get_training_sample(dataset, ngrid_train, nt)
        bp = self._basin_params(sample['c_phy'])
        if bp is not None:
            sample['basin_params'] = bp
        return sample

    def get_validation_sample(
        self,
        dataset: dict[str, torch.Tensor],
        i_s: int,
        i_e: int,
    ) -> dict[str, torch.Tensor]:
        sample = super().get_validation_sample(dataset, i_s, i_e)
        bp = self._basin_params(sample['c_phy'])
        if bp is not None:
            sample['basin_params'] = bp
        return sample
