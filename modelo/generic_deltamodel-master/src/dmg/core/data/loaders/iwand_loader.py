"""
IwandLoader — carregador do IWAND-Nitrogen para o dMG (projeto dHSPF, Fase 0b).

Arquivo NOVO em `src/dmg/core/data/loaders/iwand_loader.py`. Nenhum arquivo do
dMG é alterado: o `factory.load_component` encontra esta classe pelo nome do
config (`data_loader: IwandLoader` -> `iwand_loader.py`).

Base: `HydroLoader` (`hydro_loader.py`). Reaproveita normalização, montagem dos
tensores e conversão de unidades; muda apenas o que o IWAND exige:

1. Nome do conjunto: o `HydroLoader.__init__` só aceita os nomes de uma lista
   fixa (`supported_data`). Aqui a lista é estendida com `iwand_nitrogen`.
2. Alvo: o pickle tem 2 colunas [q_mm_dia, NO3_mgNL], mas o dMG só suporta um
   alvo e usa sempre a coluna 0 (`model_handler.py`, l. 59; `trainer.py`,
   l. 702-706). O `HydroLoader.read_data` devolve todas as colunas. Aqui o alvo
   é selecionado pelo nome de `train.target`, traduzido para a coluna do pickle
   por `observations.target_map` (ex.: streamflow -> q_mm_dia).
3. Subconjunto de bacias: o `HydroLoader` usa json + `np.load` sem
   allow_pickle; o `gage_id.npy` do IWAND é array object (decisão D23-1: tratar
   no loader, sem alterar os dados). Nesta versão não há subconjunto: usa as
   911 bacias (protocolo temporal, D23-2). O modo espacial do dMG (test.type:
   spatial) NÃO está implementado e gera erro explícito. Para o teste espacial
   (PUB, folds da D17) usa-se a opção 5.
5. (2026-11-28) `observations.fold_sem_alvo: k` + `observations.folds_path`: no
   escopo de treino, o alvo das bacias do fold k vira NaN (ver iwand_folds.py).
   As bacias seguem simuladas; a avaliação no fold k é feita fora do dMG.
4. O pickle (~900 MB) é lido uma vez por instância e reaproveitado entre os
   escopos (treino/teste).

Contrato dos dados: `claude/dhspf_interface_dados_modelo.md` (projeto).
"""

import logging
import os
import pickle
from typing import Any, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from dmg.core.data.loaders.hydro_loader import HydroLoader
from dmg.core.data.loaders.iwand_folds import ler_fold_sem_alvo, mascarar_alvo

log = logging.getLogger(__name__)

NOMES_IWAND = ['iwand_nitrogen']


class IwandLoader(HydroLoader):
    """Data loader do IWAND-Nitrogen (911 bacias, 1980-2023, diário).

    Chaves extras em `observations` (yaml):
        all_targets : nomes das colunas do alvo no pickle, em ordem.
        target_map  : {nome em train.target: nome da coluna no pickle}.
    """

    # --- 1. Nome do conjunto ------------------------------------------------
    # `HydroLoader.__init__` faz `self.supported_data = [...]` e logo depois
    # testa o nome. A propriedade abaixo intercepta essa atribuição e acrescenta
    # o nome do IWAND, sem copiar o __init__ do HydroLoader.
    @property
    def supported_data(self) -> list[str]:
        return list(getattr(self, '_supported_data', [])) + NOMES_IWAND

    @supported_data.setter
    def supported_data(self, valor: list[str]) -> None:
        self._supported_data = list(valor)

    def __init__(
        self,
        config: dict[str, Any],
        test_split: Optional[bool] = False,
        overwrite: Optional[bool] = False,
        holdout_index: Optional[int] = None,
    ) -> None:
        self._cache_pickle = None
        super().__init__(
            config,
            test_split=test_split,
            overwrite=overwrite,
            holdout_index=holdout_index,
        )

    # --- 3. Teste espacial ainda não implementado --------------------------
    def load_dataset(self) -> None:
        if self.config.get('test', {}).get('type') == 'spatial':
            raise NotImplementedError(
                "IwandLoader: teste espacial (folds da D17) ainda não "
                "implementado. Use o protocolo temporal.",
            )
        super().load_dataset()

    # --- 4. Leitura única do pickle ---------------------------------------
    def _ler_pickle(self, data_path: str) -> tuple[NDArray, NDArray, NDArray]:
        if self._cache_pickle is None:
            with open(data_path, 'rb') as f:
                self._cache_pickle = pickle.load(f)
        return self._cache_pickle

    # --- 2. Seleção do alvo ------------------------------------------------
    def _indices_alvo(self) -> list[int]:
        obs = self.config['observations']
        todos = list(obs.get('all_targets') or [])
        mapa = dict(obs.get('target_map') or {})
        if not todos:
            raise ValueError("observations.all_targets ausente no config.")
        idx = []
        for nome in self.target:
            coluna = mapa.get(nome, nome)
            if coluna not in todos:
                raise ValueError(
                    f"Alvo '{nome}' -> coluna '{coluna}' não está em "
                    f"observations.all_targets {todos}.",
                )
            idx.append(todos.index(coluna))
        return idx

    def read_data(self, scope: Optional[str]) -> tuple[NDArray[np.float32], ...]:
        """Lê o pickle do IWAND e devolve x_phy, c_phy, x_nn, c_nn, target.

        Mesma lógica de `HydroLoader.read_data`, exceto: alvo selecionado por
        nome, sem subconjunto json, pickle lido uma vez.
        """
        obs = self.config['observations']
        data_path = obs.get('data_path')
        if not data_path or not os.path.isfile(data_path):
            raise FileNotFoundError(f"Pickle do IWAND não encontrado: {data_path}")

        tempos = {
            'train': 'train_time',
            'test': 'test_time',
            'sim': 'sim_time',
            'all': 'all_time',
        }
        if scope not in tempos:
            raise ValueError("Scope must be 'train', 'test', 'sim', or 'all'.")
        time = self.config[tempos[scope]]

        all_time = pd.date_range(
            self.config['all_time'][0],
            self.config['all_time'][-1],
            freq='D',
        )
        idx_start = all_time.get_loc(time[0])
        idx_end = all_time.get_loc(time[-1]) + 1

        forcings, target, attributes = self._ler_pickle(data_path)

        # Conferências de forma contra o yaml (falha cedo se o contrato mudar).
        if forcings.shape[1] != len(all_time):
            raise ValueError(
                f"Pickle tem {forcings.shape[1]} dias; observations "
                f"start/end_time dão {len(all_time)}.",
            )
        if forcings.shape[2] != len(self.forcing_names):
            raise ValueError("Número de forçantes difere de observations.all_forcings.")
        if attributes.shape[1] != len(self.attribute_names):
            raise ValueError("Número de atributos difere de observations.all_attributes.")

        def indices(nomes, disponiveis, rotulo):
            out = []
            for n in nomes:
                if n not in disponiveis:
                    raise ValueError(f"{rotulo} '{n}' não está na lista do yaml.")
                out.append(disponiveis.index(n))
            return out

        phy_forc_idx = indices(self.phy_forcings, self.forcing_names, 'Forçante')
        phy_attr_idx = indices(self.phy_attributes, self.attribute_names, 'Atributo')
        nn_forc_idx = indices(self.nn_forcings, self.forcing_names, 'Forçante')
        nn_attr_idx = indices(self.nn_attributes, self.attribute_names, 'Atributo')
        alvo_idx = self._indices_alvo()

        # [bacia, tempo, var] -> [tempo, bacia, var]; cópias para não alterar o cache.
        f_sel = np.transpose(forcings[:, idx_start:idx_end], (1, 0, 2))
        x_phy = np.ascontiguousarray(f_sel[:, :, phy_forc_idx], dtype=np.float32)
        x_nn = np.ascontiguousarray(f_sel[:, :, nn_forc_idx], dtype=np.float32)
        c_phy = np.ascontiguousarray(attributes[:, phy_attr_idx], dtype=np.float32)
        c_nn = np.ascontiguousarray(attributes[:, nn_attr_idx], dtype=np.float32)
        y = np.transpose(target[:, idx_start:idx_end][:, :, alvo_idx], (1, 0, 2))
        y = np.ascontiguousarray(y, dtype=np.float32)

        log.info(
            "IwandLoader[%s]: %d dias x %d bacias; alvo %s (colunas %s); "
            "NaN no alvo %.2f%%",
            scope, y.shape[0], y.shape[1], self.target, alvo_idx,
            100.0 * float(np.isnan(y).mean()),
        )

        # Teste espacial por máscara do alvo (opção 5; só no treino).
        k_fold, folds = ler_fold_sem_alvo(obs)
        if k_fold is not None and scope == 'train':
            y, n_bac, n_rem = mascarar_alvo(y, folds, k_fold)
            log.info(
                "IwandLoader[train]: fold_sem_alvo=%d -> alvo NaN em %d bacias "
                "(%d valores removidos); NaN no alvo agora %.2f%%",
                k_fold, n_bac, n_rem, 100.0 * float(np.isnan(y).mean()),
            )

        # Conversão de unidade do HydroLoader (no IWAND: target_unit = mm/d,
        # conversão nula; exige area_name entre os atributos da rede).
        y = self.flow_conversion(c_nn, y, scope=scope)

        return x_phy, c_phy, x_nn, c_nn, y
