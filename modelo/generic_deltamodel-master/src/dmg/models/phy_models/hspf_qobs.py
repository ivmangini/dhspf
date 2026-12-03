"""Ponte dMG -> HspfQobs (Projeto dHSPF, frente vazão observada, 2026-11-24; decisão D33).

Cópia da ponte `hspf.py` (2026-11-17), trocando só a classe reexportada.

O dMG procura modelos físicos primeiro no hydrodl2 e depois neste diretório
(`dmg/core/utils/factory.py`, `import_phy_model` -> `load_component`): para o nome
`HspfQobs` ele carrega `dmg/models/phy_models/hspf_qobs.py` e pega a classe `HspfQobs`, que é
instanciada como `HspfQobs(config['model']['phy'], device=...)` (`dpl_model.py`).

Este arquivo NÃO contém o modelo: só reexporta a classe do pacote do dHSPF
(`<HSPF>/modelo/dhspf/src/dhspf/models/hspf/hspf_qobs.py`), que continua num lugar só.
Se o pacote `dhspf` não estiver instalado no ambiente, o caminho
`<HSPF>/modelo/dhspf/src` é acrescentado ao `sys.path` (derivado da posição deste
arquivo: <HSPF>/modelo/generic_deltamodel-master/src/dmg/models/phy_models/).
Arquivo novo; nenhum arquivo existente do dMG é alterado.
"""

import os
import sys

try:
    from dhspf.models.hspf.hspf_qobs import HspfQobs  # noqa: F401
except ImportError:
    _aqui = os.path.dirname(os.path.abspath(__file__))
    _src_dhspf = os.path.abspath(
        os.path.join(_aqui, '..', '..', '..', '..', '..', 'dhspf', 'src'))
    if not os.path.isdir(os.path.join(_src_dhspf, 'dhspf')):
        raise ImportError(
            f"Pacote dhspf não encontrado (instalado ou em {_src_dhspf}).")
    sys.path.insert(0, _src_dhspf)
    from dhspf.models.hspf.hspf_qobs import HspfQobs  # noqa: F401,E402

__all__ = ['HspfQobs']
