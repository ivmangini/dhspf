"""
iwand_folds.py — teste espacial "esconder o alvo do fold" para o IwandLoader
(projeto dHSPF, frente vazão observada, 2026-11-28; opção B aprovada pelo usuário).

Arquivo NOVO em `src/dmg/core/data/loaders/`. Não altera o núcleo do dMG.

Ideia: para avaliar em bacias não vistas (PUB) sem usar o modo espacial do dMG,
o NO3 das bacias do fold k vira NaN SÓ no escopo de treino. O modelo continua
rodando nas 911 bacias (a rede vê atributos e clima delas, como numa bacia sem
medição), mas a perda nunca usa o alvo dessas bacias. No teste, todas as bacias
são simuladas e a avaliação é feita fora do dMG só nas bacias do fold k.

Folds: `observations.folds_path` (dados/02_modelo_input/folds.npy; int, uma
entrada por bacia, 0..4; decisão D17). Fold escolhido: `observations.fold_sem_alvo`
(int; null/ausente = desligado).
"""

from typing import Any, Optional

import numpy as np


def ler_fold_sem_alvo(obs: dict[str, Any]) -> tuple[Optional[int], Optional[np.ndarray]]:
    """Devolve (k, folds) se `fold_sem_alvo` estiver ligado; senão (None, None)."""
    k = obs.get('fold_sem_alvo', None)
    if k is None:
        return None, None
    k = int(k)
    caminho = obs.get('folds_path')
    if not caminho:
        raise ValueError("fold_sem_alvo definido, mas observations.folds_path ausente.")
    folds = np.asarray(np.load(caminho, allow_pickle=False)).astype(int).ravel()
    if k not in set(folds.tolist()):
        raise ValueError(f"fold_sem_alvo={k} não existe em {caminho} (folds {sorted(set(folds.tolist()))}).")
    return k, folds


def mascarar_alvo(y: np.ndarray, folds: np.ndarray, k: int) -> tuple[np.ndarray, int, int]:
    """Copia y [tempo, bacia, alvo] com NaN nas bacias do fold k.

    Devolve (y_mascarado, n_bacias_mascaradas, n_valores_removidos).
    """
    if y.ndim != 3:
        raise ValueError(f"y deve ser [tempo, bacia, alvo]; forma {y.shape}.")
    if folds.shape[0] != y.shape[1]:
        raise ValueError(f"folds tem {folds.shape[0]} bacias; alvo tem {y.shape[1]}.")
    sel = folds == k
    out = np.array(y, dtype=y.dtype, copy=True)
    n_rem = int(np.isfinite(out[:, sel, :]).sum())
    out[:, sel, :] = np.nan
    return out, int(sel.sum()), n_rem
