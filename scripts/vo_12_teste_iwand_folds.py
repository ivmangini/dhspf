r"""
vo_12_teste_iwand_folds.py — testes de dmg/core/data/loaders/iwand_folds.py
(teste espacial por máscara do alvo; projeto dHSPF, 2026-11-28).
Importa o módulo direto da pasta dos loaders, sem carregar o pacote dmg.
Rodar no PC:  cd C:\Users\Ivan\Desktop\HSPF
              python -m pytest -q scripts\vo_12_teste_iwand_folds.py
"""
import os
import sys

import numpy as np
import pytest

RAIZ = os.environ.get("HSPF_RAIZ", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "modelo", "generic_deltamodel-master", "src", "dmg",
                                "core", "data", "loaders"))
from iwand_folds import ler_fold_sem_alvo, mascarar_alvo  # noqa: E402


def _dados(tmp_path):
    folds = np.array([0, 1, 2, 0, 1, 2, 0], dtype=np.int32)
    p = tmp_path / 'folds.npy'
    np.save(p, folds)
    y = np.arange(4 * 7 * 1, dtype=np.float32).reshape(4, 7, 1)
    y[0, 1, 0] = np.nan
    return str(p), folds, y


def test_desligado_sem_chave(tmp_path):
    assert ler_fold_sem_alvo({}) == (None, None)
    assert ler_fold_sem_alvo({'fold_sem_alvo': None}) == (None, None)


def test_mascara_so_o_fold(tmp_path):
    p, folds, y = _dados(tmp_path)
    k, f = ler_fold_sem_alvo({'fold_sem_alvo': 1, 'folds_path': p})
    out, nb, nrem = mascarar_alvo(y, f, k)
    assert k == 1 and nb == 2
    assert np.isnan(out[:, folds == 1]).all()
    np.testing.assert_array_equal(out[:, folds != 1], y[:, folds != 1])
    assert nrem == 7  # 2 bacias x 4 dias - 1 NaN já existente
    assert np.isfinite(y[:, 4]).all()  # original intacto


def test_erros(tmp_path):
    p, folds, y = _dados(tmp_path)
    with pytest.raises(ValueError):
        ler_fold_sem_alvo({'fold_sem_alvo': 9, 'folds_path': p})
    with pytest.raises(ValueError):
        ler_fold_sem_alvo({'fold_sem_alvo': 0})
    with pytest.raises(ValueError):
        mascarar_alvo(y[:, :5], folds, 0)


def test_folds_reais_do_projeto():
    """folds.npy da D17: 911 bacias, folds 0–4 com 182–183 bacias."""
    p = os.path.join(RAIZ, "dados", "02_modelo_input", "folds.npy")
    if not os.path.isfile(p):
        pytest.skip("folds.npy não encontrado")
    for k in range(5):
        kk, f = ler_fold_sem_alvo({'fold_sem_alvo': k, 'folds_path': p})
        assert f.shape == (911,) and 182 <= (f == kk).sum() <= 183
