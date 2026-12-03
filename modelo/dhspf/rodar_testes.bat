@echo off
REM Roda os testes do dHSPF e grava o resultado em resultado_pytest.txt
REM Uso (no Anaconda Prompt, com o ambiente dmgb_cuda ativo):
REM     cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf
REM     rodar_testes.bat              (todos os testes)
REM     rodar_testes.bat -k tsnow     (so os testes com 'tsnow' no nome)
set HSP2_SRC=C:\Users\Ivan\Desktop\HSPF\HSPsquared-master\src
if not exist "%HSP2_SRC%\hsp2\hsp2\PWATER.py" (
    echo ERRO: nao encontrei %HSP2_SRC%\hsp2\hsp2\PWATER.py
    echo Confira se o HSPsquared esta em HSPF\HSPsquared-master
    exit /b 1
)
REM usa o codigo direto da pasta, sem instalar nada no ambiente
set PYTHONPATH=%CD%\src;%CD%
python -m pytest --version >nul 2>&1
if errorlevel 1 (
    echo ERRO: pytest nao esta instalado neste ambiente. Rode:  pip install pytest
    exit /b 1
)
python -c "import torch, numpy; print('torch', torch.__version__, '| numpy', numpy.__version__, '| cuda', torch.cuda.is_available())" > resultado_pytest.txt 2>&1
python -m pytest -q -rs --durations=10 %* >> resultado_pytest.txt 2>&1
echo.
echo Pronto. Resultado gravado em %CD%\resultado_pytest.txt
type resultado_pytest.txt | more
