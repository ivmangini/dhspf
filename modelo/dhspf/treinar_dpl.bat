@echo off
REM Primeiro treino dPL com vazao (rede MLP: atributos -> parametros).
REM Uso (Anaconda Prompt, ambiente dmgb_cuda):  cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf  e  treinar_dpl.bat
REM Ordem: 0) preparar dados (dhspf-dados)  1) dHBV PET original  2) dHBV PET sem tendencia  3) dHSPF PET original
REM Tempo estimado: ~20 min (1) + ~20 min (2) + ~1h40 (3). Se interromper, rode de novo: cada parte retoma.
set PASTA=%CD%
set SAIDA=%PASTA%\..\saidas\dpl_vazao
if not exist "%SAIDA%" mkdir "%SAIDA%"
if exist "%SAIDA%\dados_dpl.npz" ( echo Passo 0 ja feito: dados_dpl.npz existe & goto treino )
call conda activate dhspf-dados
if errorlevel 1 ( echo ERRO: nao consegui ativar dhspf-dados & exit /b 1 )
echo === 0: preparar bacias (dhspf-dados) ===
python preparar_bacias_dpl.py > "%SAIDA%\log_preparo.txt" 2>&1
set ERR0=%ERRORLEVEL%
type "%SAIDA%\log_preparo.txt"
call conda activate dmgb_cuda
if not "%ERR0%"=="0" ( echo ERRO no passo 0 & exit /b 1 )
:treino
set PYTHONPATH=%PASTA%\src;%PASTA%
echo === 1: dHBV, PET original ===
python -u treinar_dpl.py --modelo hbv --pet original
if errorlevel 1 ( echo ERRO na parte 1 & exit /b 1 )
echo === 2: dHBV, PET sem tendencia ===
python -u treinar_dpl.py --modelo hbv --pet sem_tendencia
if errorlevel 1 ( echo ERRO na parte 2 & exit /b 1 )
echo === 3: dHSPF, PET original ===
python -u treinar_dpl.py --modelo hspf --pet original
echo.
echo Pronto. Resultados em %SAIDA%\treino_*
