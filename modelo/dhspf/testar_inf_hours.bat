@echo off
REM Teste da opcao C (2026-11-11): dHSPF dPL com a chuva diaria concentrada em 6 h para a infiltracao.
REM Mesma configuracao do treino dHSPF anterior (PET original, 300 iteracoes); muda so inf_hours.
REM Uso (Anaconda Prompt, ambiente dmgb_cuda):  cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf  e  testar_inf_hours.bat
REM Passo 1: testes do codigo (~2 min). Passo 2: treino (~1 h). Se interromper, rode de novo: retoma.
set PASTA=%CD%
set HSP2_SRC=C:\Users\Ivan\Desktop\HSPF\HSPsquared-master\src
set PYTHONPATH=%PASTA%\src;%PASTA%
echo === 1: testes ===
python -m pytest -q -k "inf_hours or mass_balance or hspf_model" > resultado_pytest_inf.txt 2>&1
set ERRT=%ERRORLEVEL%
type resultado_pytest_inf.txt
if not "%ERRT%"=="0" ( echo ERRO: algum teste falhou, veja resultado_pytest_inf.txt & exit /b 1 )
echo === 2: treino dHSPF, inf_hours = 6 ===
python -u treinar_dpl.py --modelo hspf --pet original --inf_hours 6
echo.
echo Pronto. Resultados em %PASTA%\..\saidas\dpl_vazao\treino_hspf_original_inf6h_s0
