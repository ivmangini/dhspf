@echo off
REM Calibracao v2 nas 12 bacias: (A) dHSPF com inicio no interior das faixas e INFILT 0,05;
REM (B) linha de base dHBV 1.0 (hydrodl2), mesma calibracao. Ambiente dmgb_cuda.
REM Uso: cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf  e  calibrar_v2.bat
REM Tempo estimado: ~35 min (A) + ~10 min (B). Se interromper, rode de novo: retoma.
set PASTA=%CD%
if not exist "%PASTA%\..\saidas\primeira_simulacao\bacias_teste.npz" ( echo ERRO: rode antes primeira_simulacao.bat & exit /b 1 )
set PYTHONPATH=%PASTA%\src;%PASTA%
echo === A: dHSPF v2 ===
python -u calibrar_12_bacias.py --modelo hspf
if errorlevel 1 ( echo ERRO na parte A & exit /b 1 )
echo === B: dHBV 1.0 ===
python -u calibrar_12_bacias.py --modelo hbv
echo.
echo Pronto. Resultados em %PASTA%\..\saidas\calibracao_12_hspf_v2 e calibracao_12_hbv_v2
