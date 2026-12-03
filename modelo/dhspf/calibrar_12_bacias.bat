@echo off
REM Calibracao por gradiente do dHSPF nas 12 bacias de teste (sem rede neural).
REM Uso (Anaconda Prompt, ambiente dmgb_cuda):
REM     cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf
REM     calibrar_12_bacias.bat
REM Leva ~30-40 min. Se for interrompido, rode de novo: retoma do ultimo ponto de controle.
REM Para recomecar do zero, apague saidas\calibracao_12\ponto_controle.pt
set PASTA=%CD%
set SAIDA=%PASTA%\..\saidas\calibracao_12
if not exist "%PASTA%\..\saidas\primeira_simulacao\bacias_teste.npz" ( echo ERRO: rode antes primeira_simulacao.bat & exit /b 1 )
if not exist "%SAIDA%" mkdir "%SAIDA%"
set PYTHONPATH=%PASTA%\src;%PASTA%
python -u calibrar_12_bacias.py
echo.
echo Pronto. Log e resultados em %SAIDA%
