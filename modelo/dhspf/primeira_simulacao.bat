@echo off
REM Primeira simulacao de vazao do dHSPF com dados reais (sem rede neural).
REM Uso (Anaconda Prompt):  cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf
REM                         primeira_simulacao.bat
REM Passo 1 roda no ambiente dhspf-dados (le o parquet da E1); passo 2 no dmgb_cuda.
set PASTA=%CD%
set SAIDA=%PASTA%\..\saidas\primeira_simulacao
if not exist "%SAIDA%" mkdir "%SAIDA%"
if exist "%SAIDA%\bacias_teste.npz" ( echo Passo 1 ja feito: bacias_teste.npz existe ^(apague-o para refazer^) & goto passo2 )
call conda activate dhspf-dados
if errorlevel 1 ( echo ERRO: nao consegui ativar dhspf-dados & exit /b 1 )
echo === Passo 1: preparar bacias (dhspf-dados) ===
python preparar_bacias_teste.py > "%SAIDA%\log_passo1.txt" 2>&1
set ERR1=%ERRORLEVEL%
type "%SAIDA%\log_passo1.txt"
if not "%ERR1%"=="0" ( echo ERRO no passo 1 & call conda activate dmgb_cuda & exit /b 1 )
call conda activate dmgb_cuda
:passo2
echo === Passo 2: simular (dmgb_cuda; pode levar alguns minutos) ===
set PYTHONPATH=%PASTA%\src;%PASTA%
python primeira_simulacao.py > "%SAIDA%\log_passo2.txt" 2>&1
type "%SAIDA%\log_passo2.txt"
echo.
echo Pronto. Logs e resultados em %SAIDA%
