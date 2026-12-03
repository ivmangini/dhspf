@echo off
REM Verificacao do pickle da E7 pelo lado do modelo (so leitura dos dados).
REM Uso (Anaconda Prompt): cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf  e  verificar_pickle_modelo.bat
call conda activate dhspf-dados
if errorlevel 1 ( echo ERRO: nao consegui ativar dhspf-dados & exit /b 1 )
python verificar_pickle_modelo.py
call conda activate dmgb_cuda
