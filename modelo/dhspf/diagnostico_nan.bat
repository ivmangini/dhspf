@echo off
REM Uso: conda activate dmgb_cuda ; cd ...\HSPF\modelo\dhspf ; diagnostico_nan.bat
set PYTHONPATH=%CD%\src;%CD%
python diagnostico_nan.py > resultado_diagnostico.txt 2>&1
echo Pronto. Resultado em %CD%\resultado_diagnostico.txt
