@echo off
REM Uso: conda activate dmgb_cuda ; cd ...\HSPF\modelo\dhspf ; diagnostico_nan_neve.bat
set PYTHONPATH=%CD%\src;%CD%
python diagnostico_nan_neve.py > resultado_diagnostico_neve.txt 2>&1
echo Pronto. Resultado em %CD%\resultado_diagnostico_neve.txt
