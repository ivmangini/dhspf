@echo off
REM Uso: conda activate dmgb_cuda ; cd ...\HSPF\modelo\dhspf ; desempenho.bat
set PYTHONPATH=%CD%\src;%CD%
python desempenho.py > resultado_desempenho.txt 2>&1
type resultado_desempenho.txt
echo.
echo Pronto. Resultado em %CD%\resultado_desempenho.txt
