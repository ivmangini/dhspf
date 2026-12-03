@echo off
REM Uso: conda activate dmgb_cuda ; cd ...\HSPF\modelo\dhspf ; desempenho_pqual.bat
set PYTHONPATH=%CD%\src;%CD%
python desempenho_pqual.py > resultado_desempenho_pqual.txt 2>&1
type resultado_desempenho_pqual.txt
echo.
echo Pronto. Resultado em %CD%\resultado_desempenho_pqual.txt
