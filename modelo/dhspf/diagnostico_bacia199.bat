@echo off
set PYTHONPATH=%CD%\src;%CD%
python diagnostico_bacia199.py > resultado_bacia199.txt 2>&1
echo Pronto. Resultado em %CD%\resultado_bacia199.txt
