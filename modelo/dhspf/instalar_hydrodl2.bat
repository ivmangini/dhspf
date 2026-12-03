@echo off
REM Instala o hydrodl2 v1.4.0 (zip do projeto dHSPF) no ambiente ATIVO.
REM Uso (Anaconda Prompt):
REM     conda activate dmgb_cuda
REM     cd C:\Users\Ivan\Desktop\HSPF\modelo\dhspf
REM     instalar_hydrodl2.bat
REM Desfazer:  pip uninstall hydrodl2
setlocal
set MODELO=C:\Users\Ivan\Desktop\HSPF\modelo
set ZIP=%MODELO%\hydrodl2-master.zip
set DEST=%MODELO%\hydrodl2-master

if "%CONDA_DEFAULT_ENV%" NEQ "dmgb_cuda" (
    echo ERRO: ative o ambiente primeiro:  conda activate dmgb_cuda
    exit /b 1
)
if not exist "%ZIP%" (
    echo ERRO: nao encontrei %ZIP%
    exit /b 1
)

echo [1/4] Extraindo o hydrodl2 em %MODELO% ...
if exist "%DEST%" (
    echo       pasta %DEST% ja existe - nao vou sobrescrever.
) else (
    powershell -NoProfile -Command "Expand-Archive -Path '%ZIP%' -DestinationPath '%MODELO%'"
    if errorlevel 1 ( echo ERRO na extracao & exit /b 1 )
)

echo [2/4] Dependencias leves (tqdm, platformdirs) - torch e numpy NAO sao alterados ...
python -m pip install tqdm platformdirs
if errorlevel 1 ( echo ERRO no pip & exit /b 1 )

echo [3/4] Instalando hydrodl2 v1.4.0 sem dependencias automaticas ...
REM o zip nao tem historico git; a versao e informada aqui (zip = tag v1.4.0)
set SETUPTOOLS_SCM_PRETEND_VERSION=1.4.0
python -m pip install --no-deps -e "%DEST%"
if errorlevel 1 ( echo ERRO na instalacao & exit /b 1 )

echo [4/4] Conferindo versoes ...
python -c "import torch, numpy; print('torch', torch.__version__, '| numpy', numpy.__version__)"
echo.
echo Na primeira importacao o hydrodl2 mostra a LICENCA (uso nao comercial, Penn State)
echo e pede que voce digite Yes. A decisao e sua.
echo.
python -c "import hydrodl2; print('hydrodl2', hydrodl2.__version__, 'instalado. Modelos:', hydrodl2.available_models())"
endlocal
