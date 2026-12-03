@echo off
REM vo_19_pacote_drive.bat - Projeto dHSPF, frente vo_ (NO3 com vazao observada)
REM Monta a pasta de dados para compartilhar no Google Drive (pickle, folds, NO3 observado,
REM vazao, checkpoints e simulacoes dos 32 experimentos), com os MESMOS caminhos relativos
REM que o README do repositorio espera. Apenas COPIA: nada e movido ou apagado no projeto.
REM Uso (Anaconda Prompt):  scripts\vo_19_pacote_drive.bat
REM Depois: enviar a pasta DESTINO ao Google Drive e compartilhar o link.
setlocal enabledelayedexpansion

REM ---- caminhos (ajuste se necessario) ------------------------------------------
set RAIZ=C:\Users\Ivan\Desktop\HSPF
set DESTINO=C:\Users\Ivan\Desktop\HSPF_compartilhar
set SAI=modelo\saidas\n_vazao_obs

REM ---- experimentos: temporal (2) + PUB 2 modelos x 3 sementes x 5 folds (30) -----
set EXPS=A2_nse LSTM_nse
for %%P in (A2_nse_f A2v_s2_f A2v_s3_f LSTM_nse_f LSTMn_s2_f LSTMn_s3_f) do (
    for %%K in (0 1 2 3 4) do set EXPS=!EXPS! %%P%%K
)

if exist "%DESTINO%" (
    echo ERRO: %DESTINO% ja existe. Apague ou renomeie antes de rodar de novo.
    exit /b 1
)
set OPC=/NJH /NJS /NFL /NDL /NP /R:1 /W:1

echo [1/3] Entradas do modelo e dados auxiliares ...
robocopy "%RAIZ%\%SAI%\vo_06_pickle" "%DESTINO%\%SAI%\vo_06_pickle" iwand_nitrogen_vo.pkl vo_06_metadados.json %OPC%
robocopy "%RAIZ%\dados\02_modelo_input" "%DESTINO%\dados\02_modelo_input" folds.npy gage_id.npy %OPC%
robocopy "%RAIZ%\%SAI%\vo_09_climatologia" "%DESTINO%\%SAI%\vo_09_climatologia" no3_mgNL.npy r0_media_treino.npy %OPC%
robocopy "%RAIZ%\%SAI%\vo_18_vazao" "%DESTINO%\%SAI%\vo_18_vazao" vazao_iwand_911.npz %OPC%

echo [2/3] Checkpoints (ep100), normalizacao e simulacoes de teste ...
set FALTA=
for %%E in (%EXPS%) do (
    set ORIG=%RAIZ%\%SAI%\vo_07_%%E
    set DEST=%DESTINO%\%SAI%\vo_07_%%E
    if not exist "!ORIG!" (
        set FALTA=!FALTA! %%E
    ) else (
        robocopy "!ORIG!" "!DEST!" experimento.txt %OPC%
        robocopy "!ORIG!\model" "!DEST!\model" *_ep100.pt normalization_statistics.json /XF trainer_state_* %OPC%
        for /d %%T in ("!ORIG!\teste_ep100_*") do robocopy "%%T\sim" "!DEST!\%%~nxT\sim" *.npy /XF *_copia.npy %OPC%
    )
)
if defined FALTA echo ATENCAO: pastas nao encontradas:%FALTA%

echo [3/3] Conferencia ...
for %%F in ("%DESTINO%\%SAI%\vo_06_pickle\iwand_nitrogen_vo.pkl" "%DESTINO%\dados\02_modelo_input\folds.npy" "%DESTINO%\%SAI%\vo_09_climatologia\no3_mgNL.npy" "%DESTINO%\%SAI%\vo_18_vazao\vazao_iwand_911.npz") do (
    if not exist %%F echo FALTA: %%F
)
powershell -NoProfile -Command "$f = Get-ChildItem -LiteralPath '%DESTINO%' -Recurse -File; 'arquivos: {0}   total: {1:N2} GB' -f $f.Count, (($f | Measure-Object Length -Sum).Sum/1GB); Get-ChildItem -LiteralPath '%DESTINO%\%SAI%' -Directory | ForEach-Object { $n = (Get-ChildItem -LiteralPath $_.FullName -Recurse -File -Filter *.pt).Count; $s = (Get-ChildItem -LiteralPath $_.FullName -Recurse -File -Filter no3_conc.npy).Count; '{0,-22} ckpt {1}  no3_conc {2}' -f $_.Name, $n, $s }"
endlocal
