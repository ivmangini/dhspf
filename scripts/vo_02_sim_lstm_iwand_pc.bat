@echo off
REM =============================================================================
REM vo_02_sim_lstm_iwand_pc.bat — Projeto dHSPF, frente "vazão observada" (passo 2, D30)
REM
REM Simula a vazão com a LSTM pura/IWAND já treinada (época 300, D25) em TODO o
REM calendário 1980-01-01..2023-12-31 (mode=sim do dMG), para preencher as lacunas
REM da vazão observada (opção híbrida, D30). O dMG retira os 365 dias de aquecimento:
REM a série sai de 1980-12-31 a 2023-12-31 (15.706 dias; 1980 tem 366 dias). Corrigido 2026-11-23.
REM
REM Nada é alterado no treino original: checkpoint e normalização são COPIADOS para
REM a pasta nova; a pasta nova é recusada se já existir. Config científica = a do
REM treino (config_lstm_iwand.yaml), só com mode=sim e o período de simulação.
REM
REM Rodar no PC (env dmgb_cuda), a partir de qualquer pasta:
REM   C:\Users\Ivan\Desktop\HSPF\scripts\vo_02_sim_lstm_iwand_pc.bat
REM =============================================================================

REM ---------------- caminhos (editar aqui) ----------------
set RAIZ=C:\Users\Ivan\Desktop\HSPF
set TREINO=%RAIZ%\modelo\saidas\fase0b_lstm_iwand
set EPOCA=300
set SAIDA=%RAIZ%\modelo\saidas\n_vazao_obs\vo_02_sim_lstm_ep300
set DADOS=%RAIZ%\dados\02_modelo_input
set DMG=%RAIZ%\modelo\generic_deltamodel-master
REM ---------------------------------------------------------

if exist "%SAIDA%" (
  echo ERRO: pasta de saida ja existe: %SAIDA%
  exit /b 3
)
for %%F in ("%TREINO%\model\cudnnlstmmodel_ep%EPOCA%.pt" "%TREINO%\model\normalization_statistics.json" "%DADOS%\iwand_nitrogen.pkl") do (
  if not exist %%F (
    echo ERRO: arquivo ausente: %%F
    exit /b 2
  )
)

mkdir "%SAIDA%\model"
copy "%TREINO%\model\cudnnlstmmodel_ep%EPOCA%.pt" "%SAIDA%\model\" >nul || exit /b 5
copy "%TREINO%\model\normalization_statistics.json" "%SAIDA%\model\" >nul || exit /b 5
certutil -hashfile "%SAIDA%\model\cudnnlstmmodel_ep%EPOCA%.pt" SHA256

cd /d "%DMG%" || exit /b 6
python -u -m dmg --config-name config_lstm_iwand ^
  mode=sim ^
  test.test_epoch=%EPOCA% ^
  sim.start_time=1980/01/01 ^
  sim.end_time=2023/12/31 ^
  sim.batch_size=15 ^
  device=cuda ^
  gpu_id=0 ^
  model_dir=null ^
  "output_dir=%SAIDA:\=/%" ^
  "run_dir=%SAIDA:\=/%/hydra_sim"
set COD=%ERRORLEVEL%
echo dmg terminou com codigo %COD%
if not "%COD%"=="0" exit /b %COD%

python -c "import numpy as np; a=np.load(r'%SAIDA%\sim\streamflow.npy'); print('streamflow.npy', a.shape, a.dtype, 'NaN', int(np.isnan(a).sum()), 'min', float(np.nanmin(a)), 'mediana', float(np.nanmedian(a)), 'max', float(np.nanmax(a)))"
echo SIMULACAO_CONCLUIDA
