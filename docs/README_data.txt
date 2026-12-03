dHSPF - data package for the nitrate (NO3-N) model with observed streamflow
==========================================================================
Ivan Mangini (UNICAMP), December 2026. Code: GitHub repository ivmangini/dhspf (private; see README.md there).

Folder names are in Portuguese because they mirror the project structure that the code expects.
Copy this package into the root of the cloned repository (same relative paths), or point the
scripts to it with --raiz <this folder>.

Glossary of folder names
------------------------
dados                      = data
dados/02_modelo_input      = model input files (folds.npy: spatial fold 0-4 of each basin; gage_id.npy: gauge IDs)
modelo/saidas              = model outputs
n_vazao_obs                = nitrate model driven by observed USGS streamflow ("vazao observada")
vo_06_pickle               = model input pickle (forcings, targets, attributes) and its metadata
vo_07_<EXP>                = one trained experiment (see list below)
   experimento.txt         = training settings (config, pickle, batch size, nmul, fold, seed)
   model/                  = checkpoint at epoch 100 (*_ep100.pt) and input normalization statistics
   teste_ep100_<job>/sim/  = test simulations 2008-2017 (.npy, shape [days, basins, 1])
vo_09_climatologia         = observed NO3-N (no3_mgNL.npy, [911 basins, days], mg-N/L, NaN = no sample)
                             and training-period mean per basin (r0_media_treino.npy, NaN = no NO3 in training)
vo_18_vazao                = daily streamflow (vazao_iwand_911.npz): gauge_id, datas (dates), q_tot (mm/day,
                             gaps filled), q_marca (0 observed, 1 interpolated, 2 LSTM-filled, 3 missing), q_obs

Basins: 911 IWAND-Nitrogen basins, alphabetical order of Gauge-ID (same order in every array).
Daily series start on 1980-01-01. Training 1981-2007, test 2008-2017.
Load (kg-N/ha/day) = concentration (mg/L) x streamflow (mm/day) x 0.01.

Experiments (vo_07_<EXP>)
-------------------------
Temporal test (all basins, trained 1981-2007, tested 2008-2017):
  A2_nse          dHSPF HspfQobs, variant A2 (IOQC, AOQC daily from the LSTM), NSE loss, seed 111111
  LSTM_nse        pure LSTM, same inputs and NSE loss, seed 111111
Spatial test (PUB): basins of fold k have no NO3 target during training; each basin is evaluated
with the run of the fold where it was hidden.
  A2_nse_f0..f4     A2, seed 111111 (time loop)
  A2v_s2_f0..f4     A2, seed 222222 (vectorized PQUAL, same equations)
  A2v_s3_f0..f4     A2, seed 333333 (vectorized PQUAL)
  LSTM_nse_f0..f4   LSTM, seed 111111
  LSTMn_s2_f0..f4   LSTM, seed 222222
  LSTMn_s3_f0..f4   LSTM, seed 333333

Result tables: scripts/analise/an_01_temporal.py and an_02_pub.py in the repository.
