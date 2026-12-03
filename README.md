# dHSPF — differentiable HSPF with parameter learning for river nitrate (NO3-N)

PyTorch rewrite of HSPF modules from HSPsquared (HSP2), coupled to neural networks in the
differentiable parameter learning (dPL) framework of the MHPI `generic_deltamodel` (dMG),
applied to the 911 IWAND-Nitrogen basins used in this project (CONUS).

Author: Ivan Mangini (UNICAMP). Internal research code, shared privately; not a release.

## Repository layout

| Path | Content |
|---|---|
| `modelo/dhspf/` | the `dhspf` package: `src/dhspf/models/hspf/` (`snow.py`, `pwater.py`, `iwater.py`, `pqual.py`, `hspf.py` = hydrology model `Hspf`, `hspf_qobs.py` = nitrate model `HspfQobs`) and `tests/` |
| `modelo/generic_deltamodel-master/` | copy of MHPI dMG with this project's additions (see below) |
| `scripts/` | data pipeline and job scripts (prefixes: `e*` data, `f0*`/`f1*` streamflow model, `vo_*` nitrate with observed streamflow, `qm_*` nitrate with MHPI streamflow) |
| `scripts/analise/` | scripts that recompute the nitrate result tables (`an_01_temporal.py`, `an_02_pub.py`) |
| `docs/` | working logs and figures (in Portuguese) |
| `ambiente/environment.yml` | conda environment of the data pipeline (no torch) |

Additions to dMG (new files unless noted): `src/dmg/core/data/loaders/iwand_loader.py`, `iwand_folds.py`,
`src/dmg/core/data/samplers/iwand_sampler.py`, `src/dmg/models/phy_models/hspf.py` and `hspf_qobs.py`
(bridges to `dhspf`), configs in `conf/` (`config_dhspf_qobs_iwand_a2_nse.yaml`, `config_lstm_no3_iwand_nse.yaml`,
`observations/iwand_nitrogen_vo.yaml`, ...). One change to an existing file: warm-up handling in
`src/dmg/models/wrappers/nn_model.py` (decision D25 in the logs).

## Main nitrate model (`HspfQobs`, variant A2, NSE loss)

Observed USGS daily streamflow is split into quick and base flow (Lyne–Hollick filter). HSPF PQUAL
then computes the nitrate load of three pathways: surface washoff from a store `SQO` fed by `ACQOP`
and a fraction `NLOADF` of the gTREND N surplus; interflow `IOQC x IFWO`; groundwater `AOQC x AGWO`.
Concentration = total load / streamflow. An LSTM learns the parameters from forcings and basin
attributes: `ACQOP`, `REMQOP`, `WSQOP`, `NLOADF`, `FQS` static; `IOQC`, `AOQC` daily. `nmul = 4`.
Loss: `NseBatchLoss` (eps 0.1) on days with nitrate samples. Training 1981–2007, test 2008–2017.

## Installation

Python 3.12, PyTorch 2.x (runs used torch 2.14 with CUDA). From the repository root:

```bash
pip install -e modelo/generic_deltamodel-master
pip install -e modelo/dhspf
# hydrodl2 v1.4.0 (MHPI, github.com/mhpi), needed for BasePhysicsModel; not included here.
# The author installed it from the v1.4.0 source zip:
#   SETUPTOOLS_SCM_PRETEND_VERSION=1.4.0 pip install --no-deps -e <hydrodl2 folder>
```

`hydrodl2` shows its non-commercial licence (Penn State) on first import.
The HSP2 equivalence tests in `modelo/dhspf/tests/` need the HSPsquared source (`HSP2_SRC` environment variable);
without it those tests are skipped.

## Data (shared separately on Google Drive)

Files are too large for GitHub. Place them at the same relative paths inside the repository:

| Path | Content |
|---|---|
| `modelo/saidas/n_vazao_obs/vo_06_pickle/iwand_nitrogen_vo.pkl` | model input: forcings (NLDAS-2, gTREND N inputs, observed streamflow and its quick/base split), targets, attributes |
| `dados/02_modelo_input/folds.npy`, `gage_id.npy` | spatial folds (0–4) and gauge IDs |
| `modelo/saidas/n_vazao_obs/vo_09_climatologia/no3_mgNL.npy`, `r0_media_treino.npy` | observed NO3-N and training-period mean per basin (used by `scripts/analise/`) |
| `modelo/saidas/n_vazao_obs/vo_07_<EXP>/` | checkpoints (`model/`), normalization statistics and test simulations (`teste_ep100_*/sim/`) |

Experiments (`<EXP>`): `A2_nse`, `LSTM_nse` (temporal test); spatial test (PUB, 5 folds x 3 seeds):
`A2_nse_f0..4`, `A2v_s2_f0..4`, `A2v_s3_f0..4`, `LSTM_nse_f0..4`, `LSTMn_s2_f0..4`, `LSTMn_s3_f0..4`.

Configs and observation files contain absolute paths of the author's machines (`data_path`, `output_dir`).
Override them on the command line (as below) or edit `conf/observations/iwand_nitrogen_vo.yaml`.

## Running

Training (example: A2, NSE loss), from `modelo/generic_deltamodel-master/`:

```bash
python -m dmg --config-name config_dhspf_qobs_iwand_a2_nse mode=train \
  output_dir=<out> model_dir=null \
  observations.data_path=<repo>/modelo/saidas/n_vazao_obs/vo_06_pickle/iwand_nitrogen_vo.pkl \
  observations.gage_info=<repo>/dados/02_modelo_input/gage_id.npy \
  observations.folds_path=<repo>/dados/02_modelo_input/folds.npy \
  train.epochs=100 train.batch_size=400
# spatial test, fold k:  observations.fold_sem_alvo=k   ;  other seed:  seed=<n>
```

Evaluation uses `mode=test test.test_epoch=100` with the same overrides; the full procedure used on the
cluster (CENAPAD-SP, PBS) is in `scripts/vo_07_treino_hspf_qobs_cenapad.pbs` and
`scripts/vo_08_teste_hspf_qobs_cenapad.pbs`. The LSTM baseline uses `config_lstm_no3_iwand_nse`.
For long runs the author trained in blocks of epochs (`train.start_epoch`), see `scripts/vo_11_cadeia_testegpu.sh`.

## Result tables

```bash
python scripts/analise/an_01_temporal.py    # temporal test (781 basins with NO3 in training)
python scripts/analise/an_02_pub.py         # spatial test, 3 seeds (872 hidden basins)
```

Metrics are computed per basin on days with samples (basins with >= 20 samples in 2008–2017) and
summarized by the median. Load (kg-N/ha/day) = concentration (mg/L) x streamflow (mm/day) x 0.01, using the
observed streamflow on both sides. Expected medians:

| | A2 (NSE loss) | LSTM (NSE loss) |
|---|---|---|
| Temporal, log NSE of concentration | 0.19 | 0.17 |
| Temporal, NSE of load | 0.69 | 0.70 |
| PUB, NSE of concentration (mean of 3 seed medians) | −0.51 | −0.50 |
| PUB, NSE of load (mean of 3 seed medians) | 0.46 | 0.45 |
