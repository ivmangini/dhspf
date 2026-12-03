r"""
f0b_06_preflight_lstm_iwand.py
==============================
Projeto dHSPF — Fase 0b: verificação prévia (pre-flight) do baseline LSTM pura no
IWAND (config_lstm_iwand.yaml + IwandLoader) ANTES do treino completo.
Derivado de f0b_01_preflight_dhbv_iwand.py. Em vez de montar o modelo à mão, usa o
ModelHandler do dMG (dmg/models/model_handler.py) e model.calc_loss, como o Trainer
(dmg/trainers/trainer.py, train_one_epoch), porque o modelo é só de rede (phy: null).

Conferências: 911 bacias; 10.227 dias de treino; 4.018 de teste; 1 coluna de alvo;
6 forçantes (PREC, GATMP, DTMPG, WINMOV, SOLRAD, PETINP); 77 atributos sem STR_QE_*;
atributos exigidos pelo flow_conversion (WSHDBDSqKM, TOT_WBM_PPT) presentes.

Uso:  python f0b_06_preflight_lstm_iwand.py [overrides do Hydra ...]
O que faz (sem treinar e sem salvar modelo): compõe o config, carrega os dados,
cria o modelo, roda 2 iterações de treino, mede tempo e memória, estima o tempo total.

Saída
    Log em <HSPF>/docs/logs/f0b_06_preflight_lstm_iwand_<data>.log
    Arquivos auxiliares em <HSPF>/modelo/saidas/fase0b_preflight_lstm/
"""

NOME_CONFIG = "config_lstm_iwand"
import datetime as dt
import os
import sys
import time

os.environ.setdefault("DMG_VERSION", "1.3.1.dev0")

import dmg  # noqa: E402

RAIZ_DMG = os.path.abspath(os.path.join(os.path.dirname(dmg.__file__), "..", ".."))
RAIZ_HSPF = os.path.abspath(os.path.join(RAIZ_DMG, "..", ".."))
DIR_CONF = os.path.join(RAIZ_DMG, "conf")
DIR_LOGS = os.path.join(RAIZ_HSPF, "docs", "logs")
DIR_SAIDA_PREFLIGHT = os.path.join(RAIZ_HSPF, "modelo", "saidas", "fase0b_preflight_lstm").replace("\\", "/")

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dmg.core.data import create_training_grid  # noqa: E402
from dmg.core.data.samplers import HydroSampler  # noqa: E402
from dmg.core.utils import load_criterion, set_randomseed  # noqa: E402
from dmg.core.utils.factory import import_data_loader  # noqa: E402
from dmg.core.utils.utils import initialize_config  # noqa: E402
from dmg.models.model_handler import ModelHandler  # noqa: E402

IwandLoader = import_data_loader("IwandLoader")

_nthr = int(os.environ.get("OMP_NUM_THREADS", "0") or 0)
if _nthr > 0:
    torch.set_num_threads(_nthr)

os.makedirs(DIR_LOGS, exist_ok=True)
carimbo = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
caminho_log = os.path.join(DIR_LOGS, f"f0b_06_preflight_lstm_iwand_{carimbo}.log")
_log = open(caminho_log, "w", encoding="utf-8")

FORCANTES = ["PREC", "GATMP", "DTMPG", "WINMOV", "SOLRAD", "PETINP"]


def log(msg=""):
    print(msg, flush=True)
    _log.write(str(msg) + "\n")
    _log.flush()


def gb(b):
    return f"{b / 1024**3:.2f} GB"


try:
    log(f"f0b_06_preflight_lstm_iwand  —  {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"Python {sys.version.split()[0]}; torch {torch.__version__}; "
        f"CUDA {torch.cuda.is_available()}; threads CPU {torch.get_num_threads()}")
    log(f"overrides extras: {sys.argv[1:]}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}; "
            f"VRAM total {gb(torch.cuda.get_device_properties(0).total_memory)}")
    log()

    # 1) Config ---------------------------------------------------------------
    log("[1] Config")
    with hydra.initialize_config_dir(config_dir=DIR_CONF, version_base="1.3"):
        cfg = hydra.compose(
            config_name=NOME_CONFIG,
            overrides=[
                f"output_dir='{DIR_SAIDA_PREFLIGHT}'",
                f"run_dir='{DIR_SAIDA_PREFLIGHT}/hydra'",
            ] + sys.argv[1:],
        )
    config = initialize_config(cfg, make_dirs=True)
    config["mode"] = "train"
    log(f"  observations: {config['observations']['name']}; phy: {config['model'].get('phy')}")
    log(f"  nn: {config['model']['nn']['name']}; perda: {config['train']['loss_function']['name']}; "
        f"épocas: {config['train']['epochs']}; flow_regime: {config['model'].get('flow_regime')}")
    log(f"  train: {config['train']['start_time']} .. {config['train']['end_time']}")
    log(f"  test : {config['test']['start_time']} .. {config['test']['end_time']}")
    log(f"  device: {config['device']}; batch_size: {config['train']['batch_size']}; "
        f"rho: {config['model']['rho']}; warmup: {config['model']['warmup']}")
    log()

    # 2) Dados ----------------------------------------------------------------
    log("[2] IwandLoader (treino e teste)")
    t0 = time.perf_counter()
    carregador = IwandLoader(config, test_split=True)
    train_dataset = carregador.train_dataset
    eval_dataset = carregador.eval_dataset
    log(f"  carregado em {time.perf_counter() - t0:.1f} s")
    for k, v in train_dataset.items():
        if hasattr(v, "shape"):
            log(f"  {k:14s} shape={tuple(v.shape)}")
    tgt = train_dataset["target"]
    tgt_np = tgt.cpu().numpy() if torch.is_tensor(tgt) else np.asarray(tgt)
    log(f"  target de treino (adimensional/normalizado): NaN {np.isnan(tgt_np).mean() * 100:.2f}%  "
        f"média {np.nanmean(tgt_np):.3f}  desvio {np.nanstd(tgt_np):.3f}")
    for k in ["xc_nn_norm", "target"]:
        log(f"  teste {k:10s} shape={tuple(eval_dataset[k].shape)}")
    xc = train_dataset["xc_nn_norm"]
    xc_np = xc.cpu().numpy() if torch.is_tensor(xc) else np.asarray(xc)
    checks = {
        "911 bacias": xc_np.shape[1] == 911,
        "treino = 10227 dias (1980-2007)": xc_np.shape[0] == 10227,
        "teste = 4018 dias (2007-2017; 365 de aquecimento)": eval_dataset["xc_nn_norm"].shape[0] == 4018,
        "alvo com 1 coluna (vazão)": train_dataset["target"].shape[2] == 1,
        "forçantes da rede = 6 climáticas na ordem": carregador.nn_forcings == FORCANTES,
        "77 atributos, sem STR_QE_*": (len(carregador.nn_attributes) == 77
            and not any(a.startswith("STR_QE_") for a in carregador.nn_attributes)),
        "WSHDBDSqKM e TOT_WBM_PPT entre os atributos": all(
            a in carregador.nn_attributes for a in ["WSHDBDSqKM", "TOT_WBM_PPT"]),
        "entrada da rede = 6 + 77 = 83 colunas": xc_np.shape[2] == 83,
        "entrada da rede sem NaN": bool(np.isfinite(xc_np).all()),
    }
    for k, v in checks.items():
        log(f"  [{'OK ' if v else 'FALHA'}] {k}")
    if not all(checks.values()):
        raise RuntimeError("conferências do IWAND falharam")
    del xc_np
    log()

    # 3) Modelo (como em dmg/__main__.py) ------------------------------------
    log("[3] Modelo LSTM (ModelHandler)")
    set_randomseed(config["seed"])
    model = ModelHandler(config, verbose=True)
    log(f"  model_type: {model.model_type}; modelos: {model.models}")
    params = model.get_parameters()
    log(f"  parâmetros treináveis: {sum(p.numel() for p in params if p.requires_grad):,}")
    log()

    # 4) Duas iterações de treino (como Trainer.train_one_epoch) -------------
    log("[4] Duas iterações de treino")
    device = config["device"]
    optimizer = torch.optim.Adadelta(params, lr=config["train"]["lr"])
    model.loss_func = load_criterion(
        train_dataset["target"], config["train"]["loss_function"], device=device,
    )
    sampler = HydroSampler(config)
    n_samples, n_minibatch, n_timesteps = create_training_grid(train_dataset["xc_nn_norm"], config)
    log(f"  grade: n_bacias={n_samples}, iterações/época={n_minibatch}, passos_tempo={n_timesteps}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    tempos = []
    for i in range(2):  # 1ª iteração inclui inicialização do cuDNN
        t0 = time.perf_counter()
        sample = sampler.get_training_sample(train_dataset, n_samples, n_timesteps)
        out = model(sample)
        loss = model.calc_loss(sample)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tempos.append(time.perf_counter() - t0)
        log(f"  iteração {i + 1}: perda={loss.item():.4f}; tempo={tempos[-1]:.2f} s; "
            f"finita={bool(torch.isfinite(loss))}")
    nome = list(out.keys())[0]
    alvo = config["train"]["target"][0]
    log(f"  saída[{nome}][{alvo}] shape={tuple(out[nome][alvo].shape)}; "
        f"target shape={tuple(sample['target'].shape)}")
    if torch.cuda.is_available():
        log(f"  pico de VRAM alocada: {gb(torch.cuda.max_memory_allocated())}; "
            f"reservada: {gb(torch.cuda.max_memory_reserved())}")
    est = tempos[-1] * n_minibatch
    log(f"  estimativa: {est / 60:.1f} min/época; "
        f"{est * config['train']['epochs'] / 3600:.1f} h para "
        f"{config['train']['epochs']} épocas (só treino, sem avaliação)")
    log()
    log("RESULTADO: pre-flight concluído sem erro.")

except torch.cuda.OutOfMemoryError as e:
    log(f"FALHA: memória da GPU insuficiente (OutOfMemoryError): {e}")
except Exception as e:  # noqa: BLE001
    import traceback

    log(f"FALHA: {type(e).__name__}: {e}")
    log(traceback.format_exc())
finally:
    log(f"Log salvo em: {caminho_log}")
    _log.close()
