r"""
f1_01_preflight_dhspf_iwand.py
==============================
Projeto dHSPF — Fase 1: verificação prévia (pre-flight) do PRIMEIRO treino do
dHSPF no IWAND (config_dhspf_iwand.yaml + IwandLoader + Hspf) ANTES do treino.
Derivado de f0b_01_preflight_dhbv_iwand.py. Em vez de montar o Hbv à mão, carrega
o modelo físico pelo caminho do dMG (factory.import_phy_model('Hspf') -> ponte
dmg/models/phy_models/hspf.py -> pacote modelo/dhspf), o mesmo do treino.
Conferências extras: classe Hspf; papéis das forçantes (PET = PETINP, coluna 2);
faixas do TN6 aplicadas; LZETP dinâmico; neve grau-dia; sem IMPLND/PQUAL.

Uso:  python f1_01_preflight_dhspf_iwand.py [overrides do Hydra ...]
      (no CENAPAD: passar observations.data_path=... etc.)

O que faz (sem treinar e sem salvar modelo):
  1. Compõe o config Hydra (conf/config_dhspf_iwand.yaml + observations/iwand_nitrogen.yaml)
     e passa pela validação do dMG (initialize_config, com pydantic).
  2. Carrega treino e teste com o IwandLoader (via factory do dMG) e confere o contrato.
  3. Monta δHSPF (Hspf via import_phy_model do dMG + CudnnLstmModel) e confere o modelo.
  4. Executa UMA iteração de treino (amostra, forward, perda, backward) com o
     batch_size do config, medindo tempo e pico de memória da GPU.
  5. Estima o tempo por época = tempo de 1 iteração × iterações por época.

Código seguido: notebook example_dhbv.ipynb (laço de treino) e dmg/__main__.py.
O dMG só ganha o arquivo novo iwand_loader.py; nada existente é alterado.

Ambiente
    PC:      conda activate dmgb_cuda
             python C:\Users\Ivan\Desktop\HSPF\scripts\f1_01_preflight_dhspf_iwand.py
    CENAPAD: python .../scripts/f1_01_preflight_dhspf_iwand.py \
               observations.data_path=<HSPF>/dados/02_modelo_input/iwand_nitrogen.pkl

Saída
    Log em <HSPF>/docs/logs/f1_01_preflight_dhspf_iwand_<data>.log
    Arquivos auxiliares em <HSPF>/modelo/saidas/fase0b_preflight_iwand/
"""

# ----------------------------------------------------------------------------
# CAMINHOS: derivados da instalação do dMG (funciona no PC e no CENAPAD).
# dmg está em <HSPF>/modelo/generic_deltamodel-master/src/dmg
# ----------------------------------------------------------------------------
NOME_CONFIG = "config_dhspf_iwand"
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
DIR_SAIDA_PREFLIGHT = os.path.join(RAIZ_HSPF, "modelo", "saidas", "fase1_preflight_dhspf").replace("\\", "/")

import hydra  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dmg.core.data import create_training_grid  # noqa: E402
from dmg.core.utils import load_criterion, load_nn_model, set_randomseed  # noqa: E402
from dmg.core.utils.utils import initialize_config  # noqa: E402
from dmg.models.delta_models import DplModel  # noqa: E402

from dmg.core.utils.factory import import_data_loader, import_data_sampler, import_phy_model  # noqa: E402

# Mesmo caminho que o dMG usa (data_loader: IwandLoader -> iwand_loader.py)
IwandLoader = import_data_loader("IwandLoader")

# Threads de CPU: no CENAPAD o padrão do login é 1. Usa OMP_NUM_THREADS se definido.
_nthr = int(os.environ.get("OMP_NUM_THREADS", "0") or 0)
if _nthr > 0:
    torch.set_num_threads(_nthr)

os.makedirs(DIR_LOGS, exist_ok=True)
carimbo = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
caminho_log = os.path.join(DIR_LOGS, f"f1_01_preflight_dhspf_iwand_{carimbo}.log")
_log = open(caminho_log, "w", encoding="utf-8")


def log(msg=""):
    print(msg, flush=True)
    _log.write(str(msg) + "\n")
    _log.flush()


def gb(b):
    return f"{b / 1024**3:.2f} GB"


try:
    log(f"f1_01_preflight_dhspf_iwand  —  {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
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
    log(f"  observations: {config['observations']['name']}")
    log(f"  train: {config['train']['start_time']} .. {config['train']['end_time']}")
    log(f"  test : {config['test']['start_time']} .. {config['test']['end_time']}")
    log(f"  device: {config['device']}; batch_size: {config['train']['batch_size']}; "
        f"rho: {config['model']['rho']}; warmup: {config['model']['warmup']}")
    log(f"  output_dir: {config['output_dir']}")
    log(f"  model_dir (checkpoints): {config['model_dir']}")
    log(f"  pretrained_model_dir: {config.get('pretrained_model_dir')}")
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
    log(f"  target (mm/d): NaN {np.isnan(tgt_np).mean() * 100:.2f}%  "
        f"mediana {np.nanmedian(tgt_np):.3f}  máx {np.nanmax(tgt_np):.1f}")
    for k in ["x_phy", "xc_nn_norm", "target"]:
        log(f"  teste {k:10s} shape={tuple(eval_dataset[k].shape)}")
    xp = train_dataset["x_phy"].cpu().numpy()
    checks = {
        "911 bacias": train_dataset["x_phy"].shape[1] == 911,
        "treino = 10227 dias (1980-2007)": train_dataset["x_phy"].shape[0] == 10227,
        "teste = 4018 dias (2007-2017; 365 de aquecimento)": eval_dataset["x_phy"].shape[0] == 4018,
        "alvo com 1 coluna (vazão)": train_dataset["target"].shape[2] == 1,
        "77 atributos na rede, sem STR_QE_*": (train_dataset["c_nn"].shape[1] == 77
            and not any(a.startswith("STR_QE_") for a in carregador.nn_attributes)),
        "forçantes HBV = [PREC, GATMP, PETINP]": carregador.phy_forcings == ["PREC", "GATMP", "PETINP"],
        "x_phy sem NaN": bool(np.isfinite(xp).all()),
        "GATMP em faixa de °C (média entre -10 e 30)": -10 < float(xp[:, :, 1].mean()) < 30,
    }
    for k, v in checks.items():
        log(f"  [{'OK ' if v else 'FALHA'}] {k}")
    if not all(checks.values()):
        raise RuntimeError("conferências do IWAND falharam")
    log(f"  médias x_phy: PREC {xp[:, :, 0].mean():.3f}  GATMP {xp[:, :, 1].mean():.2f}  PETINP {xp[:, :, 2].mean():.3f}")
    del xp
    log()

    # 3) Modelo (caminho do dMG: import_phy_model -> ponte -> dhspf) ------------
    log("[3] Modelo δHSPF")
    set_randomseed(config["seed"])
    Classe = import_phy_model("Hspf")
    log(f"  classe carregada: {Classe.__module__}.{Classe.__name__}")
    phy_model = Classe(config["model"]["phy"], device=config["device"])
    nn = load_nn_model(config["model"], phy_model)
    device = config["device"]
    dpl_model = DplModel(phy_model=phy_model, nn_model=nn).to(device)
    n_par = sum(p.numel() for p in dpl_model.parameters() if p.requires_grad)
    pb = phy_model.parameter_bounds
    log(f"  nome: {phy_model.name}; nmul: {phy_model.nmul}; warmup: {phy_model.warmup}")
    log(f"  parâmetros físicos aprendidos ({len(pb)}): {sorted(pb)}")
    log(f"  dinâmicos: {phy_model.dynamic_params}; fixos: {phy_model.fixed_params}")
    log(f"  papéis das forçantes: {{ {', '.join(f'{r}: col {i}' for r, (i, _) in phy_model._roles.items())} }}")
    log(f"  parâmetros treináveis da rede: {n_par:,}")
    checks_m = {
        "classe Hspf (pacote dhspf)": Classe.__name__ == "Hspf" and "dhspf" in Classe.__module__,
        "PET = PETINP (coluna 2)": phy_model._roles.get("pet", (None,))[0] == 2,
        "chuva = PREC (coluna 0)": phy_model._roles.get("prec", (None,))[0] == 0,
        "temperatura = GATMP (coluna 1)": phy_model._roles.get("airtmp", (None,))[0] == 1,
        "neve grau-dia (SNOPFG=1)": phy_model.snow_on and phy_model.snow_flags.SNOPFG == 1,
        "sem IMPLND e sem PQUAL": (not phy_model.imp_on) and (not phy_model.pq_on),
        "faixas TN6 (AGWRC [0.85, 0.999]; NSUR [0.05, 0.5])": (
            pb.get("AGWRC") == [0.85, 0.999] and pb.get("NSUR") == [0.05, 0.5]),
        "LZETP dinâmico": phy_model.dynamic_params == ["LZETP"],
        "warmup do modelo = 365": phy_model.warmup == 365,
    }
    for k, v in checks_m.items():
        log(f"  [{'OK ' if v else 'FALHA'}] {k}")
    if not all(checks_m.values()):
        raise RuntimeError("conferências do modelo falharam")
    log()

    # 4) Uma iteração de treino ----------------------------------------------
    log("[4] Uma iteração de treino")
    optimizer = torch.optim.Adadelta(dpl_model.parameters(), lr=config["train"]["lr"])
    loss_func = load_criterion(
        train_dataset["target"], config["train"]["loss_function"], device=device,
    )
    sampler = import_data_sampler(config["data_sampler"])(config)
    log(f"  amostrador: {type(sampler).__name__}")
    target = config["train"]["target"][0]
    n_samples, n_minibatch, n_timesteps = create_training_grid(
        train_dataset["xc_nn_norm"], config,
    )
    log(f"  grade: n_bacias={n_samples}, iterações/época={n_minibatch}, "
        f"passos_tempo={n_timesteps}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    tempos = []
    for i in range(2):  # 1ª iteração inclui inicialização do cuDNN
        t0 = time.perf_counter()
        sample = sampler.get_training_sample(train_dataset, n_samples, n_timesteps)
        if i == 0:
            bp = sample.get("basin_params") or {}
            for k, v in bp.items():
                log(f"  basin_params[{k}] (lote): n={v.numel()} mín {float(v.min()):.5f} "
                    f"mediana {float(v.median()):.5f} máx {float(v.max()):.5f}")
            ok_bp = (not config["model"]["phy"].get("basin_params_from_attributes")) or ("SLSUR" in bp)
            log(f"  [{'OK ' if ok_bp else 'FALHA'}] basin_params presente quando configurado")
            if not ok_bp:
                raise RuntimeError("basin_params ausente")
        pred = dpl_model(sample)
        loss = loss_func(pred[target], sample["target"], n_samples=sample["batch_sample"])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tempos.append(time.perf_counter() - t0)
        log(f"  iteração {i + 1}: perda={loss.item():.4f}; tempo={tempos[-1]:.2f} s; "
            f"finita={bool(torch.isfinite(loss))}")
    log(f"  pred['{target}'] shape={tuple(pred[target].shape)}; "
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
