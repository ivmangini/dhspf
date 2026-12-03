# dHSPF — Fase 0: baseline dHBV + CAMELS (log)

Objetivo: reproduzir o exemplo dHBV 1.0 do dMG (generic_deltamodel) com CAMELS, para validar o ambiente e servir de linha de base.

## Passo 1 — Extração do dMG (concluído 2026-11-11)

- Origem: `generic_deltamodel-master.zip` (arquivos do projeto; 135 arquivos, 3,5 MB).
- Destino: `C:\Users\Ivan\Desktop\HSPF\modelo\generic_deltamodel-master\` (extraído com `tar -xf` no cmd; o zip foi mantido em `modelo\`).
- Conteúdo verificado: `src/dmg`, `example/` (notebooks `example_dhbv.ipynb`, `example_lstm.ipynb` etc.; configs `example/conf/config_dhbv.yaml`, `observations/camels_531.yaml`, `camels_671.yaml`), `conf/`, `tests/`, `pyproject.toml`.
- Versão: sem tag; CHANGELOG mostra seção "Unreleased" posterior à v1.3.1.

### Fatos verificados no código
- Os notebooks importam o módulo `example` via `sys.path.insert(0, '../../')` → instalar a partir do repositório extraído (modo editável), não do PyPI.
- `pyproject.toml` usa `hatch-vcs` (versão via git); o zip não tem `.git`, e `src/dmg/__init__.py` contém `assert not __version__.startswith('0.0.0')`. A instalação exige versão forçada (`SETUPTOOLS_SCM_PRETEND_VERSION`).
- Dependência opcional: `hydrodl2>=1.4.0`.
- CAMELS: `camels_531.yaml` aponta download pronto do MHPI: `https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/data/1-camels.zip` (conteúdo a verificar no passo 3). Modelo dHBV 1.0 pré-treinado: `https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/models/2-dhbv.zip`.
- Benchmark padrão do `config_dhbv.yaml`: CAMELS 531, treino 1999/10/01–2008/09/30, teste 1989/10/01–1999/09/30, Adadelta lr=1.0, RmseCombLoss, 100 épocas, batch 100, rho=365, warmup=365, nmul=16, LSTM hidden 256, dropout 0.5, parâmetros dinâmicos `parBETA`, `parBETAET`.

### Ambiente verificado (2026-11-11)
- Ambientes conda: `base`, `dhspf-dados` (pipeline), `dmgb_cuda` (modelo), `wrai`.
- `dmgb_cuda`: Python 3.12.15; PyTorch 2.14.1+cu130; `torch.cuda.is_available() = True`.
- GPU: NVIDIA GeForce RTX 5050 (laptop), 8 GB VRAM; driver 621.14, CUDA UMD 13.5.
- hydrodl2 1.4.0 instalado em modo editável a partir de `modelo\hydrodl2-master\src\hydrodl2`.

### Incompatibilidade registrada para a etapa do loader IWAND (não afeta o baseline CAMELS)
- `HydroLoader.read_data` (`src/dmg/core/data/loaders/hydro_loader.py`), quando `observations.subset_path` está definido: faz `np.load(gage_info)` sem `allow_pickle` e lê o subset com `json.load`, cruzando por `np.intersect1d`.
- `dados\02_modelo_input\gage_id.npy` é array `object` (strings) → falha com `allow_pickle=False` (testado). `basin_list.txt` (um ID por linha) não é JSON.
- `flow_conversion` só converte alvos chamados `streamflow`/`flow_sim`/`runoff`, usando `observations.area_name`, que precisa estar entre os atributos da NN.
- Opções: (A) salvar `gage_id.npy` como `<U` e folds em JSON; (B) tratar no loader próprio do IWAND. Recomendação: B. Decisão pendente do usuário.

## Passo 2 — Instalação do dMG no `dmgb_cuda` (concluído 2026-11-11)

Procedimento (cmd, ambiente `dmgb_cuda`):
1. Diagnóstico: faltavam hydra, omegaconf, pydantic, pykan, scikit-learn, xarray, zarr, geopandas, matplotlib; presentes scipy, pandas, tqdm, ipykernel, numpy; `dmg` não instalado.
2. Simulação: `pip install -e .\generic_deltamodel-master --dry-run` → torch e numpy não alterados (apenas adições).
3. Instalação: `set SETUPTOOLS_SCM_PRETEND_VERSION=1.3.1.dev0` + `pip install -e .\generic_deltamodel-master`.

Pacotes instalados (31): dmg 1.3.1.dev0 (editável), hydra-core 1.3.8, omegaconf 2.3.1 (2.4.0 rejeitada por exigência do hydra), antlr4-python3-runtime 4.9.3, pydantic 2.14.3, pykan 0.2.8, scikit-learn 1.9.1, xarray 2026.9.0, zarr 3.4.2, geopandas 1.2.0, matplotlib 3.11.2 e dependências.

Verificação:
- torch 2.14.1+cu130, CUDA True, NVIDIA GeForce RTX 5050 Laptop GPU.
- dmg 1.3.1.dev0 em `modelo\generic_deltamodel-master\src\dmg` (editável).
- hydrodl2 1.4.0; `available_models()` = {'hbv': ['hbv', 'hbv_1_1p', 'hbv_2', 'hbv_2_1_hourly', 'hbv_2_hourly', 'hbv_2_mts', 'hbv_adj']}.
- Imports `Hbv`, `DplModel`, `HydroLoader`, hydra, omegaconf: OK.
- `pip check`: No broken requirements found.

Observações:
- Versão `1.3.1.dev0` é rótulo forçado (zip sem .git), não muda o código.
- `pytest` (extra `[dev]`) não instalado; a suíte `tests/` do dMG ainda não roda.
- numpy 2.5.4 mantido (compatível com o pickle IWAND, gravado com numpy 2.x).

## Passo 3 — Dataset CAMELS (concluído 2026-11-11)

Origem: pacote pré-processado do MHPI (não o CAMELS original completo da NCAR).
- URL: `https://mhpi-spatial.s3.us-east-2.amazonaws.com/mhpi-release/data/1-camels.zip` (Last-Modified 2025-11-02; 247.205.973 bytes; download conferido pelo Content-Length).
- Local: `dados\00_brutos\camels\1-camels.zip`, extraído em `dados\00_brutos\camels\1-camels\`; listagem em `1-camels_conteudo.txt`.
- Conteúdo: `camels_daymetv2` (pickle, 466,8 MB), `gage_id.npy`, `531sub_id.txt`, `loc\camels671.*` (shapefile).
- O que fica de fora em relação ao CAMELS original (a verificar na fonte NCAR/UCAR): outras forçantes (Maurer, NLDAS), atributos além dos 35, saídas SAC-SMA. Não necessários ao benchmark dHBV.

Inspeção (`scripts\f0_01_inspecionar_camels.py`; log `docs\logs\f0_01_inspecionar_camels_20261111_183714.log`): RESULTADO OK.
- Pickle = tupla (forcings, target, attributes), float64.
- forcings (671, 12418, 6): 1980-10-01..2014-09-30 (12.418 dias); NaN 0%.
- target (671, 12418, 1): vazão (ft³/s pelo yaml); NaN 2,17%; mín 0.
- attributes (671, 35): NaN 0,11%.
- Médias das forçantes (consistentes com a ordem do yaml; unidades inferidas, não documentadas no dMG): prcp 3,25 (mm/d), tmean 10,4 (°C), pet 2,93 (mm/d), dayl 4,32e4 (s ≈ 12 h), srad 340,7 (W/m², Daymet), vp 954 (Pa).
- `gage_id.npy`: int64, 671, abre sem allow_pickle. `531sub_id.txt`: lista JSON de 531 ints; interseção = 531.
- Tratamento de NaN no HydroLoader (código): entradas da NN normalizadas têm NaN → 0 (`x_nn_norm[x_nn_norm != x_nn_norm] = 0`, idem atributos). NaN no alvo: tratamento na função de perda (RmseCombLoss) ainda não verificado no código.

## Passo 4 — Configuração Hydra e pre-flight (concluído 2026-11-11)

Decisões: D18 (CAMELS 671 / 15 anos; referência δHBV NSE mediano 0,73 Benchmarks e 0,732 Feng 2022 Tab. 2) e D19 (execução via CLI). Ver `claude/dhspf_decisoes.md`.

Arquivos novos (nenhum arquivo do dMG editado):
- `generic_deltamodel-master\conf\config_dhbv_fase0.yaml`: cópia de `example/conf/config_dhbv.yaml` com as 5 mudanças documentadas para 671/15 anos; `mode: train_test`; `output_dir`/`run_dir` em `modelo\saidas\fase0_dhbv_camels671\`; `model_dir: null`.
- `generic_deltamodel-master\conf\observations\camels_671_local.yaml`: cópia de `camels_671.yaml` com caminhos locais. O campo `name` tem de ser `camels_671`: o HydroLoader só aceita nomes da lista fixa `supported_data` (`hydro_loader.py`, l. 114–157).
- `scripts\f0_02_preflight_dhbv.py`: valida config, carrega dados, monta δHBV e roda 2 iterações de treino, em pasta separada `modelo\saidas\fase0_preflight\`.

Fatos verificados no código durante o passo:
- `RmseCombLoss` mascara NaN do alvo (`mask = ~torch.isnan(target)`).
- `parBETA` [1, 6] e `parBETAET` [0,3, 5] em `hydrodl2/models/hbv/hbv.py`; `parBETAET` só existe quando dinâmico e atua na ET (inferência: β e γ de δn(γt, βt) em Feng 2022).
- `model_dir` não nulo é tratado como modelo pré-treinado (`config.py`); por isso `model_dir: null`.
- O HydroLoader grava `normalization_statistics.json` em `output_dir\model\`; exige `make_dirs=True`.
- Em `mode: train_test`, a avaliação usa o modelo em memória ao fim do treino (última época); `test.test_epoch` só é usado em `mode: test`/`sim` (`model_handler.py`, `_init_models`).

Erros encontrados e corrigidos: (1) `name: camels_671_local` rejeitado pelo HydroLoader; (2) pasta `model\` inexistente com `make_dirs=False`. Observado: um reenvio de arquivo ao dispositivo não teve efeito; a partir daí, toda alteração é conferida com `findstr`.

Pre-flight (log `docs\logs\f0_02_preflight_dhbv_20261111_194155.log`): concluído sem erro.
- Dados de treino: x_phy (5478, 671, 3); xc_nn_norm (5478, 671, 38); target (5478, 671, 1); alvo em mm/d com NaN 3,85%, mediana 0,473, máx 205,1.
- Rede: 590.290 parâmetros treináveis; dinâmicos HBV: parBETA, parBETAET.
- Grade: 671 bacias, 431 iterações/época.
- 2 iterações: perda 1,86 e 2,34 (finitas); 1ª iteração 20,9 s (inicialização cuDNN), 2ª 4,09 s.
- VRAM: pico alocado 1,77 GB; reservado 2,24 GB (de 7,93 GB).
- Estimativa (1 iteração): 29,4 min/época; ~49 h para 100 épocas, sem avaliação.

## Passo 5 — Treino e avaliação (concluído 2026-11-14)

Treino (`python -m dmg --config-name config_dhbv_fase0 mode=train`), iniciado 2026-11-11 19:55:
- Perda (RmseCombLoss) por época: 1,435 (ep1) → 1,233 (ep5) → 1,196 (ep10) → ~1,14 (ep25–40) → ~1,13 (ep45–56). Estabilizada a partir de ~ep25.
- Tempo/época: ~29–37 min (ep1–5); ~11–12 min a partir da ep12 (causa da queda não identificada). VRAM reservada: 3.131 MB.
- Interrompido pelo usuário (Ctrl+C) durante a ep57, em 2026-11-12 ~09:50. Checkpoints `hbv_ep5.pt` … `hbv_ep55.pt`; estado do otimizador só da última (`trainer_state_ep55.pt`). Retomada: `train.start_epoch=55`.

Avaliação época 50 (`mode=test test.test_epoch=50`, 2026-11-12 10:11; 2,7 min; run_dir `hydra_teste_ep50`). Resultados copiados para `fase0_dhbv_camels671\teste_ep50\` (metrics.json, metrics_agg.json, sim\ com 18 arquivos).

| Métrica (mediana, 671 bacias) | dMG ep50 | Benchmarks δHBV 15 anos (671) |
|---|---|---|
| NSE | 0,734 | 0,73 |
| KGE | 0,708 | 0,73 |
| FLV absoluto (%) | 79,9 | 56,53 |
| FLV não absoluto (%) | 79,9 | 50,93 |
| FHV absoluto (%) | 15,5 | 15,29 |
| FHV não absoluto (%) | −8,77 | −8,89 |
| RMSE vazões baixas (mm/d) | 0,101 | 0,074 |

Outras (dMG ep50): Corr 0,873; RMSE 1,086 mm/d; RMSE vazões altas 2,509 mm/d. Média do NSE 0,628 (desvio 0,468): cauda de bacias ruins.

Avaliação contra D21 (NSE mediano em [0,71; 0,75]): **dentro do critério** (0,734).

Observações:
- O teste usa os primeiros 365 dias do período de teste como aquecimento e os retira das métricas (`trainer.py`, `evaluate`: `obs_np = obs_np[warmup:]`); métricas cobrem 1996/10/01–2010/09/30. Feng 2022 aquece com todo o período de treino e avalia os 15 anos. Diferença de protocolo.
- FLV e RMSE de vazões baixas piores que a referência; FHV praticamente igual. A definição de FLV no dMG (`metrics.py`, `_pbias` com offset) não foi comparada à usada nos Benchmarks; a comparação de FLV não é conclusiva.

### Execução no servidor do grupo (smallLinux), 2026-11-12

Preparação:
- Dados CAMELS e checkpoints (ep5–ep55, `trainer_state_ep55.pt`) já estavam na cópia do HSPF no servidor. Enviados só 2 configs novos: `conf/config_dhbv_fase0_srv.yaml` (saídas em `/mnt/sdb/ibm5289/runs/hspf_fase0_dhbv671/`) e `conf/observations/camels_671_srv.yaml` (dados em `/mnt/sdb/ibm5289/HSPF/dados/00_brutos/camels/1-camels/`). Idênticos aos do PC exceto caminhos.
- Checkpoints copiados para `runs/hspf_fase0_dhbv671/model/`.
- O `dmgb` não tinha hydrodl2 (`ModuleNotFoundError`; o dMG então procura `phy_models/hbv.py`, inexistente). Para não afetar o dMGB-SED (ambiente compartilhado), criado o ambiente **`hspf`** (`conda create -n hspf --clone dmgb`) e instalado nele o hydrodl2 1.4.0 editável (`SETUPTOOLS_SCM_PRETEND_VERSION=1.4.0 pip install -e HSPF/modelo/hydrodl2-master`; dry-run: só hydrodl2 instalado, torch 2.14.1+cu126 e numpy 2.5.4 mantidos). `pip check` OK.
- Licença Non-Commercial do hydrodl2 (PSU) aceita pelo usuário no servidor no primeiro import (2026-11-12).
- O clone não copiou as variáveis de ambiente do `dmgb` (`conda env config vars list` vazio no `hspf`).

Reprodução da avaliação da época 50 (`CUDA_VISIBLE_DEVICES=1`, 2,8 min; sem `CUDA_DEVICE_ORDER=PCI_BUS_ID` no `hspf`, a placa usada — 1080 Ti ou TITAN Xp — não está confirmada):

| Mediana | PC (RTX 5050, cu130) | Servidor (Pascal, cu126) | Diferença |
|---|---|---|---|
| NSE | 0,734378 | 0,734367 | −1,1e-5 |
| KGE | 0,708350 | 0,708347 | −3e-6 |
| FLV | 79,863628 | 79,866498 | +0,003 |
| FHV | −8,769902 | −8,770290 | −0,0004 |
| lowRMSE | 0,100666 | 0,100671 | +5e-6 |

Resultado: o servidor reproduz o PC (diferenças na 5ª casa ou além, atribuíveis a float32 em GPU/CUDA diferentes). Critério do passo atendido.

### Perda do smallLinux e migração para o CENAPAD-SP (2026-11-13/14)

- A retomada 55→100 iniciada no smallLinux em 12/11 (~21:10) foi perdida: o usuário perdeu o acesso ao servidor e não recuperou o treino. Nenhum resultado dela é usado.
- O trabalho passou ao CENAPAD-SP (lovelace; usuário i237471; projeto proj1147), ambiente `dhspf_cenapad`. Preparação, suíte de testes e avaliação da época 50 lá estão descritas em `claude/dhspf_resumo_cenapad_20261114.md` (projeto). Resumo: suíte dHSPF 167 testes aprovados (job 1039462); época 50 reproduzida com NSE mediano 0,734378507 e KGE 0,708350395 (job 1039463; diferença máxima por bacia vs. PC 2,5e-5).

### Retomada épocas 56–100 no CENAPAD (job 1039485.ada)

- Fila `miggpu24h`, nó adagp01, GPU A100-PCIE-40GB MIG 3g.20gb; 8 CPUs, 30 GB.
- Partiu de `hbv_ep55.pt` (SHA256 c64c1251…) e `trainer_state_ep55.pt` (fd03a304…) do PC; normalização 4a6edf97… (igual à da época 50).
- Log: `Loaded model: Hbv, Ep 55`; `Loading trainer states --> Resuming training from epoch 56`. Perda ep56 = 1,1266 (contínua com o PC: ep54–56 ~1,124–1,134).
- Perda: ~1,11–1,13 (ep56–63) → ~1,09–1,12 (ep80–100); ep100 = 1,0980; mínima 1,0927 (ep88). Todas finitas.
- Tempo/época: ~655 s (ep56–80), ~710 s (ep85–93), ~770–800 s (ep94–100).
- Fim: `TREINO_CONCLUIDO: épocas 56–100 registradas e checkpoints finais presentes.`; `CODIGO_FINAL=0`; PBS `Exit_status = 0`; walltime 08:41:30; dMG 519,7 min.
- Saída: `$HOME/projetos/HSPF/modelo/saidas/fase0_dhbv_camels671/retomada_ep55_100_cenapad_1039485.ada/` (CENAPAD). `hbv_ep100.pt` SHA256 fc0357df8123b4e47c856081847edbb786a6bd64c7d65be4a04c4fb69f0dd09e.
- Desvio de protocolo: treino dividido entre PC (épocas 1–55, RTX 5050, cu130) e CENAPAD (56–100, A100 MIG, cu126), com retomada a partir de checkpoint (RNG restaurado). Não é bit a bit equivalente a um treino contínuo.

### Avaliação da época 100 no CENAPAD (job 1039557.ada)

- Script versionado `scripts/f0_03_teste_ep100_cenapad.pbs` (mesmas condições descritas para a avaliação da época 50 no CENAPAD: `mode=test`, `device=cuda`, `gpu_id=0`, `model_dir=null`, cópias do checkpoint e da normalização em `output_dir/model/`, caminhos Linux; só `test.test_epoch=100` e a origem do checkpoint mudam). O script da época 50 não foi salvo em arquivo no servidor.
- Fila `testegpu`, nó adagp01, A100 MIG 4g.20gb; 27 batches; dMG 2,07 min. Cópia do checkpoint com SHA256 idêntico ao original. `AVALIACAO_CONCLUIDA`; `CODIGO_FINAL=0`; 671 valores finitos em NSE, KGE, FLV, FHV, rmse_low.
- Saída: `fase0_dhbv_camels671/teste_ep100_cenapad_1039557.ada/`; log `docs/logs/dhbv_ep100_teste_pbs.log`.

| Mediana (671 bacias; métricas em 1996/10–2010/09) | Época 50 | **Época 100** | Benchmarks δHBV 15 anos |
|---|---|---|---|
| NSE | 0,7344 | **0,7414** | 0,73 |
| KGE | 0,7084 | **0,7377** | 0,73 |
| FLV não absoluto (%) | 79,86 | **57,28** | 50,93 |
| FLV absoluto (%) | 79,91 | **64,34** | 56,53 |
| FHV não absoluto (%) | −8,77 | **−11,36** | −8,89 |
| FHV absoluto (%) | 15,48 | **15,57** | 15,29 |
| RMSE vazões baixas (mm/d) | 0,1007 | **0,0894** | 0,074 |
| Corr | 0,8734 | 0,8770 | — |
| RMSE (mm/d) | 1,086 | 1,064 | — |
| RMSE vazões altas (mm/d) | 2,509 | 2,540 | — |

Leitura:
- Critério D21 (NSE mediano em [0,71; 0,75]): atendido nas épocas 50 (0,734) e 100 (0,741).
- A época 100 fica mais próxima da referência em KGE, FLV e RMSE de vazões baixas; FHV não absoluto piora levemente (−8,8 → −11,4 %); FHV absoluto praticamente igual.
- Mantêm-se as ressalvas: definição de FLV no dMG não comparada à dos Benchmarks; diferença no aquecimento do teste (365 dias retirados) em relação a Feng 2022; execução única (uma semente).
- Checkpoint oficial do baseline: **época 100** (decisão D22, 2026-11-14).

### Sincronização para o PC e verificação (2026-11-14)

Copiadas do CENAPAD (WinSCP) para `C:\Users\Ivan\Desktop\HSPF\modelo\saidas\fase0_dhbv_camels671\`: `retomada_ep55_100_cenapad_1039485.ada\`, `teste_ep100_cenapad_1039557.ada\`, `teste_ep50_cenapad_1039463.ada\`.

Verificações feitas no PC:
- SHA256 de `hbv_ep100.pt` igual nas duas pastas e ao registrado no CENAPAD (fc0357df…); `hbv_ep55.pt` da retomada = c64c1251…, igual ao do log do job.
- `training_log.csv` da retomada: épocas 56–100 (45), 19.395 linhas (45 × 431 iterações), todas as perdas finitas.
- Condições de avaliação: `overrides.yaml` e `config.yaml` do Hydra das avaliações da época 50 (job 1039463) e da época 100 (job 1039557) diferem **apenas** em `test_epoch` e nos caminhos de saída. Confirma que a época 100 foi avaliada nas mesmas condições da época 50 no CENAPAD.
- Comparação por bacia (época 100 − época 50, mesma ordem de `gage_id`): NSE melhora em 457 de 671 bacias (mediana da diferença +0,009); bacias com NSE < 0 caem de 17 para 11. KGE melhora em 434 de 671 (mediana +0,014); bacias com KGE < 0: 26 → 27.

**Baseline dHBV/CAMELS da Fase 0 concluído** (checkpoint oficial: época 100, D22).
