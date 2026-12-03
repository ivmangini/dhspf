# dHSPF — estado da frente "NO3 com vazão observada" (n_vazao_obs) em 2026-12-01

Documento de passagem para o Claude Code (VS Code). **Substitui `claude/dhspf_estado_vo_20261201.md`** (versão anterior, desatualizada quanto aos jobs; suas ressalvas estão na seção 4.4). Complementa `claude/dhspf_log_n_vazao_obs.md` (log da frente) e não o substitui. Horários do servidor em horário de Brasília (BRT, −03:00).

Convenção: **[fato]** = registrado em log, saída de comando colada pelo usuário ou arquivo conferido; **[inferência]** = interpretação ou estimativa ainda não verificada; **[verificar]** = precisa de checagem antes de usar.


> **Atualização 2026-12-01 ~21:00 EST (22:00 BRT): PUB com NseBatchLoss CONCLUÍDO para A2 e LSTM.** Cadeia do fold 4 (`CADEIA_CONCLUIDA` 21:45 BRT) e `vo_16` (`AVALIACAO_CONCLUIDAS` 22:00 BRT) terminaram; não há jobs desta frente no CENAPAD (os da fila são B_ham, outro projeto). NSE mediano por fold (bacias escondidas), A2_nse / LSTM_nse: f0 −0,515 / −0,595; f1 −0,392 / −0,425; f2 −0,430 / −0,491; f3 −0,493 / −0,427; f4 −0,653 / −0,374; média −0,497 / −0,462. Detalhes no log da frente ("PUB com NseBatchLoss — concluído"). **Métricas combinadas dos 5 folds já calculadas (21:05 EST)**: A2 × LSTM empatados (NSE mediano −0,50 × −0,48; log NSE −0,49 × −0,48; Wilcoxon NSE p = 0,54); A2 melhor no Chesapeake; LSTM com 206 dias ≤ 0. Ver log da frente, seção "métricas por bacia combinando os 5 folds". As tabelas de jobs da seção 2 abaixo ficam como registro.

---

## 1. Onde paramos

- **Modelo**: `HspfQobs` (PQUAL do HSPF em PyTorch, vazão USGS observada como entrada, partição rápido/base por Lyne–Hollick; carga = vazão × concentração por caminho; concentração = carga total / vazão). Configuração principal: **A2** (IOQC e AOQC diários vindos da LSTM; ACQOP, REMQOP, WSQOP, NLOADF, FQS estáticos), perda **NseBatchLoss** (eps 0,1), `nmul = 4`. [fato]
- **Teste temporal (treino 1981–2007, teste 2008–2017) concluído** para M3, A2 (RMSE e NSE) e LSTM (RMSE e NSE). Resultados principais no log da frente (seção "Apresentação de atualização", 2026-11-30). [fato]
- **Teste espacial (PUB, 5 folds, máscara do alvo no treino, folds de `dados/02_modelo_input/folds.npy`, D17)**:
  - LSTM com perda NSE: **concluído** (5 folds treinados e avaliados; `PUB_CONCLUIDO` em 2026-11-30 12:29). [fato]
  - A2 com perda NSE: folds 0–3 **treinados** até a época 100 no `miggpu24h`; **nenhum avaliado ainda**; fold 4 **em treino** por cadeia no `testegpu`. [fato]
- **Apresentação ao professor** (artifact Slides, https://claude.ai/artifact/NPKe8ism9QhgS2t53ztBDA): versão atual com 11 slides (`a_summary`, `a_inputs`, `a_ts`, `a_map`, `a_hist`, `a_class`, `a_level`, `a_mean`, `a_ches`, `a_season`, `a_next`), só A2 com perda NSE, notas faladas em inglês. A versão de 16 slides fica no histórico do artifact. [fato]
- **Discussão com o professor (Chaopeng Shen, Slack, 2026-11-30/12-01)** sobre carga × concentração: ver seção 4. [fato]

---

## 2. Jobs e processos em andamento no CENAPAD (última verificação: 2026-12-01 ~14:29 BRT)

| Item | Identificação | Fila / local | Situação na última verificação | Log | Próximo passo |
|---|---|---|---|---|---|
| Avaliação A2_nse fold 0 | job 1045918 (`t_A2n_f0`) | testegpu | Q | `docs/logs/vo_08_teste_A2_nse_f0_ep100.log` | conferir `AVALIACAO_CONCLUIDA` e a linha `FOLD 0 (...)` |
| Avaliação A2_nse fold 1 | job 1045919 (`t_A2n_f1`) | testegpu | Q | `docs/logs/vo_08_teste_A2_nse_f1_ep100.log` | idem, `FOLD 1` |
| Cadeia de treino A2_nse fold 4 | processo `vo_11_cadeia_testegpu.sh`, PID 14933 (nó de login), iniciado 14:20 | testegpu, blocos de 5 épocas, épocas 0→100 (20 blocos) | aguardando vaga (`would exceed queue generic's per-user limit`, esperado) | `docs/logs/vo_11_cadeia_A2_nse_f4.log`; blocos em `docs/logs/vo_07_A2_nse_f4_epXXX_YYY.log` | acompanhar até `CADEIA_CONCLUIDA`; se aparecer `PARADO`, ver o log do bloco |
| Avaliação automática A2_nse folds 2, 3, 4 | processo `vo_16_avaliacao_folds_testegpu.sh`, PID 33656, iniciado 14:29 | testegpu | tentando submeter o fold 2 a cada 300 s (esperado) | `docs/logs/vo_16_aval_A2_nse.log`; resumo `docs/logs/vo_16_resumo_A2_nse_f.txt` | nada; ele espera o checkpoint `hspfqobs_ep100.pt` do fold 4 e avalia sozinho |
| Job A2n_f4 no miggpu24h | job 1045920 | miggpu24h | **cancelado** (qdel, estava em Q; nunca rodou) | — | — |
| B_ham_60 / B_ham_70 | jobs 1044566 / 1044567 | umagpu | Q / H | — | **outro projeto**, não mexer |

Comandos de acompanhamento (no lovelace):
```bash
cd $HOME/projetos/HSPF
qstat -u i237471
tail -n 4 docs/logs/vo_11_cadeia_A2_nse_f4.log docs/logs/vo_16_aval_A2_nse.log
grep -h "^FOLD" docs/logs/vo_08_teste_A2_nse_f*_ep100.log
```

Observações:
- `testegpu`: no máximo 2 jobs na fila por usuário, 1 rodando, walltime 30 min. Cadeia, `vo_16` e as avaliações manuais disputam as mesmas vagas; todos re-tentam sozinhos. [fato]
- As avaliações dos folds 0 e 1 estavam em Q havia ~15 min sem iniciar; provável fila ocupada por outros usuários. [inferência]
- Tempo estimado do fold 4: ~220 s/época (medido no A2) → ~7–8 h de GPU; com a disputa da fila, provavelmente ~1 dia. [inferência]
- `miggpu24h` em 2026-12-01: 1 job de outro usuário rodando e 3 dele na fila; por isso o fold 4 foi movido para o `testegpu`. [fato]
- Checkpoints dos folds 0–3: estão em `modelo/saidas/n_vazao_obs/vo_07_A2_nse_f{k}/model/hspfqobs_epXX.pt`. A listagem mostrada foi cortada (`head`) e **não exibiu o `ep100`** [verificar com `ls .../model/ | grep ep100`]. O `training_log_ep1_100.csv` existe nos 4 folds. [fato]
- `vo_08` foi chamado com `EXP`, `EPOCA=100`, `CONFIG`, `FOLD` e o `CKPT` padrão (`hspfqobs`). [fato]
- Pasta `vo_07_teste_ep100_1044446.ada` no servidor: origem não investigada. [verificar]
- `/tmp/vo_14_nse.sh` (nó de login) já terminou; o conteúdo está no log da frente. [fato]

---

## 3. Decisões pendentes (do usuário) e opções

1. **Acelerar o A2** (decisão não tomada).
   - (a) Vetorizar o PQUAL no tempo: a única variável de estado é o estoque superficial SQO, e a recorrência é linear: SQO_t = a_t·SQO_{t−1} + b_t, com a_t = (1−REMQOP)·e^{−x_t}, b_t = (ACQOP + NLOADF·NLOAD_t)·e^{−x_t}, x_t = 2,30·SURO_t/WSQOP. Interfluxo e base não têm estado. Solução por produto/soma acumulados (ou scan paralelo) em vez do laço de 730 passos. Ganho esperado: tempo próximo ao da LSTM (~20 s/época vs ~220 s) [inferência]. Riscos: underflow do produto (usar log ou blocos), limiar de lavagem (x < 1e−5) tratado diferente, válido só com QSOFG = 1 [verificar no config], exige os testes da seção 6 (equivalência float64, balanço de massa, gradcheck). Manter o laço original como opção.
   - (b) Vários folds no mesmo job (GPU subutilizada pelo laço em Python) [inferência]; script novo, sem mudar o modelo.
   - (c) Warm-up menor ou estados salvos.
   - (d) `torch.compile`/CUDA graphs no passo diário.
   - Recomendação dada: medir o tempo por componente (LSTM, warm-up, física, backward) num job curto antes de otimizar.
2. **Métrica principal para publicação**: recomendação dada = concentração (NSE e log NSE por bacia) como principal; carga só como complemento, sempre com referência (ver seção 4). Decisão do usuário e do professor.
3. **Ablações e baselines ainda não rodados** (oferecidos, não decididos):
   - LSTM com RmseCombLoss α = 0,5 (teste rápido no testegpu, ~40 min) para responder "por que não 50/50 no RMSE?";
   - eps da NseBatchLoss menor (0,01);
   - calibração bacia a bacia do PQUAL (baseline exigido pela tese);
   - 3 sementes por modelo;
   - IOQC/AOQC mensais (como no HSPF) em vez de diários;
   - análise da mudança de nível de NO3 entre 1981–2007 e 2008–2017 e ligação do AOQC ao excedente de N acumulado (legado);
   - baseline espacial mais forte para a carga (média da bacia prevista por regressão em atributos).
4. **Análise das causas do NSE baixo em bacias de NO3 baixo/intermediário** (oferecida): correlacionar NSE com fração de amostras repetidas/próximas do limite de detecção, uso urbano/HUMAN_N, mudança de nível entre períodos.
5. **Slides**: incluir ou não o diagrama de processos, o slide de RMSE, os mapas A2 × LSTM e a tabela de log NSE (oferecido, não decidido).

---

## 4. Pendências e ressalvas que ainda não estão no log da frente

### 4.1 Resultados calculados em 2026-11-30/12-01 (temporal, 781 bacias com NO3 no treino, ≥ 20 amostras; medianas por bacia)

- **Log NSE (log10 puro da concentração)**; dias com simulação ≤ 0 excluídos:

  | Modelo | log NSE | > 0 | Chesapeake | 91 bacias sem NO3 no treino |
  |---|---|---|---|---|
  | A2, perda NSE | 0,19 | 64 % | 0,06 | −0,88 |
  | LSTM, perda NSE | 0,17 | 63 % | −0,01 | −0,69 |
  | A2, perda RMSE | 0,04 | 52 % | −0,23 | −1,09 |
  | LSTM, perda RMSE | 0,04 | 54 % | −0,14 | −0,66 |
  | M3 | −0,13 | 28 % | −0,66 | −1,00 |

  Por classe de NO3 (< 0,5 / 0,5–2 / 2–5 / > 5 mg/L): A2 0,11 / 0,13 / 0,36 / 0,50; LSTM 0,06 / 0,19 / 0,36 / 0,58. Versão com log10(x + 0,01) dá valores quase iguais (A2 0,20; LSTM 0,18). [fato]
- **LSTM prevê concentração ≤ 0** em 203 dias com amostra (perda NSE) e 22 (perda RMSE); o A2 nunca (concentração = cargas positivas / vazão). [fato] Argumento a favor do modelo físico.
- **NSE da carga diária** (carga = concentração × vazão observada, nos dias com amostra; carga observada usa a mesma vazão):

  | | carga NSE | > 0 | log-carga NSE | Chesapeake (carga / log) | 91 sem NO3 no treino (carga / log) |
  |---|---|---|---|---|---|
  | A2, perda NSE | 0,69 | 90 % | 0,80 | 0,78 / 0,86 | 0,32 / 0,60 |
  | LSTM, perda NSE | 0,70 | 91 % | 0,80 | 0,75 / 0,85 | 0,30 / 0,53 |
  | A2, perda RMSE | 0,63 | 88 % | 0,76 | 0,68 / 0,82 | 0,29 / 0,41 |
  | LSTM, perda RMSE | 0,64 | 85 % | 0,76 | 0,67 / 0,79 | 0,34 / 0,62 |
  | M3 | 0,52 | 77 % | 0,71 | 0,61 / 0,75 | 0,11 / 0,43 |
  | Concentração constante = média de treino da própria bacia × Q obs | 0,45 | 68 % | 0,71 | 0,73 / 0,80 | não aplicável |
  | Concentração constante global (mediana das médias de treino, 0,62 mg/L) × Q obs | −0,43 | — | — | — | −0,06 |

  [fato] Leitura: a referência com a média da própria bacia supõe o nível conhecido (só vale no teste temporal); com média global a referência cai para −0,43. O professor apontou que "inferir a média não é simples" — ou seja, a referência de 0,45 subestima o modelo no cenário espacial. [fato: comentário do professor; interpretação: inferência]
- **RMSE por bacia, A2 perda NSE** (872 bacias): mediana 0,37 mg/L; RMSE/média 0,49. Por classe: < 0,5 → 0,12 (0,55); 0,5–2 → 0,54 (0,52); 2–5 → 1,22 (0,43); > 5 → 2,74 (0,41). [fato]
- **A2 × LSTM bacia a bacia (perda NSE)**: A2 melhor em 46 % das 781 bacias; correlação do NSE entre os modelos 0,82 (valores cortados em [−1, 1]); no Chesapeake (111 bacias) A2 melhor em 53 %. [fato]
- **Nível da bacia (A2 perda NSE)**: 85 % das bacias com média simulada dentro de ±50 % da observada; r = 0,93 em log; bacias com NSE ruim concentradas fora dessa faixa. [fato]
- Chesapeake: 121 bacias com o gauge dentro do contorno do CBP, 111 avaliáveis. Mediana da LSTM_nse = −0,055 (arredondada como −0,06 no deck antigo e −0,05 na figura nova). [fato]

### 4.2 PUB — resultados já obtidos (NSE mediano por fold nas bacias escondidas)

| Fold | LSTM perda RMSE | LSTM perda NSE | A2 perda RMSE | A2 perda NSE |
|---|---|---|---|---|
| 0 | −0,78 | −0,60 (n = 175) | −0,65 | pendente |
| 1 | −0,39 | −0,43 (175) | −0,32 | pendente |
| 2 | −0,53 | −0,49 (177) | cancelado | pendente |
| 3 | −0,49 | −0,43 (171) | cancelado | pendente |
| 4 | −0,63 | −0,37 (174) | cancelado | em treino |

LSTM perda NSE, RMSE 1,60–2,25 mg/L e Pearson 0,67–0,78 por fold; média das medianas −0,46 (perda RMSE: −0,56). [fato] Os resultados da LSTM perda NSE por fold provavelmente não estão no log da frente [verificar].
Para a comparação final: trazer `teste_ep100_*/sim` de cada fold (A2 e LSTM) ao PC e calcular NSE, log NSE e carga (com a referência global) por bacia, combinando os 5 folds.

### 4.3 Correções e ressalvas
- **`nmul = 4`** no A2 (config e padrão do `vo_07`), não 1 como foi dito na conversa; saída = média de 4 conjuntos de parâmetros. [fato] Confirmar que nenhum `qsub` do A2_nse passou outro `NMUL` [verificar].
- **"NSE 50/50"**: nunca rodado; a perda do A2_nse é só `NseBatchLoss` (eps 0,1), conferido no config. [fato]
- Faixas de ACQOP, WSQOP, IOQC, AOQC são provisórias (o manual não dá máximos). Parâmetros da superfície carregam ~10 % da carga e são provavelmente pouco identificáveis. [inferência]
- Fundo do mapa NO3 (fig4) é IDW das médias das próprias bacias: ilustrativo, não independente. [fato]
- Explicação do ciclo de inverno (menos absorção vegetal, mais lixiviação) não verificada na literatura. [inferência]
- Causas prováveis do NSE baixo em bacias de NO3 baixo/intermediário (ruído perto do limite de detecção; fontes pontuais; processos no rio) são hipóteses, não testadas. [inferência]
- Referências a conferir antes de citar: Kratzert et al. 2019 (HESS) como origem do NSE* com eps 0,1 [verificar]; variantes "adjoint" do HBV no hydrodl2 e sua motivação [verificar]; nome completo do IWAND (Chang et al. 2026, Sci. Data) [verificar]. Encontrado: Tsai et al. 2021, Nat. Commun., doi 10.1038/s41467-021-26107-z (dPL × calibração sítio a sítio).
- O PUB atual é por folds com restrição de COMID (D17); confirmar no `dhspf_decisoes.md` se os folds são aleatórios (PUB) ou regionais (PUR). [verificar]

### 4.4 Ressalvas incorporadas de `claude/dhspf_estado_vo_20261201.md` (outra sessão, 2026-12-01; documento substituído por este)
- **"Bias" do dMG não serve para NO3 esparso** (+31 % no M3): provavelmente soma a predição em todos os dias e o alvo só nos dias com amostra [inferência, não verificado no código]. Usar as métricas do `vo_09` e dos scripts de comparação.
- **`flow_regime: null` na LSTM de NO3** é obrigatório: `high` multiplica a saída por `prcp_mean` e estraga a concentração [fato, verificado no código].
- **Negativos da LSTM**: 0,12 % dos dias-bacia, mínimo −1,46 mg/L; `RmseCombLoss` corta no termo log, `NseBatchLoss` não corta [fato]. Em dias com amostra: 203 (perda NSE) e 22 (perda RMSE) — ver 4.1.
- **`conc_no_flow = 0.0`**: se for trocado para NaN, o `mode=test` do dMG falha [fato].
- **Normalização no PUB**: as estatísticas de normalização das entradas usam as 911 bacias; equivale a bacia sem medição com entradas conhecidas — aceitável, mas registrado [fato].
- **Regra de ~3.100 iterações por processo** (travamento observado na Fase 1, SNOW+PWATER): não verificado se se aplica ao `HspfQobs` [verificar].
- **Hardlinks no PC**: arquivos em `modelo/saidas/n_vazao_obs/` com nlink > 1 são recusados pela ponte do Claude; foi usada a cópia "sim - Copy" [fato].
- **Duas avaliações da A2 na época 20** (`teste_ep20_1044544.ada` e `teste_ep20_1044546.ada`) do mesmo checkpoint; provável qsub duplicado [inferência]; não afeta resultados.
- **PET de Hamon** (`f1_08_pet_hamon_iwand.py`) escrita de memória, conferida só numericamente; falta a fonte (McCabe & Markstrom 2007) [verificar].
- **D25 (correção de warmup em `nn_model.py` do dMG)** ainda não comunicada ao projeto dMGB-SED [fato].
- Próxima etapa científica listada lá, ainda não decidida: comparação com a frente qm_ (mesmas bacias e dias); FQS/NLOADF dinâmicos; multi-objetivo vazão + NO3; representação da tendência de NO3; decaimento no canal (NUTRX mínimo).

---

## 5. Arquivos e scripts principais (caminhos no PC, `C:\Users\Ivan\Desktop\HSPF\`; no servidor `$HOME/projetos/HSPF/`)

Modelo e dMG:
- `modelo/dhspf/src/dhspf/models/hspf/hspf_qobs.py` (classe `HspfQobs`), `.../hspf/pqual.py` (`pqual_step`, `conc_mgl`), `modelo/dhspf/tests/test_hspf_qobs.py` (13 testes; rodar com `rodar_testes.bat` no env `dmgb_cuda`).
- dMG: `dmg/models/phy_models/hspf_qobs.py` (ponte), `dmg/core/data/loaders/iwand_folds.py`, `iwand_loader.py` (original em `iwand_loader.py.orig_20261128`), `conf/observations/iwand_nitrogen_vo.yaml`.
- Configs (`conf/`): `config_dhspf_qobs_iwand.yaml` (M3), `config_dhspf_qobs_iwand_a2.yaml`, `config_dhspf_qobs_iwand_a2_nse.yaml`, `config_lstm_no3_iwand.yaml`, `config_lstm_no3_iwand_nse.yaml`.

Scripts (`scripts/`):
- `vo_07_treino_hspf_qobs_cenapad.pbs` (treino; variáveis EXP, CONFIG, FOLD, INICIO, FIM, BATCH=400, NMUL=4, CKPT=hspfqobs, PKL).
- `vo_08_teste_hspf_qobs_cenapad.pbs` (avaliação; EXP, EPOCA, CONFIG, FOLD, CKPT).
- `vo_09_referencia_climatologia.py` (R0/R1; saída `vo_09_climatologia/`).
- `vo_11_cadeia_testegpu.sh` (treino em blocos no testegpu).
- `vo_12_teste_iwand_folds.py` (testes da máscara de folds).
- `vo_13_pub_lstm_cenapad.sh` (PUB da LSTM).
- `vo_16_avaliacao_folds_testegpu.sh` (novo, 2026-12-01; avaliação automática dos folds; 3.520 B).
- Submissão usada para os folds do A2 (histórico do lovelace): `qsub -q miggpu24h -N A2n_f$k -l walltime=24:00:00 -j oe -o "$L/vo_07_A2_nse_f${k}_ep001_100.log" -v EXP=A2_nse_f$k,CONFIG=$C,FOLD=$k,INICIO=0,FIM=100 $S`.

Saídas no PC (`modelo/saidas/n_vazao_obs/`):
- Simulações do teste temporal: `vo_07_A2_nse/teste_ep100_1045055.ada/sim/`, `vo_07_LSTM_nse/teste_ep100_1044954.ada/sim/`, `vo_07_A2c/teste_ep100_1044622.ada/sim/`, `vo_07_LSTM/teste_ep100_1044510.ada/sim/`, `vo_07_M3/teste_ep100*/sim/`.
- Figuras e tabelas: `vo_15_figuras_atualizacao/` (fig1–fig6, tabelas, `fig_build.py`) e `vo_15_figuras_atualizacao/a2nse/` (figA–figK, `per_basin_logNSE.csv`, `per_basin_logNSE_pure.csv`, `per_basin_load_NSE.csv`; scripts `fig_a2nse.py`, `fig_rmse.py`, `fig_map_a2_lstm.py`, `fig_ches_a2_lstm.py`, `fig_load_maps.py`, `nselog.py`, `nse_load.py`).
- Contorno do Chesapeake: `dados/00_externos/chesapeake_watershed.geojson`.

Docs do projeto: `claude/dhspf_log_n_vazao_obs.md` (log da frente), `claude/dhspf_servidor_cenapad.md` (guia do servidor), `claude/dhspf_decisoes.md`.

Regras que continuam valendo: chave da API do USGS só na variável `API_USGS_PAT` do env `dhspf-dados` (nunca em scripts, logs ou docs); envio ao CENAPAD por upload no WinSCP (não "Synchronize") seguido de `sed -i 's/\r$//'` em .pbs/.sh e conferência de tamanho; não mover, renomear ou apagar sem perguntar; não sobrescrever dados brutos.
