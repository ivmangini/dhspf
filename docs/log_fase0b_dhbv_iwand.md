# dHSPF — Log da Fase 0b: dHBV sobre as bacias IWAND (vazão)

Início: 2026-11-14. Objetivo: treinar o δHBV (mesma configuração do baseline CAMELS, D22) sobre as 911 bacias IWAND como baseline de vazão, usando o loader `IwandLoader`.

## Arquivos (PC e CENAPAD)
- `modelo/generic_deltamodel-master/src/dmg/core/data/loaders/iwand_loader.py` (classe `IwandLoader`, herda `HydroLoader`)
- `modelo/generic_deltamodel-master/conf/observations/iwand_nitrogen.yaml`
- `modelo/generic_deltamodel-master/conf/config_dhbv_iwand.yaml` (treino 1980-01-01..2007-12-31; teste 2007-01-01..2017-12-31, métricas 2008–2017 após 365 dias de aquecimento)
- `scripts/f0b_01_preflight_dhbv_iwand.py`
- `scripts/f0b_02_preflight_iwand_cenapad.pbs` (MODO=gpu|cpu; cpu usa `device=cpu model.nn.name=LstmModel`)

## Pre-flight no PC (2026-11-14)
- Todas as verificações [OK]. 1132 iterações/época; 1,89 s/iteração (GPU RTX 5050); ~59 h para 100 épocas; pico de VRAM 5,37 GB.

## Pre-flight no CENAPAD (2026-11-14)
SHA256 do pickle no servidor (iguais nos dois jobs): `1240c2a1f7cb95d65052311d593af8baef70ea9cba39d572f5d7ad6a6cdd968a`. Ainda não comparado com o hash do pickle no PC.

| | GPU (job 1039564.ada) | CPU (job 1039565.ada) |
|---|---|---|
| Fila / nó | testegpu / adagp01 | testes / adano58 |
| Hardware | A100-PCIE-40GB MIG 4g.20gb; 8 CPUs | AMD EPYC 7662; 4 threads |
| Rede | CudnnLstmModel | LstmModel (desvio) |
| Carga do loader | 2,8 s | 2,4 s |
| Iteração 1 / 2 | 2,11 s / 1,72 s | 3,10 s / 2,95 s |
| Perda it. 1 / 2 | 0,9970 / 1,2523 | 1,0058 / 1,2595 |
| Pico de VRAM | 5,33 GB alocada; 5,69 GB reservada | — |
| Estimativa (só treino) | 32,4 min/época; 54,0 h / 100 épocas | 55,6 min/época; 92,6 h / 100 épocas |
| Resultado | CODIGO_FINAL=0 | CODIGO_FINAL=0 |

Verificações [OK] em ambos: 911 bacias; treino 10.227 dias; teste 4.018 dias; alvo com 1 coluna; 77 atributos sem STR_QE_*; forçantes [PREC, GATMP, PETINP]; x_phy sem NaN; GATMP em °C. Alvo de treino: 27,31% NaN, mediana 0,426 mm/d, máx. 241,5 mm/d. Médias x_phy: PREC 2,753; GATMP 11,93; PETINP 4,312 (PETINP > PREC: pendente de exame).

## Leitura (inferência)
- MIG 4g é ~9% mais rápida que o PC (1,72 vs 1,89 s/it.). Ganho pequeno; a vantagem do servidor é não ocupar o PC e permitir jobs paralelos.
- CPU com 4 threads é ~1,7× mais lenta que a MIG. A afirmação anterior (outro chat) de CPU 3–4× mais rápida não se confirmou nesta configuração com 4 núcleos; com 16 núcleos (par16) não foi medido.
- Estimativas baseadas em 2 iterações; no CAMELS/CENAPAD o tempo por época cresceu ~20% ao longo do job (655 → ~800 s). Margem recomendada: ~65–70 h para 100 épocas em GPU.

## Ocupação das filas (2026-11-14 ~15:22)
- `miggpu`: 2 jobs rodando (1039259, 1039260; 168 h cada), 1 retido, 1 na fila (1039293, 72 h); sem previsão de início (`qstat -T`).
- `miggpu24h`: 1 rodando, 0 na fila. Atenção: `max_run` da fila = 1 job no total (resumo CENAPAD, §11); cada segmento espera o job em execução terminar (≤ 24 h).
- `par16`: 33 rodando, 54 na fila.

## Decisão D24 (usuário, 2026-11-14): opção B
Treino na `miggpu24h`, em 5 segmentos de 20 épocas (0→20→40→60→80→100), encadeados com `-W depend=afterok`, retomada por checkpoint. Script: `scripts/f0b_03_treino_dhbv_iwand_cenapad.pbs`. Saída única: `modelo/saidas/fase0b_dhbv_iwand/` (checkpoints em `model/`; `training_log_epA_B.csv` por segmento).
Segmento de 20 épocas: 20 × 32,4 min ≈ 10,8 h na MIG 4g; folga para fatia 3g (mais lenta) e para o crescimento do tempo por época observado no CAMELS.
Desvio: retomada por checkpoint (não bit a bit igual a um treino contínuo), como no CAMELS.

Submissão (lovelace):
```bash
S="$HOME/projetos/HSPF/scripts/f0b_03_treino_dhbv_iwand_cenapad.pbs"
L="$HOME/projetos/HSPF/docs/logs"
J1=$(qsub -q miggpu24h -N iw_dhbv_020 -l walltime=24:00:00 -j oe -o "$L/f0b_03_treino_ep001_020.log" -v INICIO=0,FIM=20 "$S")
J2=$(qsub -q miggpu24h -N iw_dhbv_040 -l walltime=24:00:00 -j oe -o "$L/f0b_03_treino_ep021_040.log" -v INICIO=20,FIM=40 -W depend=afterok:$J1 "$S")
J3=$(qsub -q miggpu24h -N iw_dhbv_060 -l walltime=24:00:00 -j oe -o "$L/f0b_03_treino_ep041_060.log" -v INICIO=40,FIM=60 -W depend=afterok:$J2 "$S")
J4=$(qsub -q miggpu24h -N iw_dhbv_080 -l walltime=24:00:00 -j oe -o "$L/f0b_03_treino_ep061_080.log" -v INICIO=60,FIM=80 -W depend=afterok:$J3 "$S")
J5=$(qsub -q miggpu24h -N iw_dhbv_100 -l walltime=24:00:00 -j oe -o "$L/f0b_03_treino_ep081_100.log" -v INICIO=80,FIM=100 -W depend=afterok:$J4 "$S")
echo $J1 $J2 $J3 $J4 $J5
```
Nota: `max_queued` por usuário na `miggpu24h` = 4; o 5º `qsub` foi recusado e o segmento 81–100 foi submetido depois (job 1039710.ada), dependente do 1039613.

## Treino concluído (2026-11-17)
- 5 segmentos com `TREINO_CONCLUIDO` e `CODIGO_FINAL=0`: 1–20 (fim 15/11 10:22), 21–40 (1039611; 15/11 20:26), 41–60 (1039612; 16/11 07:01), 61–80 (1039613; 16/11 17:12), 81–100 (1039710; 17/11 14:46). Horários do servidor (−03).
- ~1,65 s/iteração; ~31 min/época; ~10,5 h/segmento; sem espera entre segmentos. VRAM ~6,3 GB.
- Saídas: `modelo/saidas/fase0b_dhbv_iwand/model/hbv_ep100.pt` (2.407.977 bytes); `training_log_ep{1_20,21_40,41_60,61_80,81_100}.csv`.

## Avaliação da época 100 (job 1040665.ada, testegpu, 2026-11-17)
Script `scripts/f0b_04_teste_dhbv_iwand_cenapad.pbs`; `mode=test`; métricas em 2008-01-01..2017-12-31. dMG 2,21 min; `AVALIACAO_CONCLUIDA`; `CODIGO_FINAL=0`. Saída: `fase0b_dhbv_iwand/teste_ep100_1040665.ada/`.

| Métrica (911 bacias; 868 finitas) | Mediana | P25 | P75 |
|---|---|---|---|
| NSE | 0,7329 | 0,5571 | 0,8095 |
| KGE | 0,6810 | 0,5398 | 0,7871 |
| Corr | 0,8791 | 0,8127 | 0,9157 |
| FLV (%) | 0,53 | −20,97 | 30,97 |
| FHV (%) | −17,83 | −29,20 | −7,70 |
| RMSE vazões baixas (mm/d) | 0,0431 | 0,0192 | 0,0885 |
| RMSE vazões altas (mm/d) | 1,8645 | 0,9823 | 3,7673 |

Resumo do dMG (medianas): Bias −0,102; RMSE 0,707; absFLV 26,81; absFHV 20,47. NSE < 0 em 40 bacias; NaN em 43 (sem observação utilizável no teste, a verificar).
Comparação (não direta: bacias, período e forçante diferentes): CAMELS 671, época 100 (D22): NSE 0,7414; KGE 0,7377; FHV −11,36%.

## Análise das métricas (f0b_05_analise_metricas_iwand.py, PC, 2026-11-17)
Saídas: `modelo/saidas/fase0b_dhbv_iwand/analise_teste_ep100/` (metricas_por_bacia.csv, resumo_por_tipo.csv). Ordem das bacias conferida (lista = gage_id.npy = pickle).

| Grupo | n (finitas) | NSE<0 | NSE | KGE | FHV % | FLV % | pbias % |
|---|---|---|---|---|---|---|---|
| todas | 911 (868) | 40 | 0,733 | 0,681 | −17,8 | 0,5 | −14,0 |
| pareado (E1b) | 679 (644) | 27 | 0,726 | 0,680 | −17,8 | −0,9 | −14,3 |
| vazão própria (E1a) | 232 (224) | 13 | 0,740 | 0,684 | −18,0 | 5,4 | −11,8 |

- 43 bacias com NSE NaN: todas com 0 dias de vazão observada em 2008–2017 (série de vazão fora do período de teste). Não é falha do modelo.
- 40 bacias com NSE < 0: concentradas no oeste (UT, CA, OR, ID, NV, AZ), no TX/KS/AR e em rios grandes e regulados; muitas com FHV muito positivo (picos superestimados) ou perto de −90 % (rios grandes do KS). Caso extremo: USGS-0414826503 (22,8 km², 915 dias), NSE −39.555, FHV +12.186 % — verificar a série de vazão.
- PET: PETINP (NLDAS) mediana 1.556 mm/ano vs TOT_WBM_PET 715 (razão 2,09); PREC 1.058 vs TOT_WBM_PPT 1.080 (razão 0,98, controle). Spearman(razão PET, FHV) = −0,237.

## PET: conclusão (2026-11-17)
- Chat de dados: não há erro de conversão. PETINP = PEVAP do NLDAS-2 (Penman modificado, Mahrt & Ek 1984; evaporação de superfície livre; kg/m²/h somado para diário; `e2_03_forcantes_hspf.py` l. 77, decisão D3-B). TOT_WBM_PET = PET de Hamon (só temperatura) do balanço hídrico do USGS (McCabe & Wolock 2011). A razão ~2 vem da diferença de métodos.
- Manual do HSPF: PWATER/EVAPT — PET "typically using U.S. Weather Bureau Class A pan records plus an adjustment factor"; EXT SOURCES (p. 649–650) — MFACTR multiplica a série de origem (padrão 1,0). Sem faixa numérica para o fator no manual nem no Tech Note 8.
- Antecedente (`claude/dhspf_log_etapa3_iwater.md`, calibração em 12 bacias sem rede, 2026-11-11): PET sem alteração (decisão do usuário); o viés de volume fechou com LZETP 0,24–0,37; AET/PET ≈ 0,4–0,6.
- Decisão do usuário (2026-11-17, recomendação do chat Fase 0; mantém a decisão anterior, sem D nova):
  1. δHBV: baseline mantido com a PETINP como fornecida; registrar que a PET é Penman de superfície livre e provavelmente explica parte do FHV negativo.
  2. dHSPF: primeiro treino sem multiplicador de PET (LZETP, AGWETP e BASETP regulam a ET; um multiplicador seria redundante com o LZETP).
  3. Multiplicador de PET só como ablação condicional, se no treino IWAND houver viés de ET/cheias não resolvido ou LZETP preso no limite da faixa.
  4. Diagnóstico obrigatório no 1º treino do dHSPF: distribuição do LZETP aprendido e AET/PET por bacia; comparar AET com produto externo (ex.: MODIS, como em Feng 2022).

## Baseline LSTM pura (início 2026-11-17)
- Decisão do usuário (recomendação do chat Fase 0): forçantes = 6 climáticas (PREC, GATMP, DTMPG, WINMOV, SOLRAD, PETINP); perda NseBatchLoss e 300 épocas, como em example/conf/config_lstm.yaml; demais hiperparâmetros do exemplo (rho 365, warmup 365, batch 100, hidden 256, dropout 0,5, Adadelta lr 1,0, flow_regime high); mesmos 77 atributos e períodos do δHBV.
- Arquivos: `conf/config_lstm_iwand.yaml`; `scripts/f0b_06_preflight_lstm_iwand.py`; `scripts/f0b_07_preflight_lstm_cenapad.pbs`.
- Pre-flight 1 (job 1040743.ada, testegpu, MIG 3g.20gb): dados OK (9 conferências; entrada 83 colunas; 548.097 parâmetros); falha na 1ª iteração: saída com 730 passos vs alvo com 365.
- Causa (verificada no código): `model_handler.py` cria `NnModel(config=self.config['model'])`, mas `wrappers/nn_model.py` (forward) lia `self.config.get('model', {}).get('warmup', 0)` → warmup = 0 → a LSTM não retira o aquecimento.
- Correção (decisão do usuário, 2026-11-17; altera o núcleo do dMG, compartilhado com o dMGB-SED): `warmup = self.config.get('warmup', self.config.get('model', {}).get('warmup', 0))` (compatível com o formato antigo). Original salvo em `src/dmg/models/wrappers/nn_model.py.orig_20261117` (PC; no CENAPAD, cópia equivalente). Afeta só modelos de rede pura. A avisar o projeto dMGB-SED e, se for o caso, reportar ao MHPI.
- Aviso do numpy ("Degrees of freedom <= 0") no NseBatchLoss: bacias com 0–1 dia de vazão no treino têm desvio indefinido; são mascaradas na perda.

- Pre-flight 2 (job 1040750.ada, após a correção): saída (365, 100, 1) = alvo; perdas finitas; 0,03 s/iteração; 0,6 min/época; ~3,2 h para 300 épocas; VRAM 5,46 GB.
- Treino (script `scripts/f0b_08_treino_lstm_iwand_cenapad.pbs`, miggpu24h, um só job): `TREINO_CONCLUIDO: épocas 1–300`; 0 lotes com perda não finita; `CODIGO_FINAL=0`. Checkpoint `modelo/saidas/fase0b_lstm_iwand/model/cudnnlstmmodel_ep300.pt`.
- Avaliação (job 1040796.ada, testegpu, `scripts/f0b_09_teste_lstm_iwand_cenapad.pbs`; 2008–2017; dMG 0,18 min; `AVALIACAO_CONCLUIDA`; `CODIGO_FINAL=0`).

## Comparação dos baselines de vazão no IWAND (teste 2008–2017; 868 bacias finitas)

| Mediana | δHBV ep100 | LSTM ep300 | Ref. Benchmarks CAMELS: δHBV / LSTM |
|---|---|---|---|
| NSE (P25–P75) | 0,733 (0,557–0,809) | 0,732 (0,585–0,821) | 0,73 / 0,73–0,74 |
| KGE | 0,681 | 0,737 | 0,73 / 0,76–0,78 |
| Corr | 0,879 | 0,881 | — |
| FHV % (abs) | −17,8 (20,5) | −8,1 (15,3) | −8,89 (15,29) / −4,1 a −4,3 (13,5–15,0) |
| FLV % (abs) | 0,5 (26,8) | −19,9 (32,5) | 50,93 (56,53) / −20,72 a 29,70 |
| RMSE baixas (mm/d) | 0,043 | 0,049 | 0,074 / 0,023–0,055 |
| RMSE altas (mm/d) | 1,865 | 1,543 | — |
| NSE < 0 | 40 | 35 | — |

Leitura (inferência): NSE empatado; a LSTM representa melhor as cheias (FHV −8 vs −18%; KGE 0,74 vs 0,68) e o δHBV as vazões baixas. Coerente com a hipótese da PET: as duas recebem a PETINP, mas a LSTM pode aprender a ponderá-la livremente e o δHBV não tem como reduzi-la diretamente. Diferenças de forçantes (6 na LSTM, 3 no δHBV) também contribuem. Uma semente cada.

## Análise por grupo da LSTM (f0b_05 com argumentos, PC, 2026-11-17)
Saídas: `modelo/saidas/fase0b_lstm_iwand/analise_teste_ep300/`.

| Grupo | NSE<0 | NSE | KGE | FHV % | FLV % | pbias % |
|---|---|---|---|---|---|---|
| todas (868 finitas) | 35 | 0,732 | 0,737 | −8,1 | −19,9 | −12,5 |
| pareado (644) | 26 | 0,729 | 0,738 | −7,9 | −23,4 | −12,7 |
| vazão própria (224) | 9 | 0,744 | 0,735 | −9,8 | −14,3 | −12,2 |

- Mesmas 43 bacias NaN (sem vazão em 2008–2017).
- 24 das 35 bacias com NSE < 0 na LSTM também têm NSE < 0 no δHBV (idx 9, 43, 129, 160, 265, 284, 344, 345, 346, 506, 510, 513, 540, 703, 729, 733, 758, 805, 816, 822, 826, 827, 850, 852): Califórnia (CEDEN), Utah, Oregon, Kansas, Flórida, pequenas USGS; USGS-0414826503 (idx 703) é o pior nos dois (NSE −48.829 na LSTM). Inferência: problema concentrado em bacias específicas (dados, regulação, aridez), não em um modelo.
- idx 49 (21FLGW_WQX-3555) e 56 (21FLHILL_WQX-113) têm métricas idênticas: dois postos de qualidade pareados à mesma estação de vazão (mesma área 405,26 km²).
- Spearman(razão PETINP/WBM, FHV) = −0,21 na LSTM (−0,24 no δHBV): a associação com a razão de PET aparece nos dois modelos; enfraquece a leitura de que ela é específica da incapacidade do δHBV de reduzir a PET (pode refletir aridez/região).

Pendências: verificar a vazão de USGS-0414826503 (pior bacia nos dois modelos); contagens corrigidas em 2026-11-17: 232 própria + 679 pareadas (E1 = 233 + 696; o corte da E6 retirou 1 própria e 17 pareadas); teste espacial (D17), a rodar junto com o dHSPF.
