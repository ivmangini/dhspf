# dHSPF — Log da frente "vazão MHPI como entrada" (D34, prefixo `qm_`)

Início deste log no PC: 2026-11-27 (sessão Claude Code a partir de `docs/dhspf_handoff_q_mhpi_20261127.md`).
Objetivo (D34): usar a vazão simulada pelo δHBV2.0 (Song et al. 2025, Zenodo 10.5281/zenodo.13774373 v7) como forçante do modelo de nitrato (`HspfQobs`, M3/D33), em experimento paralelo ao vo_07. Regra: não alterar o pickle original nem saídas `vo_`.

Nota: o log da frente no projeto do chat (`claude/dhspf_log_n_vazao_mhpi.md`) e os demais `claude/*.md` citados no handoff **não existem no PC**. Este arquivo registra o que foi feito nesta sessão; copiar para o log do chat se for o caso.

## Mudança de premissa do handoff
- A rede funciona na sessão do Claude Code (PowerShell/Python do env `dhspf-dados` acessam Zenodo, S3 e Google Drive). Os scripts abaixo foram rodados pelo Claude no PC.
- Prefixos reais no S3 (diferentes do handoff): `1980-2020_daily_streamflow_gages`, `1980-2020_daily_streamflow_merit`, `1980-2020_daily_flux_merit`; há também `dhbv2.0_dataset_tutorial.ipynb` no bucket.

## Arquivos (scripts)
| Script | Função |
|---|---|
| `scripts/qm_00_download_mhpi.py` | Ponto 1: download sem edição (Zenodo + Zarr de postos do S3), manifesto e SHA256. Modo `--listar` não grava nada. |
| `scripts/qm_01_montar_serie_mhpi.py` | Ponto 3: séries UH e dMC por bacia [911, 16071] mm/dia + tabela + conferência de alinhamento. |
| `scripts/qm_02_inventario_merit.py` | Ponto 5: inventário da rede MERIT (sem ler Predictions) e trecho MERIT mais próximo do ponto NO3. |
| `scripts/qm_00b_download_merit_basins.py` | Download sem edição dos `.dbf` do MERIT-Basins (uparea). |
| `scripts/qm_03_conferir_area_merit.py` | Conferência de área (uparea × WSHDBDSqKM) e escolha do trecho por área. |
| `scripts/qm_04_extrair_serie_merit.py` | Extração de Predictions (δMC MERIT) só para os COMIDs selecionados; conferência de unidade; série em mm/dia. |

Todos: caminhos no topo, somente leitura das entradas, saída em pasta nova, recusam sobrescrever.

## Ponto 1 — Download (2026-11-27)
Destino: `dados/00_brutos/mhpi/` (54 arquivos, 824 MB). Log: `docs/logs/qm_00_download_mhpi_20261127_210613.log`.
- Zenodo record 18217417 = v7 (última versão em 2026-11-27; `relations.version.is_last = true`), DOI da versão 10.5281/zenodo.18217417, conceito 10.5281/zenodo.13774373, modificado 2026-01-12, licença CC BY 4.0.
  - `Readme.docx` 18.877 B, MD5 confere, SHA256 `31c7685341b502cfa8e50b8f5e0442e0801fc3b04aa3a08a2f6d1e8f01a7c324`.
  - `dhbv2_dataset_download.ipynb` 1.557.569 B, MD5 confere, SHA256 `d87999aa81ea7dcc77309c143f4ea20b68c65973429a02dca9b4aff4999b9119`.
- `1980-2020_daily_streamflow_gages/` (Zarr, 50 objetos, 822,4 MB). SHA256 agregado do store `3140d30706e3611feec87e32966044dc553b5af1d1d7b64b6da6c052f5d49933`. Atributo `Version`: `Dataset:v1.2.0 | dMC:v1.3.2 | MERIT_Hydro_v07_Basin:v1.0_bugfix1 | Forcings:DaymetV4R1`; `DateCreated` 18 June 2025.
- Conferência: 26 objetos com MD5 (ETag) conferido; 24 blocos de simulação (UH e dMC, 20–29 MB, upload multipart) só por tamanho. Zarr local idêntico ao remoto (arrays e atributos).
- Manifesto e registro: `dados/00_brutos/mhpi/qm_00_manifesto_20261127.csv`, `qm_00_registro_20261127.json`.

## Ponto 2 — Readme e metadados (2026-11-27)
O Readme é curto e desatualizado (cita pastas e notebook com nomes antigos). Respostas vieram do Zarr e do notebook:
1. **Unidade: ft³/s** (atributo `units` de `dHBV2.0UH_simulation`, `dHBV2.0dMC_simulation`, `Observations`; o notebook converte com ×0,0283168). O "mm/dia" do paper é unidade interna do modelo. Conferência: média por posto convertida p/ mm/dia → mediana ~0,95–0,99, p95 ~2,5.
2. **Variáveis**: UH = δHBV2.0 com hidrograma unitário; dMC = mesmo modelo com Muskingum-Cunge diferenciável; `Observations` = vazão observada nos postos; `GAGEID` (8, 9 ou 15 dígitos); `Time`; atributo `DrainageArea_km2` (12–49.802 km²). Formas [7368, 14976] float32.
3. **Lista das 2.807 bacias de treino: não existe** no Readme, notebook nem Zarr (nem no paper).
4. **Motivo de exclusão de postos: não informado.** Área máxima no produto 49.802 km² (compatível com a ausência > ~50.000 km² vista no e7_01) — inferência.

Achados:
- `Time` real: 1980-01-01..2020-12-31 (14.976 dias, contínuo); atributos `StartTime/EndTime` dizem 1980-01-02..2020-12-30 (não batem).
- **δMC é NaN em todos os postos em 1980-01-01 e 2019-12-31..2020-12-31** (368 dias). UH sem NaN.
- 599 postos com `Observations` 100% NaN.

## Ponto 4 — e7_01 (do handoff)
O e7_01 checou a **estação pareada** (`estacao`), não o Gauge-ID do ponto NO3 (linhas 308–311). Sem mudança.

## Ponto 3 — Série por bacia (2026-11-27)
Saída: `modelo/saidas/n_vazao_mhpi/qm_01_serie/` (caminho "a confirmar" do handoff; adotado).
- Conversão regra E1: mm/dia = ft³/s × 2,446576 / A; A = área usada na E1 (`e1_07_resumo_por_posto.csv`, coluna `area_usada`): USGS da estação (E1b: estação pareada) em 906 bacias, IWAND em 5.
- No produto: 680/911 (E1a 136, E1b 544). UH: 14.976 dias válidos em todas; dMC: 14.608 (sem 2020).
- `q_mhpi_uh_mm_dia.npy` SHA256 `02b6effcfab51b270aeb2df413d47d58559ca2815691af5027f648df8cd333de`; `q_mhpi_dmc_mm_dia.npy` SHA256 `07b44e9eddd0d0342e76d86e5fab233b8b09e932ab21a0021cd539a332bad8af`.
- Coluna `treino_2807` = "indisponivel".
- **Conferência de alinhamento**: `Observations` do produto convertida pela mesma regra × alvo `q_mm_dia` do pickle original: razão mediana e correlação = 1,0000 nas 679 bacias comparáveis. Exceções: idx 563 (0 dias comuns; Observations vazia no MHPI), idx 640 (corr 0,978), idx 902 (razão 1,045, corr 0,924) — provável diferença de limpeza E1/revisões do NWIS (inferência).
- Área MHPI × área usada: razão mediana 1,0007; 3 bacias fora de [0,9; 1,1]. Mantida a área da E1.
- Incidente: `np.corrcoef` derrubou o processo (DLL do MKL não carrega com env não ativado); substituído por Pearson manual.

## Ponto 5 — Inventário MERIT (2026-11-27)
Saída: `modelo/saidas/n_vazao_mhpi/qm_02_inventario_merit/`. Leitura só de `COMID`, `GAGEID`, `Geometry` (~113 MB em memória).
- `streamflow_merit` 12,90 GB (zonas 71–78; zona 74 = 4,84 GB); `flux_merit` 37,05 GB. 341.922 COMIDs, sem repetição entre zonas.
- `Predictions` float64 [n_COMID, 14974], blocos (728, 468); `Time` 'days since 1980-01-02' → 1980-01-02..2020-12-30. **Sem atributo de unidade** (confirmado m³/s depois, ver qm_04).
- `GAGEID` da rede: filtro vlen-utf8 com dtype `<U8`, que o zarr 2.18 não decodifica; lido com numcodecs.
- Trecho mais próximo do ponto NO3: distância p50 31 m, p90 171 m. Validação com o COMID atribuído pelo MHPI: 98,3% (641/652) pelas coordenadas da estação; 97,7% (129/132) nas E1a pelo ponto NO3; 100% quando há 1 só trecho a ≤ 500 m. Erros: confluências.
- 911 bacias → 780 COMIDs distintos.

## Conferência de área (2026-11-27/28)
- Download autorizado pelo usuário: 7 `.dbf` `riv_pfaf_7{1,2,3,4,5,7,8}_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf` (~105 MB) do Google Drive do reachhydro (pasta `MERIT-Hydro_v07_Basins_v01_bugfix1/pfaf_level_02`, mesma versão do produto) → `dados/00_brutos/merit_basins/`, registro `qm_00b_registro_20261127.json` (tamanhos conferidos; o Drive não publica checksum). Licença CC BY-NC-SA 4.0 (citar Lin et al. 2019; Yamazaki et al. 2019).
- Campos: COMID, uparea, NextDownID, up1–up4 etc. Todos os 341.922 COMIDs do produto têm uparea.
- Escolha do trecho por área (mínimo |ln(uparea/WSHDBDSqKM)| entre trechos a ≤ 1 km). Validação E1a: 97,7% = COMID do MHPI.
- Saída `modelo/saidas/n_vazao_mhpi/qm_03_area_merit/`. Classes: ok 0,90–1,10; aceitável 0,80–1,25.

| Grupo | ok | aceitável | não serve |
|---|---|---|---|
| 231 fora do produto | 108 | 32 | 91 |
| 680 no produto | 590 | 52 | 38 |

- "Não serve" nas 231: 37 bacias < 25 km² (limiar de canal do MERIT-Basins; 28 sem trecho a ≤ 1 km); 26 entre 25–100 km² com uparea 1,5–3× maior (uparea vale no fim do trecho); casos com razão 0,03–0,06 (ponto num afluente, rio principal > 1 km). Bacias > 50.000 km²: 35 ok + 1 aceitável.
- Aviso "ERROR 1: PROJ … proj.db" do GDAL fora do env ativado: inofensivo; o qm_03 aponta PROJ_LIB para o pyproj.

## Decisão do usuário (2026-11-28)
Usar a vazão MERIT nas bacias fora do produto de postos com classe **ok + aceitável** (140 de 231).

## Série δMC MERIT (2026-11-28)
Saída: `modelo/saidas/n_vazao_mhpi/qm_04_serie_merit/`. Leitura de Predictions só nas linhas necessárias (~4 min).
- **Unidade de Predictions = m³/s, confirmada**: 129 E1a (COMID escolhido = MHPI), razão mediana MERIT / (dMC postos × 0,0283168) = 1,012. A dispersão (p95 1,41) segue uparea/área do posto (diferença mediana 0,01) → o produto de postos é a vazão do trecho reescalada pela área do posto.
- Conversão: mm/dia = Q (m³/s) × 86,4 / uparea do trecho.
- `q_mhpi_merit_dmc_mm_dia.npy` [911, 16071] float32, 140 bacias preenchidas, SHA256 `ea5311c8ffec2b3587b7f65606868c2994d27f05b411cf4b855e954a0bee1a94`.
- Sem negativos; lâmina média por bacia: p5 0,06, mediana 0,77, p95 1,59 mm/dia.
- **2020 quase completo na rede MERIT** (99,7% válido), ao contrário do δMC do produto de postos.
- **Lacunas no próprio produto** (conferido direto no S3): 61 bacias com NaN, sobretudo zona 74, em blocos de ~46 dias; pior caso idx 9 (13.305 de 14.974 dias).

## Diagnóstico de vazão (2026-11-28)
Script `scripts/qm_05_diagnostico_vazao.py`; saída `modelo/saidas/n_vazao_mhpi/qm_05_diagnostico/`.
Período principal 2008–2017 (fora do treino da LSTM vo_02, 1980–2007, e do δHBV2.0, 1980–1995); 1981–2007 só referência (LSTM treinada nele). Alinhamento da LSTM conferido: NSE mediano 2008–2017 = 0,731 (vo_03: 0,730). Mínimo 365 dias por bacia.

| 2008–2017 | NSE med | NSE p25 | KGE med | PBIAS med | NSE<0 |
|---|---|---|---|---|---|
| 680 postos — UH | 0,765 | 0,584 | 0,740 | +11,3% | 36 |
| 680 postos — dMC | 0,750 | 0,572 | 0,759 | +6,7% | 29 |
| 680 postos — LSTM | 0,755 | 0,619 | 0,754 | −12,8% | 20 |
| 140 MERIT (n=120) — MERIT | 0,543 | 0,198 | 0,621 | −0,7% | 25 |
| 140 MERIT (n=120) — LSTM | 0,624 | 0,352 | 0,662 | −14,9% | 9 |

- Pareado nos mesmos dias: UH × LSTM empate (UH melhor em 52%, ΔNSE +0,009); MERIT × LSTM: MERIT melhor em 42% (ΔNSE −0,065), exceto > 10.000 km² (MERIT 0,662 × LSTM 0,582, n=53).
- Vieses opostos: MHPI superestima volume (UH +11%), LSTM subestima (−13%).
- Ressalva: a LSTM foi treinada nas mesmas bacias (vantagem espacial); o MHPI não foi calibrado bacia a bacia.

## Decisões do usuário (2026-11-28)
- Composição da vazão do pickle derivado: **UH nas 680 + MERIT só nas bacias > 10.000 km² (53)**.
- **178 bacias sem MHPI: LSTM pura** (vo_02), mantendo as 911 bacias (mesma config/normalização do vo_07; comparação feita nas 733).
- **Lacunas das séries MHPI** (2021–2023 em todas; blocos de ~46 dias na MERIT): **LSTM pura**.
- Com a UH nos postos, a pendência "δMC sem 2020" deixa de afetar o pickle.

## Pickle derivado (2026-11-28)
Script `scripts/qm_06_pickle_vazao_mhpi.py`; saída `modelo/saidas/n_vazao_mhpi/qm_06_pickle/`.
- `iwand_nitrogen_qm.pkl` (1.347.270.907 B; mesmo formato do vo_06: forcings [911, 16071, 21], mesma ordem), SHA256 `a0e2b830a74c309e667770a4e91a00187b482ae08a7c06d260d6eaafcf5fb843`.
- Q_TOT: UH 680 bacias (marca 0), MERIT 53 (marca 1), LSTM 178 + lacunas (marca 2). **Q_MARCA muda de significado** em relação ao vo_06 (lá: 0 obs, 1 interp, 2 LSTM); entra na NN do vo_07, que será treinada do zero.
- Dias-bacia desde 1980-12-31: UH 9.935.480; MERIT 766.670; LSTM 3.606.016. LSTM negativa → 0: 385.063.
- Partição LH/IH com as funções do vo_05 (importadas): rápido+base−total máx 7,6e-06 mm/dia; BFI LH mediana 0,489 (p10 0,290; p90 0,726); pontas IH → LH 19.551.
- NO3: 293.587 amostras; NaN por vazão 0: 1.263; por vazão ausente: 187; restam 292.137 (dias de vazão UH 200.041; MERIT 16.935; LSTM 75.161).
- Conferência independente: 14 forçantes originais, q_mm_dia do alvo e atributos idênticos ao pickle original; Q_TOT..NLOAD sem NaN desde 1980-12-31; Q_TOT = UH nos dias marca 0.
- SHA256 do pickle original no PC = `1240c2a1…6cdd968a`, **igual ao do servidor** registrado em `log_fase0b_dhbv_iwand.md` (lá constava "ainda não comparado").

## Validação pelo chat do projeto (2026-11-28)
O resumo `docs/dhspf_resumo_validacao_q_mhpi_20261128.md` foi validado pelo outro chat: "está tudo correto" (usuário).

## Treino qm no CENAPAD — scripts (2026-11-28)
- `scripts/qm_07_treino_hspf_qobs_mhpi_cenapad.pbs`: cópia do `vo_07_treino_hspf_qobs_cenapad.pbs` com só 2 mudanças (diff conferido): PKL padrão = `modelo/saidas/n_vazao_mhpi/qm_06_pickle/iwand_nitrogen_qm.pkl`; saída `modelo/saidas/n_vazao_mhpi/qm_07_<EXP>`. Config (`config_dhspf_qobs_iwand`), batch 400, nmul 4, vigia e verificações idênticos.
- `scripts/qm_08_teste_hspf_qobs_mhpi_cenapad.pbs`: cópia do `vo_08_teste_hspf_qobs_cenapad.pbs` com as mesmas 2 mudanças.
- Duração de referência: vo_07 job 1043690, épocas 5→100 em 354 min (~3,7 min/época) → 0→100 num único job de 24 h na `miggpu24h`.

Transferência (WinSCP, PC → `projetos/HSPF/`): `modelo/saidas/n_vazao_mhpi/qm_06_pickle/iwand_nitrogen_qm.pkl` (1.347.270.907 B) e os dois `.pbs` em `scripts/`.

Submissão (lovelace):
```bash
cd "$HOME/projetos/HSPF"
sha256sum modelo/saidas/n_vazao_mhpi/qm_06_pickle/iwand_nitrogen_qm.pkl   # esperado a0e2b830…cf5fb843
qsub -q miggpu24h -N qm07_M3 -l walltime=24:00:00 -j oe -v INICIO=0,FIM=100 \
     -o "$HOME/projetos/HSPF/docs/logs/qm_07_treino_M3_ep001_100.log" \
     "$HOME/projetos/HSPF/scripts/qm_07_treino_hspf_qobs_mhpi_cenapad.pbs"
```
**Alteração (usuário, 2026-11-28): treino na fila `umagpu`** (GPU inteira, 16 CPUs, até 168 h; 2 jobs rodando por usuário — o B_ham ocupa um), por prioridade. O script não muda (só exige CUDA; threads seguem NCPUS da fila):
```bash
qsub -q umagpu -N qm07_M3 -l walltime=24:00:00 -j oe -v INICIO=0,FIM=100 \
     -o "$HOME/projetos/HSPF/docs/logs/qm_07_treino_M3_ep001_100.log" \
     "$HOME/projetos/HSPF/scripts/qm_07_treino_hspf_qobs_mhpi_cenapad.pbs"
```
**Submetido (2026-11-28): job `1044514.ada`** (umagpu, walltime 24 h, épocas 0→100). SHA256 do pickle no servidor = `a0e2b830…cf5fb843`, **igual ao do PC**.

Depois do treino:
```bash
qsub -q testegpu -N qm08_teste -l walltime=00:30:00 -j oe -v EXP=M3,EPOCA=100 \
     -o "$HOME/projetos/HSPF/docs/logs/qm_08_teste_M3_ep100.log" \
     "$HOME/projetos/HSPF/scripts/qm_08_teste_hspf_qobs_mhpi_cenapad.pbs"
```
Em seguida: comparação de NO3 qm × vo_07 nas 733 bacias com MHPI (script a escrever no PC).

## Treino e teste qm (2026-11-29)
- Treino job `1044514.ada` (umagpu): `TREINO_CONCLUIDO: épocas 1–100`, `CODIGO_FINAL=0`, 378,9 min (~3,8 min/época). As linhas "VIGIA" do log são o texto do script, não disparo.
- Teste na `testegpu` recusado (`would exceed queue generic's per-user limit`). **Por decisão do usuário, o teste rodou no PC desta vez** (env `dmgb_cuda`: torch 2.14.1+cu130, dmg 1.3.1.dev0, hydrodl2 1.4.0; RTX 5050), mesmos argumentos do `qm_08` (config_dhspf_qobs_iwand, test_epoch=100, nmul 4, pickle qm). Saída `modelo/saidas/n_vazao_mhpi/qm_07_M3/teste_ep100_pc_20261129T005559/` (cópias do checkpoint; originais intactos). dMG 1,73 min, RC 0. SHA256 do `hspfqobs_ep100.pt` no PC: `70e6d1a9…df761685` (não comparado com o servidor).
- Ressalva: GPU diferente do servidor → diferenças só de ponto flutuante esperadas (inferência).

Verificação de NO3 (mesma do `vo_08`/`qm_08`: pares sim×obs 2008–2017; NSE por bacia com ≥ 20 amostras), qm × vo_07 (job 1044484):

| Conjunto | Modelo | pares | RMSE (mg/L) | Pearson | NSE bacia med | p25 | NSE>0 |
|---|---|---|---|---|---|---|---|
| 911 | qm | 105.483 | 1,971 | 0,744 | −0,184 | −0,768 | 21% |
| 911 | vo_07 | 105.174 | 1,864 | 0,753 | −0,166 | −0,731 | 24% |
| 733 MHPI | qm | 86.496 | 1,964 | 0,761 | −0,165 | −0,686 | 23% |
| 733 MHPI | vo_07 | 86.113 | 1,898 | 0,760 | −0,140 | −0,657 | 25% |
| 178 LSTM | qm | 18.987 | 2,000 | 0,641 | −0,244 | −1,307 | 12% |
| 178 LSTM | vo_07 | 19.061 | 1,705 | 0,696 | −0,295 | −1,210 | 16% |

Leitura preliminar: nas 733 bacias com MHPI, qm ≈ vo_07 (Pearson igual; NSE mediano −0,165 × −0,140). Os conjuntos de pares diferem um pouco (NO3 mascarado onde Q_TOT = 0 difere entre os pickles) — a comparação definitiva deve usar os mesmos dias e diferenças por bacia (script a escrever).

## Comparação definitiva de NO3 qm × vo_07 (2026-11-29)
Script `scripts/qm_09_comparar_no3.py`; saída `modelo/saidas/n_vazao_mhpi/qm_09_comparacao_no3/`. Mesmos pares (dia, bacia) nos dois modelos: 105.016; NSE por bacia com ≥ 20 pares; Δ = qm − vo_07; IC 95% bootstrap (2.000) da mediana de ΔNSE; Wilcoxon pareado.

| Grupo | n | NSE med qm | NSE med vo_07 | ΔNSE med [IC95] | qm melhor | Wilcoxon p |
|---|---|---|---|---|---|---|
| 911 | 871 | −0,184 | −0,166 | −0,007 [−0,024; +0,005] | 48% | 0,29 |
| **733 MHPI** | 705 | −0,164 | −0,140 | **−0,006 [−0,024; +0,004]** | 48% | 0,13 |
| UH (680) | 655 | −0,178 | −0,144 | −0,011 [−0,034; +0,002] | 47% | 0,049 |
| MERIT (53, > 10.000 km²) | 50 | −0,074 | −0,130 | +0,042 [−0,001; +0,087] | 62% | 0,022 |
| 178 só LSTM | 166 | −0,245 | −0,299 | −0,013 [−0,045; +0,055] | 49% | 0,48 |
| 733, área 100–1.000 km² | 220 | −0,280 | −0,168 | −0,037 [−0,082; −0,007] | 41% | 0,026 |

- Pares agrupados, 733 MHPI: RMSE 1,903 (qm) × 1,898 (vo_07); Pearson 0,762 × 0,760; viés +0,092 × +0,038 mg/L. Em dias de vazão MERIT: qm RMSE 1,059 × 1,084 e Pearson 0,786 × 0,770.
- Sem ligação entre ΔNSE_NO3 e a qualidade da vazão MHPI: Spearman −0,03 (NSE da vazão) e −0,03 (NSE vazão MHPI − LSTM), n = 687.

Leitura (inferência): nas 733 bacias, trocar a vazão observada pela δHBV2.0 **não muda o desempenho de NO3 de forma detectável** (IC de ΔNSE inclui 0). Sinais em subgrupos — piora leve na UH (p 0,049) e nas bacias de 100–1.000 km², ganho nas 53 MERIT grandes — são de magnitude pequena e vêm de vários testes sem correção para comparações múltiplas. A ausência de relação com a qualidade da vazão sugere que o desempenho de NO3 do HspfQobs M3 depende pouco do erro da vazão de entrada (a verificar). Ressalva: teste qm rodou no PC (vo_07 no servidor).

## Decisão: adotar NseBatchLoss no qm (usuário, 2026-11-29)
- **Configuração escolhida: A2_nse**, o config já existente da frente vo `config_dhspf_qobs_iwand_a2_nse.yaml` (A2: IOQC/AOQC dinâmicos + `NseBatchLoss` eps 0,1), **sem mudança**, só com o pickle qm. Pareado com o `vo_07_A2_nse` da outra frente.
- `NseBatchLoss` (dMG, `src/dmg/models/criterion/nse_batch_loss.py`, SHA256 `014abd6a…852c69c`): erro² de cada bacia ÷ (desvio padrão do NO3 da bacia no treino + 0,1)²; máscara de NaN. Config SHA256 no PC `e17b1ee7…edad4429`.
- PBS: `qm_07`/`qm_08` sem mudança (aceitam `EXP` e `CONFIG`). O `vo_07`/`vo_08` ganhou a opção `FOLD` depois da cópia; não portada (o qm usa o protocolo temporal). Duração esperada: A2 ~3,7 min/época (vo_07_A2c: ~18,5 min a cada 5 épocas) → ~6,2 h.

```bash
sha256sum "$HOME/projetos/HSPF/modelo/generic_deltamodel-master/conf/config_dhspf_qobs_iwand_a2_nse.yaml"   # esperado e17b1ee7…edad4429
qsub -q umagpu -N qm07_A2nse -l walltime=24:00:00 -j oe \
     -v EXP=A2_nse,CONFIG=config_dhspf_qobs_iwand_a2_nse,INICIO=0,FIM=100 \
     -o "$HOME/projetos/HSPF/docs/logs/qm_07_treino_A2_nse_ep001_100.log" \
     "$HOME/projetos/HSPF/scripts/qm_07_treino_hspf_qobs_mhpi_cenapad.pbs"
qsub -q testegpu -N qm08_A2nse -l walltime=00:30:00 -j oe \
     -v EXP=A2_nse,CONFIG=config_dhspf_qobs_iwand_a2_nse,EPOCA=100 \
     -o "$HOME/projetos/HSPF/docs/logs/qm_08_teste_A2_nse_ep100.log" \
     "$HOME/projetos/HSPF/scripts/qm_08_teste_hspf_qobs_mhpi_cenapad.pbs"
```
Saída: `modelo/saidas/n_vazao_mhpi/qm_07_A2_nse/`. Comparação com `vo_07_A2_nse` depende desse treino existir na frente vo (não estava no PC em 2026-11-29).

**Alteração (usuário, 2026-11-29): treino e teste A2_nse na `testegpu`** (não na umagpu). Como a testegpu limita 30 min/job e 2 jobs na fila por usuário, criado `scripts/qm_11_cadeia_testegpu.sh` (cópia do `vo_11_cadeia_testegpu.sh` da frente vo): 20 blocos de 5 épocas (~18,5 min cada) encadeados por `afterok` com retomada por checkpoint, e ao fim o teste `qm_08` na testegpu; nomes de job com prefixo `q` para não se misturarem aos da frente vo; sem FOLD.
```bash
cd ~/projetos/HSPF
nohup env EXP=A2_nse CONFIG=config_dhspf_qobs_iwand_a2_nse INICIO=0 FIM=100 \
      bash scripts/qm_11_cadeia_testegpu.sh > docs/logs/qm_11_cadeia_A2_nse.log 2>&1 &
```

## Resultado qm A2_nse × vo A2_nse (2026-11-30)
- Cadeia na testegpu concluída (usuário: "terminou"). Pasta `modelo/saidas/n_vazao_mhpi/qm_07_A2_nse/` no PC: `experimento.txt` = BATCH 400, NMUL 4, `config_dhspf_qobs_iwand_a2_nse`, pickle qm; `training_log.csv` termina na época 100; teste `teste_ep100_1045327.ada` (rodado no servidor). Logs `qm_11_cadeia_A2_nse.log` e `qm_08_teste_A2_nse_ep100.log` **não foram trazidos** ao PC.
- Par vo: `modelo/saidas/n_vazao_obs/vo_07_A2_nse/teste_ep100_1045055.ada` (mesmo config, pickle vo, FOLD=nenhum).
- `qm_09_comparar_no3.py` parametrizado por ambiente (`EXP`, `TESTE_VO`; padrão = par M3); saída `modelo/saidas/n_vazao_mhpi/qm_09_comparacao_no3_A2_nse/`. Rodado com `conda run -n dhspf-dados`.

| A2_nse, mesmos pares (105.016) | n | NSE med qm | NSE med vo | ΔNSE med [IC95] | qm melhor | Wilcoxon p |
|---|---|---|---|---|---|---|
| 911 | 871 | +0,047 | +0,094 | −0,018 [−0,038; −0,004] | 46% | 0,098 |
| **733 MHPI** | 705 | +0,086 | +0,128 | **−0,031 [−0,053; −0,010]** | 44% | 0,009 |
| UH (680) | 655 | +0,073 | +0,133 | −0,040 [−0,058; −0,014] | 43% | 0,003 |
| MERIT (53) | 50 | +0,239 | +0,079 | +0,045 [−0,018; +0,127] | 60% | 0,11 |
| 178 só LSTM | 166 | −0,073 | −0,100 | +0,019 [−0,018; +0,040] | 53% | 0,16 |

- Pares agrupados, 733 MHPI: RMSE 1,538 (qm) × 1,544 (vo); Pearson 0,855 × 0,858; viés −0,019 × +0,005 mg/L. Dias de vazão MERIT: qm RMSE 0,797 × 0,863.
- Sem ligação com a qualidade da vazão MHPI (Spearman +0,03 e +0,01).
- **A2_nse × M3 (mesma métrica, 733 MHPI):** NSE mediano por bacia qm −0,164 → +0,086; vo −0,140 → +0,128; Pearson agrupado qm 0,762 → 0,855; RMSE 1,903 → 1,538 mg/L.

Leitura (inferência): o salto de desempenho vem da mudança A2 + NseBatchLoss e aparece com as duas vazões. Com A2_nse, a vazão MHPI passa a custar **uma perda pequena e significativa no NSE por bacia** (−0,03 nas 733; concentrada na UH), enquanto as métricas agrupadas (RMSE, Pearson) ficam praticamente iguais. Nas 53 bacias MERIT grandes o qm segue melhor (não significativo). Não é possível separar aqui o efeito de A2 do efeito da perda (as duas mudaram juntas).

## NSE da CARGA de NO3, par A2_nse (2026-11-30)
Script `scripts/qm_12_nse_carga_no3.py` (funções do qm_09 importadas); saída `modelo/saidas/n_vazao_mhpi/qm_12_carga_A2_nse/`. Carga simulada = NO3 simulado × vazão de entrada do modelo (`sim/streamflow`) × 0,01 kg/ha/dia (= `no3_load`; razão conferida 0,9992 nos dois testes; `streamflow` do qm = Q_TOT do pickle qm). Carga observada = NO3 medido × vazão MEDIDA (marca 0 da vo_03) × 0,01. Pares comuns: 97.625 (7.391 perdidos por falta de vazão medida).

| Carga, A2_nse | n | NSE med qm | NSE med vo | ΔNSE med [IC95] | qm melhor | PBIAS med qm / vo |
|---|---|---|---|---|---|---|
| 733 MHPI | 682 | +0,477 | +0,691 | −0,162 [−0,186; −0,143] | 22% | +2,8% / −7,1% |
| UH (680) | 635 | +0,479 | +0,689 | −0,157 [−0,184; −0,136] | 22% | +3,1% / −7,1% |
| MERIT (53) | 47 | +0,424 | +0,739 | −0,223 [−0,380; −0,157] | 17% | −7,2% / −7,6% |
| 178 só LSTM | 139 | +0,317 | +0,521 | −0,214 [−0,282; −0,173] | 19% | −12,3% / −7,7% |

Pares agrupados, 733: RMSE 0,040 × 0,033 kg/ha/d; Pearson 0,842 × 0,909.
**Ressalva importante:** a comparação favorece o vo por construção — nos dias de vazão medida, a vazão de entrada do vo é a mesma vazão medida usada na carga "observada" (o erro do vo é só o da concentração); no qm entra também o erro da vazão MHPI. A perda de −0,16 no NSE da carga mede, na prática, o custo de **não conhecer a vazão** ao estimar carga.
Mapa: `qm_10_mapa_nse_no3.py` com `METRICA=carga` → `docs/figuras/qm_10_mapa_nse_no3_carga_A2_nse.png`/`.svg`.

## Figura-resumo concentração × carga, par A2_nse (2026-12-01)
Script `scripts/qm_13_figura_conc_carga.py` → `docs/figuras/qm_13_figura_conc_carga_A2_nse.png`/`.svg`: grade 2 × 3 (linhas: concentração [qm_09] e carga diária [qm_12]; colunas: qm, vo_07, ΔNSE), mesmos pares, mesma paleta do qm_10; uma barra de cores por coluna.

## Mapa do NSE de NO3, par A2_nse (2026-11-30)
`qm_10_mapa_nse_no3.py` parametrizado por `EXP` (padrão M3; figura original intacta) → `docs/figuras/qm_10_mapa_nse_no3_A2_nse.png` e `.svg`. NSE > 0 em 55% (qm) e 57% (vo) das 871 bacias (no M3: 21% e 24%). Persistem em vermelho, nos dois modelos, Meio-Atlântico (PA/MD/VA), Carolinas e sul da Flórida.

## Mapa do NSE de NO3 (2026-11-29)
- Download autorizado pelo usuário: `dados/00_brutos/census/cb_2018_us_state_20m.zip` (191.218 B, US Census Bureau, domínio público), SHA256 `95902e4c…d49e348`, registro em `registro_download.txt`. Uso: só contorno dos estados.
- Script `scripts/qm_10_mapa_nse_no3.py` → `docs/figuras/qm_10_mapa_nse_no3.png` e `.svg`: 3 painéis (NSE qm, NSE vo_07, ΔNSE), mesmos pares do qm_09, 871 bacias com ≥ 20 pares; círculo = 733 MHPI, triângulo = 178 só LSTM; paleta divergente azul ↔ vermelho com cinza no zero; NSE recortado em [−1, 1], ΔNSE em [−0,5; 0,5].
- Execução: o numpy do `dhspf-dados` não carrega a DLL do BLAS fora de um ambiente ativado (código 0xc06d007f, inclusive em operações do matplotlib); rodado com `conda run -n dhspf-dados`. No Anaconda Prompt com `conda activate` isso não ocorre.
