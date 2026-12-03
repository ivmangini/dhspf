# dHSPF — log do pipeline de dados

Escopo: preparo dos dados (brutos → arquivos de entrada do dMG + dHSPF). Não inclui modelo físico nem treino.
Raiz local: `C:\Users\Ivan\Desktop\HSPF` (Windows). Scripts rodam no computador do usuário.

## Estrutura de pastas (aprovada em 2026-11-06, Opção B)
```
HSPF\
  dados\00_brutos\iwand\        zips originais do Zenodo + GitHub, README, Fig2, IWAND-Nitrogen-CSV\ extraído
  dados\00_brutos\nwis\         downloads de vazão (E1), sem edição
  dados\01_intermediarios\      e0_inventario\, e1_vazao\ ... e6_selecao\
  dados\02_modelo\iwand_nitrogen\
  scripts\                      config.py + e<etapa>_<nº>_<nome>.py
  docs\logs\                    log .txt de cada execução
  ambiente\                     environment.yml
```
Decisões: IWAND movido para `00_brutos\iwand` (Opção B). Pastas extraídas antigas apagadas pelo usuário e reextraídas por script. NETCDF (43,3 GB) mantido compactado: nenhuma etapa E1–E8 usa as grades de 250 m. `visualisar\` (análises do usuário) movido para fora de HSPF pelo usuário; não é usado pelo pipeline.

## E0 — Inventário e ambiente (CONCLUÍDA em 2026-11-06)

### Scripts
- `config.py`: todos os caminhos.
- `e0_00_extrair_iwand.py`: MD5, teste CRC, checagem de disco, extração sem sobrescrever, contagem.
- `e0_01_inventario.py`: consistência de IDs entre fontes e checagens de clima, N, nitrato e atributos (somente leitura).

### Resultados (2026-11-06, Python 3.14.6, pandas 3.0.3, ambiente base)
Extração (`e0_00`): IWAND-Nitrogen-CSV.zip, 1,17 GB, MD5 `e1a7ddafee9062834a118284653472a0` (**comparar com o Zenodo: pendente**). 3.759 arquivos, 2,92 GB, CRC OK. attributes 2; climate_forcings 1.877; in_situ_data 2; nitrogen_forcings 1.877; watershed_boundary 1.

Inventário (`e0_01`):
- Os mesmos 1.877 Gauge-ID em resumo, nitrato, atributos, clima, N e gpkg (camada `Watershed_Boundary`, colunas fid, geom, Gauge-ID).
- Clima: 1.877 arquivos, todos com as 12 colunas esperadas e 16.071 dias (1980-01-01 a 2023-12-31). Zero dias faltando, zero datas repetidas, zero NaN.
- N: 1.877 arquivos, 44 anos (1980–2023, datados em 1º de janeiro), zero NaN; **13 arquivos com algum valor negativo** (variável não identificada; checar na E3).
- Nitrato: 574.767 registros, 1.877 postos, de 1980-01-02 a 2023-08-07. Zero duplicatas (posto, data), zero NaN, **21 negativos, 22 zeros**. p1 = 0,0025, p50 = 0,21, p99 = 6,64, **máx = 216,96 mg-N/L**. Registros por posto = coluna Records em todos.
- Atributos: 1.877 × 94, sem ID duplicado. Só `Name` tem faltantes (209).
- COMID compartilhado: 272 postos (14,5%) em 127 COMIDs.
- `Group` = método de delimitação da bacia, 5 grupos (planilha de descrição): I=188, II=45, III=249, IV=303, V=1.092. Detalhe dos métodos: ler no artigo.
- Agências: 49; USGS = 381.
- Área: `WSHDBDSqKM` (bacia) de 0,479 a 2.965.241 km², mediana 716,3; `AreaSqKM` é a área incremental do trecho, não a da bacia. **Usar WSHDBDSqKM na conversão para mm/dia.**

Saídas: `dados\01_intermediarios\e0_inventario\inventario_postos.csv` (1.877 linhas), `clima_faltantes_por_variavel.csv`, logs em `docs\logs\`.

### Ambiente
- `dhspf-dados` (criado a partir de `ambiente\environment.yml`, conda-forge + pip): Python 3.12.16, numpy 2.5.4, pandas 3.1.1, pyarrow 26.0.1, scipy 1.18.1, xarray 2026.9.0, netCDF4 1.7.4, geopandas 1.2.0, shapely 2.2.0, pyogrio 0.13.0, matplotlib 3.11.2, dataretrieval 1.4.0 (`waterdata` importa: OK). Sem torch. **Todos os scripts E1–E8 rodam neste ambiente.**
- `dmgb_cuda` (ambiente do modelo): Python 3.12.15, numpy 2.5.4, pandas 3.1.0, torch 2.14.1+cu130, GPU RTX 5050 Laptop (CUDA 13.0). **dmg, hydrodl2, hydra e omegaconf NÃO estão instalados** (afeta a Fase 0 do modelo, não o pipeline). O usuário relata desempenho na GPU pior que na CPU; a comparação fica para o chat do modelo.
- Mesmo numpy (2.5.4) nos dois ambientes → pickle compatível (inferência; testar na E8).
- Script de verificação: `e0_02_verificar_ambiente.py`.
- base: Python 3.14.6 (não usado no pipeline, exceto e0_00 e e0_01, que rodaram nele).

### Achados no código do dMG relevantes para a E7 (verificados em `hydro_loader.py` e `data.py`)
1. Pickle = `(forcings, target, attributes)`, com forcings/target em [bacia, tempo, var] e attributes em [bacia, var]. Calendário diário contínuo a partir de `all_time[0]`.
2. `supported_data` é uma lista fixa → precisa de loader próprio para o IWAND.
3. `flow_conversion` só converte alvos chamados flow_sim/streamflow/runoff, usando a área de `nn_attributes`; o nitrato passa sem conversão.
4. `_calc_norm_stats` (linha 612) usa sempre o fator de ft³/s para a vazão, seja qual for o `target_unit`.
5. `split_dataset_by_basin` faz `int(basin)`: os Gauge-ID alfanuméricos quebram → criar índice numérico de bacia + tabela índice↔Gauge-ID.

### Pendências da E0
- Comparar o MD5 com o Zenodo (opcional; não bloqueia).

## E1 — Vazão (CONCLUÍDA em 2026-11-07; e1_08 rodado no computador do usuário, resultado idêntico)

### Significado da coluna Group (Chang et al. 2026, seção "Watershed boundaries") — verificado
Método usado pelos autores para obter o limite da bacia: I = nome igual a uma estação do GAGES-II (188); II = nome igual no WaterTrends (45); III = mesmo COMID de uma estação do GAGES-II (249); IV = mesmo COMID no WaterTrends (303); V = algoritmo automático sobre a NHDPlus V2 (1.092). GAGES-II = cadastro geoespacial de >9.000 estações de vazão do USGS (Falcone 2011).

### E1a — vazão no próprio posto USGS- (2026-11-06)
Script `e1_01_postos_usgs_vazao.py` (dataretrieval 1.4.0, `waterdata.get_time_series_metadata`, parâmetro 00060; só metadados, sem baixar séries; sem chave de API, 8 requisições).
- Teste com 3 postos: a API aceita o Gauge-ID do WQP (`USGS-…`) sem conversão; média diária = statistic_id 00003, `Daily`, `Mean`, ft³/s. Há casos de série diária cadastrada sem begin/end (tratada como "sem vazão").
- Resposta crua: `dados\00_brutos\nwis\metadados_series_00060_20261106.csv` (847 séries; 289 dos 381 postos têm alguma série 00060).
- **270 de 381 têm vazão média diária no mesmo posto**; 111 não têm (92 sem nenhuma série 00060; 7 só com vazão instantânea; 2 com série diária sem período; 1 série com `primary` vazio, USGS-01315170).
- Por grupo: com vazão I=187, II=21, IV=3, V=59; sem vazão I=1, II=24, III=3, V=83. **Quase todo o Grupo I (187/188) é estação de vazão do USGS; o Grupo III quase não tem prefixo USGS- (3 postos)** → os postos do Grupo III são não-USGS no mesmo COMID de uma estação do GAGES-II: candidatos principais da E1b.
- Período: 221 dos 270 continuam ativos (fim ≥ 2023). Anos de vazão em 1980–2023: mediana 34,3.
- Amostras de nitrato dentro do período de vazão (teto: o período não mostra lacunas internas): mediana 288. Postos que sobram: ≥50 amostras 253; ≥100 253; ≥150 250; ≥200 239; ≥50% das amostras cobertas 246; ≥90% 226; 100% 182.
- 17 postos têm < 50 amostras com vazão (períodos de vazão e de amostragem quase não se sobrepõem; 10 deles com 0).
- Referência: todos os postos do IWAND têm ≥ 200 registros de nitrato (mín. 200 no resumo).
- Tabela: `dados\01_intermediarios\e1_vazao\e1_01_usgs_mesmo_posto.csv`.
- Decisão (2026-11-07): ≥ 50 amostras agora → 253 postos; corte final na E6.

### E1b passo 1 — catálogo de estações de vazão do USGS (2026-11-06)
Script `e1_02_catalogo_vazao_usgs.py`: `get_time_series_metadata` (00060/00003, `state_name`) por estado (48 + DC) e `get_monitoring_locations` em lotes de 100.
- 24.523 séries diárias; **24.373 estações**; 145 com mais de uma série; 745 sem período.
- Com período: 23.628; **com algum ano em 1980–2023: 16.977**; com coordenadas: 24.373; com área: 21.304.
- Tipos de local: ST 23.092, ST-CA 543, ST-DCH 231, SP 141, ST-TS 72 (rio sob maré), outros < 70 cada.
- `drainage_area` em mi² (conferido: USGS-01111500 = 91,2 mi² = 236,2 km² vs. IWAND 237,2 km²) → convertida para km².
- Limite da API: sem chave, HTTP 429 no lote 92/244 (~140 requisições em < 1 h). Com chave gratuita (variável `API_USGS_PAT`, guardada no ambiente conda, fora dos scripts): 1.000 requisições/h, confirmado na saída. O script retoma do ponto onde parou.
- `state_name` em `get_time_series_metadata` será removido em/após 2027-06-01 (aviso do dataretrieval 1.4.0).
- Saídas: brutos em `00_brutos\nwis\catalogo_por_estado\` e `estacoes_por_lote\`; `e1_02_catalogo_estacoes_vazao.csv`.

### E1b passo 2 — candidatos de pareamento (2026-11-06)
Script `e1_03_pareamento_candidatos.py` (só cálculo local). Postos-alvo = 1.607 sem vazão no próprio local (I=1, II=24, III=249, IV=300, V=1.033). Estações utilizáveis (período em 1980–2023, área e coordenadas): 14.718. Pares até 50 km: 45.682 (1.591 postos com alguma estação no raio).
Métricas: distância em linha reta; erro relativo de área |A_USGS − WSHDBDSqKM| / WSHDBDSqKM; amostras de nitrato dentro do período da série.

Postos-alvo pareados (≥ 50 amostras no período):

| dist. máx. | ±5% | ±10% | ±20% | ±30% |
|---|---|---|---|---|
| 1 km | 436 | 464 | 492 | 499 |
| 5 km | 549 | 600 | 660 | 683 |
| 10 km | 631 | 713 | 810 | 850 |
| 25 km | 714 | 851 | 1.002 | 1.057 |
| 50 km | 833 | 1.023 | 1.194 | 1.268 |

Com ≥ 200 amostras: 1 km 389–434; 5 km 483–586; 10 km 560–736; 25 km 630–948; 50 km 742–1.175 (de ±5% a ±30%).

Cenário de referência (10 km, ±10%, ≥ 50): 713 postos (II 17, III 211, IV 268, V 217); estações ST 704, ST-TS 7, ST-CA 1, ST-DCH 1; 621 estações, 75 delas servem a mais de um posto (167 postos); distância mediana 0,15 km; erro de área mediano 0,7%.
- Saídas: `e1_03_pares_candidatos.csv`, `e1_03_tabela_criterios.csv`.

### Decisões do usuário (2026-11-07) — E1a e E1b
- **Regra de pareamento (opção B):** estação a ≤ 10 km, erro de área ≤ ±10%, ≥ 50 amostras de nitrato no período da série (corte definitivo de amostras fica para a E6).
- **Pares a ≤ 1 km:** aceitos direto. **Pares de 1 a 10 km:** conferidos pela rede de rios (NLDI).
- **Estações em rio sob maré (ST-TS): excluídas.**
- **Ordem das candidatas:** primeiro as a ≤ 1 km, depois as de 1–10 km; dentro de cada grupo, menor erro de área.
- E1a: mesmo mínimo de 50 amostras aplicado aos postos com vazão própria (opção B da E1a; proposta do assistente, coerente com a regra acima).

### E1b passo 3 — seleção e conferência pela rede (2026-11-07)
Script `e1_04_selecionar_pares.py` (dataretrieval 1.4.0, `nldi.get_features`). Conferência: a partir do COMID do posto (IWAND), navegação rio acima com afluentes (UT) e rio abaixo pelo curso principal (DM), 30 km, `data_source="nwissite"`; se a estação não aparece, compara o COMID da própria estação com o do posto.
- Teste com 4 postos: navegação funciona a partir do COMID do IWAND; coluna `identifier` no formato `USGS-…`; coluna `comid` na consulta da estação. No teste, a navegação não listou uma estação a 10 m do posto → motivou a checagem do mesmo COMID e a prioridade às estações a ≤ 1 km.
- Incidentes: falha passageira do NLDI ("unexpected shape", resolvida nas tentativas); resposta sem estações gravava CSV vazio e quebrava a releitura → corrigido; cache em `00_brutos\nldi\` reaproveitado.
- **Resultado:** E1a 253 postos (de 270) com ≥ 50 amostras. Candidatos pela regra: 709 postos (788 pares); melhor candidata a ≤ 1 km: 461; a 1–10 km: 248.
- Conferência (pares avaliados): aceitos direto 461; confirmados rio acima 183; confirmados rio abaixo 54; mesmo trecho 0; NÃO encontrados 12; erros 0.
- **Postos pareados: 698**; perderam todas as candidatas: 11. Por grupo: II 17, III 209, IV 266, V 206.
- Estações usadas nos pares: 612; 69 servem a mais de um posto (155 postos) → ligado ao COMID compartilhado (E4).
- **Lista final para a E1c: 951 postos de nitrato com vazão (253 no próprio posto + 698 pareados); 822 séries de vazão distintas a baixar.**
- Saídas: `e1_04_conferencia_rede.csv`, `e1_04_lista_vazao.csv`.

### E1c passo 1 — download das séries diárias (2026-11-07)
Script `e1_05_baixar_vazao.py` (`waterdata.get_daily`, 00060/00003, 1980-01-01/2023-12-31, uma requisição por estação). Formato verificado: time_series_id, time, value (ft^3/s), approval_status, qualifier (lista, ex. `['EQUIP', 'ESTIMATED']`).
- 822 estações: 821 com dados; 1 sem dados no período (USGS-10172600). Unidade única ft^3/s. Dias por estação: mín 320, mediana 15.705, máx 16.071.
- Duas séries no mesmo período: USGS-03333700 e USGS-04084445.
- Brutos: `00_brutos\nwis\vazao_diaria\<estação>.csv`; resumo `e1_05_resumo_download.csv`.

### E1c passo 2 — diagnóstico (2026-11-07)
Script `e1_06_diagnostico_vazao.py` (só leitura).
- 10.142.329 registros diários. Vazio 54 dias; zero 48.524 (0,48%; 114 estações); negativo 3.733 (0,037%; 17 estações, ex. USGS-02231289 682, USGS-02167705 655, USGS-02301719 582, USGS-04095380 579 dias — Flórida e Grandes Lagos); provisório 390.
- Qualificadores (dias): ESTIMATED 774.628 (7,64%); REVISED 51.916; ICE 16.429; FORCEINTERPOLATION 4.238; EQUIP 2.599; UNAVAIL 1.811; BACKWATER 1.394; LESSTHAN 1.154; RATINGDEV 803; demais < 150 cada (28 códigos no total).
- Lacunas: 351 estações com o calendário completo; 252 com alguma lacuna interna; 167 com lacuna > 30 dias; 128 com lacuna > 365 dias.
- **Amostras de nitrato com vazão no mesmo dia** (951 postos): sem remover nada, ≥ 50 = 932, ≥ 200 = 784 (mediana 256); removendo ICE = 782; removendo ICE+EQUIP+UNAVAIL+BACKWATER = 781 (≥ 50: 931); removendo ESTIMATED = 685; removendo tudo = 682 (≥ 50: 922).

### Decisões do usuário (2026-11-07) — limpeza e conversão da vazão
- **Qualificadores:** dias com ICE, EQUIP, UNAVAIL ou BACKWATER → NaN. ESTIMATED mantido, com máscara (`estimado` = 1) para teste de sensibilidade na modelagem.
- **Negativos:** dias negativos → NaN; estações mantidas; postos com > 1% de dias negativos marcados para revisão na E6.
- **Área:** razão de áreas. Lâmina (mm/dia) = Q_estação (ft³/s) × 2,446576 / A_estação (km², USGS); vazão no posto (ft³/s) = Q_estação × WSHDBDSqKM / A_estação. Compatível com a conversão do dMG, que usa a área de `nn_attributes`.
- Padrões propostos pelo assistente e aceitos implicitamente: não preencher lacunas (NaN no alvo); em estação com duas séries, usar a `Primary` do catálogo, senão a de mais dias.
- Script: `e1_07_limpar_converter_vazao.py` (testado com caso montado e rodado em 2026-11-07).

### E1c passo 3 — limpeza e conversão (2026-11-07)
- Tabela longa: 15.283.521 linhas (951 postos × 16.071 dias). Dias com vazão 11.706.986; sem registro 3.549.385; negativos → NaN 3.772; qualificador removido 23.324; valor vazio 54. Dias com vazão marcados ESTIMATED: 858.974.
- Lâmina nos dias com vazão: p1 0,001; mediana 0,455; p99 8,12; máx 245,9 mm/dia.
- Séries duplas: USGS-03333700 e USGS-04084445 resolvidas pela série com mais dias (a marcação `Primary` não distinguiu as duas).
- 5 postos com vazão própria sem área no USGS → área do IWAND usada (USGS-02273230, USGS-0414826503, USGS-11274538, USGS-11447650, USGS-12505450).
- 2 postos sem nenhum dia com vazão: UTAHDWQ_WQX-4990880 e UTAHDWQ_WQX-4991820 (estação USGS-10172600 sem dados em 1980–2023).
- 9 postos marcados para revisão por vazão negativa (> 1% dos dias), ex. 21FLGW_WQX-3537 (USGS-02231289, 682 dias negativos, só 23 amostras com vazão).
- **Achado:** nos 253 postos com vazão própria a área nunca tinha sido conferida. Diferença IWAND × USGS > 10% em 20 postos (até 57%; ex. USGS-07189100: IWAND 237,6 vs USGS 157,5 km²; USGS-11074000: 3.727 vs 5.848 km²). Nos pareados, máx. 10%.
- Saídas: `e1_07_vazao_diaria.parquet` (colunas Gauge-ID, data, q_mm_dia, q_posto_cfs, q_estacao_cfs, estimado, provisorio, motivo_nan: 0 com vazão, 1 sem registro, 2 negativo, 3 qualificador removido, 4 valor vazio); `e1_07_resumo_por_posto.csv`.

### Decisão do usuário (2026-11-07) — área nos postos com vazão própria
- Mesma regra do pareamento: excluir se |A_estação − A_IWAND| / A_IWAND > 10%. (Na pergunta, o assistente informou 22 postos, calculados com outra fórmula, |A_IWAND/A_estação − 1|; com a definição do pareamento são **20**.)
- Postos sem área no USGS (5): mantidos, com a marca `area_nao_conferida`.

### E1 — lista final (2026-11-07)
Script `e1_08_lista_final_vazao.py` (só cálculo local).
- Excluídos: área > 10% (vazão própria) 20; sem nenhum dia com vazão 2.
- **LISTA FINAL DA E1: 929 postos de nitrato com vazão (233 com vazão própria + 696 pareados), 801 estações.**
- Erro de área: mediana 0,55%, máx. 10,0%. Área não conferida: 5. Marcados por negativos: 9.
- Amostras de nitrato com vazão no mesmo dia: ≥ 50 → 912 postos (903 só com dias medidos); ≥ 100 → 863 (852); ≥ 200 → 762 (668).
- Saída: `e1_08_lista_final_vazao.csv` (todos os 951, com `incluir` e `motivo_exclusao`). A tabela de vazão não é alterada; as etapas seguintes filtram por esta lista.
- **Pendências para a E6:** corte definitivo de amostras (50 ou 200); 9 postos com vazão negativa; 5 com área não conferida; estações que servem a mais de um posto (ligado ao COMID compartilhado, E4).

### Por que 948 postos ficaram sem vazão (2026-11-08, cálculo sobre e1_03 e e1_07)
Estações próximas mas com área > 30% diferente 233; área compatível só a 25–50 km 189; área 10–20% diferente 162; área compatível só a 10–25 km 154; área 20–30% diferente 73; série não cobre as amostras 67; excluídos depois (área própria > 10% ou sem dias) 22; vazão própria com < 50 amostras 17; nenhuma estação a ≤ 50 km 16; rejeitados pela rede 11; só estação sob maré 4.
Opções apresentadas: (1) regra mais frouxa com conferência de rede; (2) transferência por razão de áreas no mesmo rio com diferenças maiores; (3) vazão simulada (NWM retrospectivo) só como referência; (4) usar os postos sem vazão apenas na perda de nitrato, com alvo de vazão todo NaN.
**Decisão do usuário (2026-11-09):** seguir para a E2; nenhuma regra afrouxada agora. A opção 4 fica registrada como questão de desenho para a E6 (não decidida).

## E2 — Clima (CONCLUÍDA em 2026-11-10)

### Entradas que o HSPF exige (manual do projeto, Time Series Catalog 4.7(1) e seção SNOW) — verificado
- EXTNL (PERLND/IMPLND, métrico): GATMP °C, PREC mm/ivl, DTMPG °C, WINMOV km/ivl, SOLRAD Ly/ivl, CLOUD décimos, PETINP mm/ivl.
- Seção SNOW, "always required": PREC, DTMPG, WINMOV, SOLRAD (+ AIRTMP se ATEMP inativo). **CLOUD não está na lista do SNOW.** No manual, a fração de céu claro (SKYCLR) é calculada internamente: 0,15 quando chove/neva; senão, +0,0004·DELT por intervalo até 1 (eq. 6, METEOR). Em passo diário (DELT = 1440 min) isso dá +0,576/dia (cálculo).
- METEOR: ponto de orvalho acima da temperatura do ar é igualado à temperatura do ar (o próprio HSPF faz esse corte).
- DTMPG entra só no SNOW: limiar chuva/neve SNOTMP = TSNOW + (AIRTMP − DEWTMP)(0,12 + 0,008·AIRTMP), limitado a ±1 °F de TSNOW (eq. 4), e na evaporação/condensação do pacote.
- Opção grau-dia (SNOPFG): **não aparece no manual do projeto**; existe no código do HSP2 (ver `dhspf_log_etapa1_pwater.md`; KMELT/TBASE ausentes do manual).
- Correção de um erro anterior do assistente: na resposta de 2026-11-09 a CLOUD foi tratada como necessária ao SNOW; pelo manual, não é.

### E2 passo 1 — diagnóstico (2026-11-10)
Script `e2_01_diagnostico_clima.py` (só leitura; 1.877 arquivos; 30.165.267 postos-dia).
- Unidades confirmadas pelos valores: APCP mm/dia (chuva anual por posto p1 370, mediana 1.102, p99 1.584 mm); TMP °C (−38,4 a 39,6); PRES Pa (65.484 a 104.828); DSWRF W/m² (média por posto 154–232); SPFH kg/kg (0 a 0,024); PEVAP mm/dia (anual p1 1.076, mediana 1.599, p99 2.444 mm). Nenhum valor fora das faixas plausíveis; nenhum negativo em APCP, DSWRF, SPFH.
- **SPFH gravada com 3 casas decimais em todos os 1.877 postos** (10 a 24 valores distintos por posto em 44 anos). SPFH = 0 em 43.479 dias (1.093 postos) → ponto de orvalho indefinido nesses dias.
- UR calculada > 100%: 687.388 dias (2,28%); > 105%: 379.599. Os mesmos dias têm ponto de orvalho > temperatura.
- Erro do arredondamento no ponto de orvalho (meio passo, ±0,0005 kg/kg, p = 98 kPa; cálculo): q = 0,002 → −8,8 °C (−12,4 a −5,9); q = 0,004 → 0,4 °C (−1,4 a 2,0); q = 0,012 → 16,5 °C (15,8 a 17,1). O erro é maior justamente no frio seco, onde o SNOW usa DTMPG.
- PEVAP negativo: 291.135 dias (0,97%) em 1.657 postos; mínimo −13,4 mm/dia.
- Vento (módulo da média diária das componentes): média por posto 2,33–4,98 m/s (p1–p99). Subestima a velocidade média real; tamanho do efeito não medido.
- Saídas: `01_intermediarios\e2_clima\e2_01_estatisticas_variaveis.csv`, `e2_01_resumo_por_posto.csv`.
- Pendente (verificação externa): se o NetCDF do IWAND guarda SPFH com precisão completa; definição exata do PEVAP do NLDAS-2.

### Decisões do usuário (2026-11-10) — "seguir o manual"
- **D1 (ponto de orvalho): C** — umidade horária do NLDAS-2 —, **depois de rodar B** (inspecionar o NetCDF do IWAND).
- **D3 (PET): B** — PEVAP sem alteração. Verificado no HSP2 (`PWATER.py`, linhas 280–300 e 540–624): PET = PETINP × PETADJ, e todas as retiradas de ET (base, interceptação, zona superior, água subterrânea, zona inferior) só ocorrem se `rempet > 0`. Logo, PETINP negativo dá ET real = 0 no dia, sem erro; só a saída diagnóstica PET fica negativa. Implicação para o dHSPF: tratar `rempet > 0` como no HSP2.
- **D4 (CLOUD): A** — não gerar CLOUD. Verificado no HSP2 (`SNOW.py`, linhas 41 e 288–289): `cloudfg = 'CLOUD' in ts`; sem CLOUD, vale a regra do manual (SKYCLR = 0,15 com precipitação, +0,0004·DELT sem precipitação).
- **D2 (vento): não respondida.**
- Achado no HSP2 (`SNOW.py`, linhas 261–268): DEWTMP = AIRTMP quando DTMPG > AIRTMP ou quando chove com AIRTMP > TSNOW; `snotmp = tsnow + min(1.0, dtsnow)` (só limite superior, com dtsnow ≥ 0).

### E2 passo 2 — inspeção do NetCDF (2026-11-10)
Script `e2_02_inspecionar_netcdf.py` (lê só o índice do zip).
- IWAND-Nitrogen-NETCDF.zip: 40,3 GB compactado, 44,9 GB descompactado, **1.877 arquivos `Nitrogen_<ID>.nc`** numa só pasta, maior 5.541 MB. **Nenhum arquivo de clima.** Nada extraído.
- Confirmado no artigo (Chang et al. 2026, Data Records): o NetCDF traz só as grades de N de 250 m (8 variáveis, 44 anos, EPSG:5070). Clima só existe no CSV.
- Também no artigo (Methods, Table 3): forçantes do NLDAS-2 baixadas do GES DISC, **horárias, 1/8°**; médias diárias para a maioria das variáveis (inclusive UGRD, VGRD e SPFH) e somas diárias para APCP e PEVAP; depois médias na bacia (zonal statistics); bacias menores que uma célula usam o valor no ponto. → O vento do CSV é a média diária das componentes (confirma a subestimação da velocidade). O arredondamento da SPFH não é descrito no artigo (inferência: ocorreu na gravação do CSV).
- **Conclusão para D1: a opção B não resolve; resta C (NLDAS-2 horário) ou outra fonte.**

### Decisão do usuário (2026-11-10) — revisão da D1 e da D2
- Pergunta do usuário: "o HSPF é horário?" Resposta verificada no manual: o HSPF aceita 19 passos, de 1 minuto a 1 dia (DELT = 1.440 min); não há versão diária separada. O horário só seria necessário para corrigir dois defeitos do CSV (SPFH arredondada; velocidade do vento da média das componentes), que afetam só a seção SNOW.
- **Decisão: opção A — usar o diário do IWAND e registrar as limitações.** Fica: **D1-A** (DTMPG da SPFH do CSV; piso 0,00025 kg/kg quando SPFH = 0; DTMPG > AIRTMP corrigido pelo próprio HSPF), **D2-A** (WINMOV = |média das componentes| × 86,4), **D3-B**, **D4-A**. A D1-C (download horário) foi abandonada.
- Limitação registrada para o artigo: DTMPG com erro de até ~±3 °C em frio seco; WINMOV subestimado (tamanho não medido).

### E2 passo 3 — forçantes no formato do HSPF (rodado em 2026-11-10)
- 1.877 postos × 16.071 dias, sem valor não finito, calendário idêntico em todos.
- Valores (min | p1 | p50 | p99 | max; percentis de amostra 1/49): PREC 0 | 0 | 0,099 | 33,4 | 389,6 mm/dia; GATMP −38,4 | −15,3 | 14,6 | 30,1 | 39,6 °C; DTMPG −36,7 | −17,5 | 8,5 | 24,4 | 28,4 °C; WINMOV 0 | 36,6 | 277,5 | 741,1 | 2.088 km/dia; SOLRAD 25,2 | 72,5 | 385,8 | 717,0 | 890,9 Ly/dia; PETINP −13,4 | 0,012 | 4,5 | 10,6 | 26,4 mm/dia.
- Piso de SPFH: 43.479 dias (0,14%), igual à contagem de SPFH = 0 da e2_01. DTMPG > GATMP: 687.619 dias (2,28%); na e2_01 eram 687.388 — os 231 a mais são, por inferência, dias com piso e temperatura abaixo de ~−33 °C (não verificado dia a dia).
- Piso 0,00025 mantido (o usuário rodou após a explicação; alternativa 0,0005 registrada; arredondamento vs. truncamento no CSV não verificado).
- Saídas: `e2_03_forcantes_hspf.npy` (690,4 MB), `e2_03_marcas.npy` (28,8 MB), `e2_03_postos.csv`, `e2_03_metadados.json`, `e2_03_resumo_por_posto.csv`.

Descrição do script:
Script `e2_03_forcantes_hspf.py`: PREC = APCP; GATMP = TMP; DTMPG por Magnus/Bolton (a = 611,2 Pa, b = 17,67, c = 243,5 °C; escolha do assistente); WINMOV; SOLRAD = DSWRF × 86400/41840; PETINP = PEVAP. Saída `e2_03_forcantes_hspf.npy` float32 [posto, dia, var] (~724 MB para 1.877 × 16.071 × 6), `e2_03_marcas.npy` (bit 1 piso de SPFH; bit 2 DTMPG > GATMP), `e2_03_postos.csv`, `e2_03_metadados.json`, resumo por posto. Testado com 1 posto real + 1 montado: conversões conferidas à mão, marcas corretas, recusa sobrescrever.

## E3 — Forçantes de nitrogênio (CONCLUÍDA em 2026-11-10)

### E3 passo 1 — diagnóstico (2026-11-10)
Script `e3_01_diagnostico_nitrogenio.py` (só leitura; 1.877 postos × 44 anos).
- Formato e calendário: 0 problemas (mesmas 9 colunas, 1980–2023 em 1º de janeiro, sem NaN).
- Estatísticas (kg-N/ha/ano; min | p50 | p99 | max): DEP 0,371 | 4,08 | 10,4 | 14,4; FERTAG 0 | 10,3 | 93,7 | 633,8; FERTDEV 0 | 0,27 | 20,8 | 70,8; FIX 0 | 4,11 | 85,6 | 135; HUMAN 0 | 1,49 | 71,3 | 145,4; LVST 0 | 11,8 | 103,2 | 221,8; UPTAKE 0 | 14,7 | 134,6 | 172,8; SURPLUS −6,40 | 32,4 | 137,6 | 565,4. Zeros (posto-ano): FERTAG 4.669, FERTDEV 3.722, FIX 4.640, HUMAN 1.320, LVST 4.674, UPTAKE 4.622.
- **Negativos só em SURPLUS_N:** 36 posto-anos em 13 postos (10 em Dakota do Norte `21NDHDWQ`, 1983–1990; 2 na Flórida `21FLSFWM`; 1 no Oregon), de −6,40 a −0,03. São os "13 arquivos com negativo" da E0. Inferência: absorção maior que as entradas (balanço negativo possível), não erro.
- **Balanço SURPLUS = 6 entradas − UPTAKE:** resíduo máximo por posto com mediana 0,009, p99 0,108; só 355 postos ≤ 0,005. Grandes: CBP_WQX-ELI2 50,2; 21FLEECO_WQX-10MIGR80 e -10MIGR91 16,0; CBP_WQX-EBE1 7,8; CBP_WQX-PMS21 7,6. Causa não verificada (inferência: médias na bacia feitas por camada com máscaras diferentes, ou bacias pequenas). Pode ser conferido nas grades NetCDF.
- 2018–2023 = 2017 em 1.877 de 1.877 postos (confirma o artigo).
- Por posto (média 1980–2023): entrada total p50 50,9, p99 210, max 456,5; SURPLUS p50 32,9, max 305,6; tendência das entradas 1980–2017 p50 +0,10 kg/ha/ano². Nenhum posto com SURPLUS médio < 0.
- Saídas: `01_intermediarios\e3_nitrogenio\e3_01_estatisticas_variaveis.csv`, `e3_01_negativos.csv`, `e3_01_resumo_por_posto.csv`.
- Decisão anterior relevante (`claude/dhspf_decisoes.md`, 2026-11-05): N na vertente começa pela Opção A (NO3 via PQUAL/IQUAL); Opção B (AGCHEM/NITR) depois.

### Decisões do usuário (2026-11-10) — E3
- Opções apresentadas para anual → diário: (1) uniforme; (2) uniforme suavizada com total anual preservado; (3) calendário por fonte (exige dados externos de calendário de aplicação); (4) não desagregar no pipeline.
- **Escolha: "4 + 1"** — guardar o anual como veio e gerar também a série diária uniforme (valor ÷ 365 ou 366). A escolha final de como o N entra no modelo fica para a Fase 3.
- **As 8 variáveis**, incluindo SURPLUS_N. **SURPLUS negativo mantido.**
- **Postos com balanço que não fecha: só marcar para a E6.**

### E3 passo 2 — arquivos anuais e diários (rodado em 2026-11-10)
- 1.877 postos; conferência soma diária do ano − anual: máx 1,54e-6 kg-N/ha (float32).
- Marcas para a E6: SURPLUS negativo em 13 postos; balanço não fecha (> 0,005) em 1.522 postos (= 1.877 − 355 da e3_01); resíduo > 1 kg-N/ha/ano em 12 postos.
- Saídas: `e3_02_n_anual.npy` (2,5 MB), `e3_02_n_diario_uniforme.npy` (920,6 MB), `e3_02_marcas_por_posto.csv`, `e3_02_metadados.json`.
- **E3 CONCLUÍDA em 2026-11-10.**

Descrição do script:
Script `e3_02_forcantes_n.py`: ordem dos postos igual à de `e2_03_postos.csv` (conferida). Saídas `e3_02_n_anual.npy` float32 [posto, 44 anos, 8] (kg-N/ha/ano), `e3_02_n_diario_uniforme.npy` float32 [posto, 16.071 dias, 8] (kg-N/ha/dia; ~965 MB), `e3_02_marcas_por_posto.csv` (anos com SURPLUS negativo, resíduo máximo do balanço, FERTAG e SURPLUS máximos), metadados. Testado com 1 posto real + 1 montado: soma diária por ano = anual (erro 1,5e-6, float32); não sobrescreve.

## E4 — Nitrato (CONCLUÍDA em 2026-11-10)

### E4 passo 1 — diagnóstico (script `e4_01_diagnostico_nitrato.py`; rodado pelo assistente no arquivo real copiado do computador do usuário, 2026-11-10; aguardando execução no computador do usuário)
- Arquivo `WQP_US_NO3.csv`: colunas Gauge-ID, Date, Lat, Lon, State, Nitrate(mg-N/l). **Não há qualificadores, nº de amostras por dia, unidade original nem fração (dissolvido/total).** Segundo o artigo, os valores já são médias diárias e NO3 foi convertido para NO3-N. A lista completa de passos de limpeza do artigo não foi recuperada na busca (texto cortado após o passo 4). O repositório GitHub do IWAND só tem o script de download do WQP (`download_WQP.R`, wqTools, "narrowresult", ≥ 30 atividades); **o código de limpeza e conversão não está no repositório.**
- Estrutura: 574.767 linhas, 1.877 postos, 0 datas inválidas, 0 duplicatas, 0 NaN, coordenadas e estado constantes por posto; resumo idêntico aos dados (Records, Start, End, mediana).
- Negativos 21 (CEDEN-* na Califórnia, 2015–2019, e BADRIVER, de −0,63 a −0,004) e zeros 22 (USBR, NPS, AWRC, USGS e outros), em 17 postos.
- Altos: > 10 mg-N/L 2.121 registros (95 postos); > 20: 165 (35); > 50: 17 (17); > 100: 11 (11). Máximo 216,96 (INSTOR_WQX-2010, 2004-05-24); outros > 150: INSTOR_WQX-2235, TCEQMAIN-11324, WIDNR_WQX-233002/-173208/-543001.
- Atípicos no posto (log10, |z| por MAD): > 4 em 7.270 registros (1,26%; 725 acima, 6.545 abaixo) em 1.115 postos; > 6 em 1.825 (0,32%).
- Mínimo repetido: ≥ 10% dos registros iguais ao mínimo em 25 postos. Mínimos mais comuns: 0,00226; 0,00452; 0,0226; 0,0113 (= 0,01; 0,02; 0,1; 0,05 × 0,226).
- **Achado — assinatura de conversão NO3 → N com fator 0,226:** 53,3% dos registros > 0 ficam "redondos" (≤ 2 casas) quando divididos por 0,226 (com o fator exato 0,22590: 0,0%); 1.031 postos com > 50% assim. Por agência: USGS 0,5% (e 42,6% redondos já em N); MNPCA 91%, INSTOR 96%, 21GAEPD 99%, 21IOWA 96%, SDDENR 92%, 21SC60WQ 91%. Inferência: o IWAND multiplicou por 0,226 os valores dessas agências.
- **Indício (não prova) de que parte dessa conversão pode estar errada** (valores já em N multiplicados por 0,226): no mesmo estado, a mediana dos postos USGS é ~3,6–5,2 vezes a dos postos com assinatura NO3 em IA (4,97 vs 1,24), IN (2,21 vs 0,60), KS, NE, NC, OK, OR, GA, FL (1/0,226 = 4,42); mas em MN (0,28) e CO (0,28) é o contrário. Os grupos não são pareados (rios diferentes). **Exige verificação nos dados brutos do WQP** (unidade e especiação originais).
- Cobertura: amostras crescem de 2.269 (1980) a ~20.000/ano (2010–2012); máximo em mai–jun; anos com amostra por posto mediana 25; maior lacuna mediana 303 dias.
- Saídas: `01_intermediarios\e4_nitrato\e4_01_negativos_zeros.csv`, `e4_01_valores_altos.csv`, `e4_01_atipicos_mad.csv`, `e4_01_resumo_por_posto.csv`, `e4_01_amostras_por_ano_mes.csv`.

### E4 passo 2 — verificação das unidades no WQP (teste, 2026-11-10)
Script `e4_02_verificar_unidades_wqp.py` (dataretrieval `wqp.get_results`, perfil antigo `legacy=True`; aviso do dataretrieval: no formato antigo os dados USGS não são atualizados desde março de 2024). Brutos em `00_brutos\wqp\`.
- Formato antigo **não tem coluna de especiação**; a unidade às vezes já diz a especiação.
- **USGS-01208950:** "Nitrate" em `mg/l as N` (586) e "Inorganic nitrogen (nitrate and nitrite)" em `mg/l asNO3` (293); USGS relata as duas no mesmo dia → nenhum dia com registro único (comparação direta impossível; criada a reconstrução por regra).
- **MNPCA-S003-326:** "Nitrate" (436), "Nitrate + Nitrite" (78), "Inorganic nitrogen (nitrate and nitrite) ***retired***…" (39), **todos em `mg/L`, sem dizer "as N" nem "as NO3"**. Nos 327 dias comparáveis, IWAND = original × 0,226 em 100%. → **Confirmado: o IWAND multiplicou por 0,226 valores em "mg/L" simples.** Se "mg/L" significa "as N" ou "as NO3" para o MNPCA ainda não está verificado.
- Script revisto: tenta o formato WQX 3.0 (`legacy=False`, perfil `fullPhysChem`; nome do perfil não confirmado) para obter a especiação; mostra o método analítico e o USGSPCode; testa quatro regras de conversão e conta em quantos dias cada uma reproduz o IWAND.

### E4 passo 2 — segundo teste, formato WQX 3.0 (2026-11-10)
- O WQX 3.0 funciona (`legacy=False`, `dataProfile="fullPhysChem"`; aviso "experimental") e traz `Result_MethodSpeciation`.
- **USGS-01208950:** pcodes 00618 (Nitrate, as N), 71851 (Nitrate, **as NO3**) e 00631 (NO3+NO2, as N), 294 cada. Análise do assistente nos brutos: IWAND = média diária de (00618, 00631, 71851 × 0,226) em 254/254 dias → **conversão correta neste posto.**
- **MNPCA-S003-326:** os 553 registros (Nitrate, Nitrate + Nitrite, NO3+NO2 retired) estão **`as N` no WQX 3.0**; no formato antigo a unidade é só `mg/L`, com métodos "Nitrate-Nitrite Nitrogen by Colorimetry" (EPA 353.1/353.2) e Standard Methods 4500-NO3 F/H. IWAND = original × 0,226 em 383/383 dias. Mediana original 2,06 mg-N/L; no IWAND, ~0,47. → **Neste posto o IWAND aplicou ×0,226 indevidamente; os valores estão 4,42× abaixo do real.** Inferência (não verificada no código do IWAND, que não é público): a conversão foi decidida pela unidade do formato antigo (`mg/L` sem "as N" → tratado como NO3).
- Script ajustado: regras "nenhuma", "tudo ×0,226" e "correta pela especiação" (as NO3 → ×0,226; as N → ×1); veredito por posto ("IWAND correto" / "IWAND ×0,226 indevido" / "indefinido"); `MODO_TESTE = False` para a rodada completa (35 postos, 7 agências).

### E4 passo 2 — rodada completa (2026-11-10, 35 postos, 7 agências)
- **Veredito por posto:** MNPCA, INSTOR (Indiana), 21IOWA, 21GAEPD (Geórgia), SDDENR (Dakota do Sul), ARDEQH2O (Arkansas): **5 de 5 "IWAND ×0,226 indevido" em cada (30/30 postos)** — registros originais `as N` no WQX 3.0, IWAND = original × 0,226 em ≥ 99% dos dias. USGS: 3 "IWAND correto" (358/358, 205/209, 228/228 dias pela regra da especiação) e 2 "indefinido" (USGS-06610000 e USGS-03609750, 15 e 18 dias; regra correta em 13/15 e 14/18).
- **Ressalva:** os dois postos USGS indefinidos devolveram exatamente 100 linhas no WQX 3.0 — possível truncamento do serviço (marcado como experimental); não verificado.
- Em SDDENR e ARDEQH2O, a característica "Inorganic nitrogen (nitrate and nitrite) ***retired***" vem **sem especiação** (`nan`) no WQX 3.0; a "Nitrate + Nitrite" dos mesmos postos vem `as N`. IWAND multiplicou ambas por 0,226. Inferência: também são `as N` (não verificado).
- Em 21IOWA_WQX-15220006 há 4 registros `as NO3`; o IWAND também os multiplicou por 0,226 (aí a conversão é correta).
- **Dimensão (cálculo do assistente sobre o IWAND):** USGS 381 postos / 137.537 registros (271 na lista E1); 6 agências verificadas com erro: 605 postos / 191.512 registros (246 na E1); 42 outras agências com assinatura 0,226 em > 50% dos registros (3 casas): 837 postos / 224.549 registros (390 na E1; maiores: CBP_WQX, UTAHDWQ, 21SC60WQ, 21FLGW, OREGONDEQ, 21FLEECO, TCEQMAIN, 21VASWCB); outras sem assinatura: 54 postos / 21.126 (22 na E1). Fração de registros com assinatura nas 6 agências verificadas: mediana por posto 0,97–1,00.

### E4 passo 2 — análise estatística e cadeia de evidências (2026-11-10)

Análises feitas pelo assistente sobre os resultados de e4_01 e e4_02:

**Cadeia de evidências (4 níveis):**
1. (Verificado, e4_02) 30 postos de 6 agências estaduais: IWAND = WQP_original × 0,226, mas originais já estavam "as N" segundo especiação WQX 3.0.
2. (Verificado, e4_01) Assinatura matemática: dividir por 0,226 produz números redondos em >90% dos registros de agências estaduais.
3. (Inferência) Outras agências com assinatura provavelmente têm o mesmo erro.
4. (Inferência) O código usou formato legado do WQP (narrowresult, sem coluna de especiação) e interpretou "mg/L" como "as NO₃".

**Comparação USGS × estaduais:** medianas por estado com postos dos dois tipos mostram razão ~4,42 (= 1/0,226) em IA, IN, KS, NE, NC, OK, OR, GA, FL; exceções MN e CO (postos em rios diferentes, não pareados).

**Referência NAWQA (USGS):** valores de fundo 0,6 mg-N/L; mediana para bacias agrícolas/urbanas 1,95 mg-N/L. Medianas corrigidas das agências com assinatura (~0,5 mg-N/L) são coerentes com USGS (~0,54).

**CAMELS-Chem (Sterle et al. 2024):** 516 bacias, dados só do USGS/NWIS. 30 postos em comum com IWAND (só USGS); medianas CAMELS-Chem vs IWAND concordam (r² ~1). Não serve para validar a correção de agências estaduais (CAMELS-Chem não as inclui), mas confirma que os postos USGS do IWAND estão corretos.

**Relatório:** documento criado (artifact slug b7165fc4-eb8c-47e1-929c-209cc7f97557) com cadeia de evidências, fator químico exato (N/NO₃ = 14,007/62,004 = 0,22590; IWAND usou 0,226 arredondado), opções de correção e recomendação.

### Decisão do usuário (2026-11-10) — método de correção
- **Opção A — corrigir por agência** (escolhida).
- Agências verificadas (e4_02): corrigir (÷0,226).
- Agências com assinatura >50% (e4_01): **corrigir** (÷0,226), não apenas marcar. Decisão do usuário via pergunta explícita.
- USGS: não corrigir.
- Agências sem assinatura: não corrigir.

### E4 passo 3 — correção de unidades (script `e4_03_corrigir_unidades_nitrato.py`; rodado em 2026-11-10)

**Lógica:** lê `WQP_US_NO3.csv`, extrai agência do prefixo do Gauge-ID (antes do primeiro `-`), detecta assinatura por agência (mesma lógica de e4_01: `redondo(v/0.226, 2) & ~redondo(v, 2)` para valores >0; agência com fração >50% é `assinatura`), classifica em 4 grupos, aplica correção (÷0,226) aos grupos `verificado_corrigir` e `assinatura_corrigir`.

**Agências verificadas:**
```
MNPCA, INSTOR_WQX, 21IOWA_WQX, 21GAEPD_WQX, SDDENR_WQX, ARDEQH2O_WQX
```

**Bug corrigido:** na primeira versão, `ARDEQH2O` (sem `_WQX`) não casava com o prefixo real `ARDEQH2O_WQX` no Gauge-ID → 126 postos do Arkansas caíam em `sem_assinatura` (fração 0,406 < 50%). Corrigido para `ARDEQH2O_WQX`; ARDEQH2O_WQX tem assinatura de 40,6% mas foi verificado diretamente no e4_02, então é `verificado_corrigir` (prioridade sobre o limiar).

**Resultado final (segunda rodada):**

| Grupo | Agências | Postos | Registros | Mediana corrigida (mg-N/L) |
|---|---|---|---|---|
| usgs_correto | 1 | 381 | 137.542 | 0,538 |
| verificado_corrigir | 6 | 605 | 191.512 | 1,400 |
| assinatura_corrigir | 25 | 587 | 155.878 | 0,500 |
| sem_assinatura | 17 | 304 | 89.835 | 0,070 |
| **Total** | **49** | **1.877** | **574.767** | **0,500** |

- Registros corrigidos (÷0,226): 347.390; inalterados: 227.377.
- Mediana das medianas por posto: original 0,1892 (artigo: 0,189); corrigida 0,4925.
- Coerência física: agências com assinatura corrigidas (0,500) convergem para mesma faixa que USGS (0,538).
- 21 negativos herdados do original; 27 registros >100 mg-N/L em 24 postos (valores extremos amplificados por ×4,42); máximo corrigido 960 mg-N/L (grupo verificado).

**25 agências com assinatura (frac_NO3 >50%):** 1119USBR_WQX (0,880), 11NPSWRD_WQX (0,677), 21COL001_WQX (0,982), 21DELAWQ_WQX (0,745), 21FLGW_WQX (0,715), 21KAN001_WQX (0,988), 21NC03WQ (0,992), 21NCMONITORING (1,000), 21NDHDWQ_WQX (0,843), 21NEB001_WQX (0,713), 21SC60WQ_WQX (0,910), 21VASWCB (0,658), BADRIVER_WQX (0,734), CEDEN (0,625), EQUILIBRIUM (0,998), IDEQ_WQX (0,968), IL_EPA_WQX (0,933), MNDA_PESTICIDE (0,943), MWRD_WQX (0,996), OKCONCOM_WQX (0,997), OREGONDEQ (0,539), TCEQMAIN (0,808), UTAHDWQ_WQX (0,728), WIDNR_WQX (0,575), WI_MMSD (0,614).

**17 agências sem assinatura (<50%):** 21AWIC (0,486), 21FLEECO_WQX (0,442), 21FLHILL_WQX (0,093), 21FLLOX_WQX (0,146), 21FLMANA_WQX (0,382), 21FLSFWM_WQX (0,089), 21FLSWFD_WQX (0,163), 21PA_WQX (0,391), AWRC (0,110), CAPECRD_WQX (0,429), CBP_WQX (0,161), MDDNR (0,134), MTWTRSHD_WQX (0,104), NJHDG (0,499), OCDWEP_WQX (0,299), THURSTONCOUNTY (0,198), TSWQC_WQX (0,331).

**Saídas:** `01_intermediarios\e4_nitrato\WQP_US_NO3_corrigido.csv` (574.767 linhas; colunas originais + valor_original, agencia, grupo, corrigido), `e4_03_classificacao_agencias.csv`, `e4_03_diagnostico_correcao.csv`; log em `docs\logs\`.

### E4 passo 4 — diagnóstico de limpeza (script `e4_04_diagnostico_limpeza_nitrato.py`; rodado em 2026-11-10)
Script de diagnóstico sobre `WQP_US_NO3_corrigido.csv` (saída de e4_03). Analisa 5 categorias: negativos, zeros, extremos, limites de detecção e outliers MAD.
- **Negativos:** 21 registros em 5 postos (CEDEN California + BADRIVER Wisconsin), todos `assinatura_corrigir`, valores −2,80 a −0,017 mg-N/L (originais −0,63 a −0,004, amplificados por ÷0,226).
- **Zeros:** 22 registros em 12 postos, todos zeros originais (nenhum criado pela correção); agências USGS, USBR, NPS, AWRC, BADRIVER, NDHDWQ; cada um < 2% dos registros do posto.
- **Extremos > 100 mg-N/L:** 27 registros em 24 postos; máximo 960 (INSTOR_WQX-2010). Por faixa: >50 = 303 (47 postos), >100 = 27 (24), >200 = 15 (15), >500 = 7 (7). 11 já >100 antes da correção, 16 somente após ÷0,226.
- **Limites de detecção (≥10% dos registros positivos = mínimo):** 25 postos; dominados por agências da Flórida (21FLSFWM, 21FLEECO) com mínimos 0,00113 e 0,00226 (= 0,005 e 0,01 ÷ 0,226). Também USBR (0,01), MNPCA/INSTOR (0,10).
- **Outliers MAD (log10, z-score por posto):** |z| > 4 em 7.270 registros (1.115 postos); |z| > 6 em 1.825 (508 postos). 90% são outliers baixos (6.545 abaixo vs 725 acima).
- Medianas corrigidas por grupo: USGS 0,493; assinatura 0,530; verificado 1,600; sem_assinatura 0,060.
- 539 postos com pelo menos um flag.
- Saídas: `e4_04_negativos.csv`, `e4_04_zeros.csv`, `e4_04_extremos.csv`, `e4_04_limites_deteccao.csv`, `e4_04_outliers_mad.csv`, `e4_04_resumo_por_posto.csv`, `e4_04_resumo_geral.csv`.

### Decisões do usuário (2026-11-10) — limpeza do nitrato
- **D1. Negativos → NaN** (21 registros).
- **D2. Zeros → NaN** (22 registros) — perda pode usar log.
- **D3. Extremos > 100 mg-N/L → NaN + coluna `extremo`** (27 registros).
- **D4. Limites de detecção → coluna `censurado`** (25 postos; registros = mínimo marcados, não removidos).
- **D5. Outliers MAD → coluna `z_mad`** com z-score (sem remoção; apenas marcação para análise posterior).

### E4 passo 5 — limpeza (script `e4_05_limpar_nitrato.py`; rodado em 2026-11-10)
Aplica D1–D5 sobre `WQP_US_NO3_corrigido.csv`. Recalcula z_mad após remoção de negativos, zeros e extremos.
- Removidos (NO3_limpo = NaN): 70 registros (21 neg + 22 zero + 27 extremo). Nenhum posto ficou sem registros válidos.
- Válidos: 574.697 (99,99%).
- Censurados marcados: 1.239 registros em 25 postos.
- Outliers MAD recalculados: |z| > 4 em 7.250 registros; |z| > 6 em 1.806 (ligeiramente menor que e4_04 devido à remoção de 70 registros antes do cálculo).
- Estatísticas NO3_limpo: min 0,000113; p1 0,003390; p25 0,157; p50 0,500; p75 1,851; p99 15,2; max 98,0; mean 1,774 mg-N/L.
- Mediana das medianas por posto: 0,4925.
- Saídas: `WQP_US_NO3_limpo.csv` (574.767 linhas; colunas Gauge-ID, Date, Lat, Lon, State, Nitrate(mg-N/l), valor_original, agencia, grupo, corrigido, NO3_limpo, motivo_nan, extremo, censurado, z_mad), `e4_05_resumo_limpeza.csv` (1.877 postos).
- **E4 CONCLUÍDA em 2026-11-10.**

### Questões abertas registradas
- NWIS: o módulo `nwis` do dataretrieval está obsoleto; usar `waterdata` (USGS Water Data APIs).
- Distância em linha reta + área semelhante não garante o mesmo rio; para pares mais distantes, verificar pela rede (NLDI, módulo `nldi` disponível no dataretrieval 1.4.0).

## E5 — Atributos de bacia (CONCLUÍDA em 2026-11-11)

### Análise prévia (2026-11-11)
Fonte: `Basin_Attributes.csv` (1.877 × 94 colunas). Descrição: `Basin_Attributes_Description.xlsx`.
- 8 colunas de metadados: Gauge-ID, Name, State, COMID, HubDist, Group.
- 1 categórica: STR_FTYPE (StreamRiver 1.343, ArtificialPath 507, CanalDitch 23, Connector 4).
- 85 numéricas: zero NaN. Só `Name` tem faltantes (209).
- Categorias (da planilha de descrição): Climate/Water Balance 27, Soil 20, Land Cover 15, Hydrology 7, Hydrological Modification 5, Topography 4, Population 3, Stream one-hot 3, Stream 2, Metadata/Lat+Lon 2, Reach Area 1, Watershed Area 1.
- 28 pares TOT/CAT. Alta correlação (r > 0,95): ELEV_MEAN, WBM_AET, WBM_PET, WBM_TAV. Baixa (r < 0,6): TWI (0,39), TILES (0,58), WETLANDS (0,56). Decisão: manter todos.
- Lat e Lon tratadas como features (coordenadas capturam gradiente climático e padrões regionais).

### Decisões (D6–D10, aprovadas em 2026-11-11)
- **D6:** manter todas as 85 numéricas + 3 dummies = 88 features base.
- **D7:** STR_FTYPE → one-hot, 3 dummies (StreamRiver, ArtificialPath, CanalDitch); Connector como classe de referência (n=4).
- **D8:** incluir Lat e Lon → total 90 features.
- **D9:** salvar valores brutos; normalização no loader do dMG em tempo de execução.
- **D10:** ordem alfabética dos nomes, registrada em CSV de mapeamento.

### E5 passo 1 — preparação (script `e5_01_preparar_atributos.py`; rodado em 2026-11-11)
- Lê `Basin_Attributes.csv`, separa 6 colunas de metadados, mantém Lat/Lon como features, aplica one-hot em STR_FTYPE (3 dummies, Connector como referência), ordena 90 features alfabeticamente.
- Verificações (7/7 passaram): dimensão [1.877, 90]; zero NaN/Inf; dtype float32; Lat no índice 33 e Lon no 34; 3 colunas one-hot somam ≤ 1 por linha; ordem dos Gauge-ID preservada em relação ao `inventario_postos.csv`.
- Saídas:
  - `e5_atributos.npy` — float32 [1.877, 90], 0,7 MB.
  - `e5_atributos_selecionados.csv` — mapeamento (índice, nome, categoria, tipo) das 90 features.
  - `e5_metadados.csv` — Gauge-ID + 5 colunas de metadados por bacia (1.877 linhas).
  - `e5_resumo_atributos.csv` — estatísticas descritivas.
- Constantes no script: `METADADOS = ["Gauge-ID", "Name", "State", "COMID", "HubDist", "Group"]`; `REFERENCIA_FTYPE = "Connector"`.
- **E5 CONCLUÍDA em 2026-11-11.**

## E6 — Seleção de bacias e divisão treino/teste (CONCLUÍDA em 2026-11-11)

### E6 passo 1 — diagnóstico de seleção (script `e6_01_diagnostico_selecao.py`; rodado em 2026-11-11)
Script de diagnóstico sobre as 929 bacias da lista E1, cruzando dados de E1–E5. Calcula 7 flags por bacia:
1. `q_negativa` — > 1% dos dias de vazão negativos (9 postos).
2. `area_nao_conferida` — sem área USGS para conferência (5 postos).
3. `comid_compartilhado` — COMID compartilhado entre postos (163 postos em 77 COMIDs).
4. `n_surplus_negativo` — algum ano com SURPLUS_N < 0 (8 postos, dos 13 com surplus negativo no universo de 1.877).
5. `n_balanco_residuo` — resíduo do balanço de N > 1 kg-N/ha/ano (7 postos).
6. `poucas_amostras` — < 50 amostras de NO3 válidas (18 postos).
7. `amostras_50_199` — entre 50 e 199 amostras (130 postos; informativo).

Resultado: 929 bacias; 269 com pelo menos 1 flag; sem sobreposição massiva entre flags.

### E6 passo 2 — seleção final (script `e6_02_selecionar_bacias.py`; rodado em 2026-11-11)
Aplica o corte definitivo: **≥ 50 amostras de NO3 válidas** (decisão D11). Demais flags (D12–D15) apenas informativos — postos mantidos com marca.
- Excluídos: 18 postos com < 50 amostras.
- **911 bacias selecionadas.**
- Índice numérico 0..910, necessário para o `split_dataset_by_basin` do dMG que faz `int(basin)`.
- COMID compartilhado: 163 postos em 77 COMIDs → 825 grupos para o k-fold (77 grupos multi-posto + 748 singletons).
- Saídas: `e6_02_lista_final.csv` (911 linhas, com idx, flags e grupo COMID), `e6_02_mapeamento_indice.csv` (idx ↔ Gauge-ID), `e6_02_grupos_comid.csv` (825 grupos).

### E6 passo 3 — divisão temporal e k-fold espacial (script `e6_03_dividir_treino_teste.py`; rodado em 2026-11-11)
- **Divisão temporal (D16):** treino 1980-01-01 a 2014-12-31; teste 2015-01-01 a 2023-12-31.
- **K-fold espacial (D17):** 5 folds, seed=42, bin-packing greedy (grupo no fold com menos bacias), restrição de COMID (postos com mesmo COMID no mesmo fold).
- Resultado: 5 folds de 182–183 bacias cada. Distribuição equilibrada (máx − mín = 1 bacia).
- Saídas: `e6_03_folds.csv` (911 linhas: idx, Gauge-ID, fold 0–4), `e6_03_periodos.csv` (treino/teste com datas).
- **E6 CONCLUÍDA em 2026-11-11.**

### Decisões da E6 (D11–D17, registradas em `claude/dhspf_decisoes.md`)
- **D11:** corte ≥ 50 amostras de NO3 válidas (−18 bacias).
- **D12:** manter postos com vazão negativa, com marca `q_negativa`.
- **D13:** manter postos com área não conferida, com marca `area_nao_conferida`.
- **D14:** manter postos com COMID compartilhado; todos no mesmo fold.
- **D15:** manter marcas de N (surplus negativo, balanço) como informativas.
- **D16:** treino 1980-01-01 a 2014-12-31; teste 2015-01-01 a 2023-12-31.
- **D17:** 5 folds espaciais, seed=42, bin-packing greedy, restrição de COMID.

## E7 — Montagem do pickle (CONCLUÍDA em 2026-11-11)

### E7 passo 1 — montagem (script `e7_01_montar_pickle.py`; rodado em 2026-11-11)
Monta o pickle no formato `(forcings, target, attributes)` esperado pelo `HydroLoader` do dMG, para as 911 bacias selecionadas na E6.

**Formato do pickle:**
- `forcings`: float32 [911, 16.071, 14] — 6 variáveis climáticas (PREC, GATMP, DTMPG, WINMOV, SOLRAD, PETINP) + 8 variáveis de N diário uniforme (DEP_N, FERTAG_N, FERTDEV_N, FIX_N, HUMAN_N, LVST_N, UPTAKE_N, SURPLUS_N).
- `target`: float32 [911, 16.071, 2] — canal 0 = vazão (mm/dia, NaN onde sem dado), canal 1 = NO3-N (mg-N/L, NaN onde sem observação; esparso).
- `attributes`: float32 [911, 90] — 90 features (85 numéricas + 3 one-hot + Lat + Lon).

**Dados e estatísticas:**
- Tamanho: 893,9 MB.
- Forcings: 0 NaN/Inf; forçantes de N = uniforme diário (anual ÷ 365 ou 366).
- Target canal 0 (vazão): 72,3% NaN (lacunas + dias sem registro); dias com dado: mediana 0,455 mm/dia.
- Target canal 1 (NO3): 99,0% NaN (observações esparsas); 574.697 valores válidos; mediana 0,500 mg-N/L.
- Attributes: 0 NaN/Inf.

**Arquivos auxiliares:**
- `gage_id.npy` — array de 911 Gauge-ID (string), na ordem do pickle.
- `basin_list.txt` — 911 Gauge-ID, um por linha.
- `folds.npy` — int32 [911], fold 0–4 de cada bacia.
- `periodos.json` — datas de treino e teste.
- `metadados_pickle.json` — dimensões, variáveis, unidades, fontes, datas.
- `mapeamento_indice.csv` — idx ↔ Gauge-ID.

**Bug corrigido durante a montagem:** valores negativos de NO3 (originais que viraram NaN na E4) estavam entrando no target porque o script lia `Nitrate(mg-N/l)` em vez de `NO3_limpo` do `WQP_US_NO3_limpo.csv`. Corrigido para usar `NO3_limpo`.

- Saídas em `dados\02_modelo_input\`: `iwand_nitrogen.pkl`, `gage_id.npy`, `basin_list.txt`, `folds.npy`, `periodos.json`, `metadados_pickle.json`, `mapeamento_indice.csv`.
- **E7 CONCLUÍDA em 2026-11-11.**

## E8 — Verificação (CONCLUÍDA em 2026-11-11)

### E8 passo 1 — verificação do pickle (script `e8_01_verificar_pickle.py`; rodado em 2026-11-11)
Script de verificação end-to-end com 8 blocos de testes:

| Bloco | Descrição | Resultado |
|---|---|---|
| V1 | Shapes, dtypes, NaN/Inf | ✅ 0 erros |
| V2 | Forcings vs originais (20 bacias × 100 dias, clima + N) | ✅ 0 erros |
| V3 | Streamflow vs parquet (10 bacias × 50 dias) | ✅ 0 erros |
| V4 | NO3 vs CSV limpo (10 bacias, todos os registros) | ✅ 0 erros |
| V5 | Attributes vs npy original (20 bacias) | ✅ 0 erros |
| V6 | Consistência com folds, períodos e mapeamento | ✅ 0 erros |
| V7 | Sanity statistics (faixas, cobertura, NaN esperado) | ✅ 0 erros |
| V8 | Basin list completeness (911 = E6 lista final) | ✅ 0 erros |

**Resultado final: 0 erros, 0 warnings. Pickle verificado.**

- O script compara amostras aleatórias (seed=42) do pickle contra os arquivos-fonte originais (`.npy`, `.parquet`, `.csv`), com tolerância de 1e-5 para float32.
- Saída: `e8_01_verificar_pickle.py` em `scripts\`.
- **E8 CONCLUÍDA em 2026-11-11.**

---

## Resumo do pipeline

| Etapa | Descrição | Entrada | Saída principal | Status |
|---|---|---|---|---|
| E0 | Inventário e ambiente | IWAND bruto | `inventario_postos.csv` (1.877) | ✅ |
| E1 | Vazão | IWAND + NWIS | `e1_07_vazao_diaria.parquet` (951→929) | ✅ |
| E2 | Clima | IWAND CSV | `e2_03_forcantes_hspf.npy` [1.877, 16.071, 6] | ✅ |
| E3 | Forçantes de N | IWAND CSV | `e3_02_n_diario_uniforme.npy` [1.877, 16.071, 8] | ✅ |
| E4 | Nitrato | IWAND + WQP | `WQP_US_NO3_limpo.csv` (574.697 válidos) | ✅ |
| E5 | Atributos | IWAND CSV | `e5_atributos.npy` [1.877, 90] | ✅ |
| E6 | Seleção + k-fold | E1–E5 | `e6_02_lista_final.csv` (911), `e6_03_folds.csv` | ✅ |
| E7 | Pickle | E2–E6 | `iwand_nitrogen.pkl` (893,9 MB) | ✅ |
| E8 | Verificação | E7 vs E1–E6 | 0 erros, 0 warnings | ✅ |

**Pipeline de dados concluído em 2026-11-11. Pronto para a Fase 0 do modelo (dMG/dHSPF).**
