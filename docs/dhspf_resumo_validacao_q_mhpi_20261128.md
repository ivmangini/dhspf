# Resumo para validação — frente "vazão MHPI como entrada" (D34, prefixo `qm_`) — 2026-11-28

Origem: sessão Claude Code no PC (27–28/11/2026), a partir de `docs/dhspf_handoff_q_mhpi_20261127.md`.
Log detalhado: `docs/log_n_vazao_mhpi.md` (no PC). Os arquivos `claude/*.md` do projeto do chat **não existem no PC** e não foram atualizados.

Legenda: **[F]** fato verificado nos arquivos/dados; **[I]** inferência; **[D]** decisão do usuário.

---

## 0. Mudanças em relação ao handoff
- [F] A rede funciona na sessão do Claude Code (Zenodo, S3 e Google Drive acessíveis pelo env `dhspf-dados`). Todos os scripts foram rodados pelo Claude no PC.
- [F] Prefixos reais no S3 (o handoff tinha nomes antigos): `1980-2020_daily_streamflow_gages`, `1980-2020_daily_streamflow_merit`, `1980-2020_daily_flux_merit`.
- [F] Nome `qm_01` usado para a montagem da série (não para o diagnóstico, como no item 5 do handoff); o diagnóstico virou `qm_05`.

## 1. Ponto 1 — Download sem edição (`qm_00_download_mhpi.py`)
- [F] Destino `dados/00_brutos/mhpi/` (54 arquivos, 824 MB). Zenodo record 18217417 = **v7, última versão** (`is_last = true`), modificado 2026-01-12.
- [F] `Readme.docx` e `dhbv2_dataset_download.ipynb`: MD5 do Zenodo confere. Zarr de postos (50 objetos, 822 MB): 26 com MD5 (ETag) conferido; 24 blocos de simulação só por tamanho (upload multipart, S3 não dá MD5). Cópia local idêntica ao remoto.
- [F] Manifesto com SHA256 por arquivo: `dados/00_brutos/mhpi/qm_00_manifesto_20261127.csv`; registro `qm_00_registro_20261127.json`. SHA256 agregado do store: `3140d307…49933`.

## 2. Ponto 2 — Readme
- [F] **Unidade: ft³/s** (atributo `units` das três séries no Zarr; o notebook converte com ×0,0283168). O "mm/dia" do paper é unidade interna do modelo.
- [F] Variáveis: `dHBV2.0UH_simulation` (hidrograma unitário), `dHBV2.0dMC_simulation` (Muskingum-Cunge diferenciável), `Observations`, `GAGEID`, `Time`; atributo `DrainageArea_km2`. Forma [7368, 14976].
- [F] **Lista das 2.807 bacias de treino: não existe** no Readme, notebook nem Zarr.
- [F] **Motivo de exclusão de postos: não informado.** [I] Área máxima no produto 49.802 km² — compatível com a ausência > ~50.000 km² do e7_01.
- [F] Achados: `Time` real = 1980-01-01..2020-12-31, mas atributos dizem 1980-01-02..2020-12-30 (usado o array). **δMC dos postos é NaN em 1980-01-01 e 2019-12-31..2020-12-31** em todos os postos; UH completo.

## 3. Ponto 3 — Série por bacia (`qm_01_montar_serie_mhpi.py`)
- [F] Saída `modelo/saidas/n_vazao_mhpi/qm_01_serie/`: `q_mhpi_uh_mm_dia.npy` e `q_mhpi_dmc_mm_dia.npy` [911, 16071] float32, ordem do `mapeamento_indice.csv`, NaN fora do produto e após 2020.
- [F] Conversão regra E1 (`e1_07_limpar_converter_vazao.py`): mm/dia = ft³/s × 2,446576 / A, com **A = a mesma área usada na E1** (coluna `area_usada` do `e1_07_resumo_por_posto.csv`: área USGS da estação — na E1b, a estação pareada — em 906 bacias; IWAND em 5).
- [F] No produto: 680/911 (E1a 136, E1b 544), igual ao e7_01. Coluna `treino_2807` = "indisponivel".
- [F] **Conferência de alinhamento:** `Observations` do produto, convertida pela mesma regra, × alvo `q_mm_dia` do pickle original → razão mediana e correlação = **1,0000** nas 679 bacias comparáveis. Exceções: idx 563 (Observations vazia no MHPI), 640 (corr 0,978), 902 (razão 1,045; corr 0,924). [I] Diferença de limpeza E1/revisões do NWIS.

## 4. Ponto 4 — e7_01
- [F] Sem mudança: o e7_01 checou a **estação pareada** (`estacao`), linhas 308–311.

## 5. Ponto 5 — Rede MERIT (`qm_02`, `qm_00b`, `qm_03`, `qm_04`)
**Inventário (sem baixar a vazão):**
- [F] `streamflow_merit` 12,9 GB (7 zonas; zona 74 = 4,8 GB); `flux_merit` 37,1 GB; 341.922 COMIDs; `Predictions` float64, 1980-01-02..2020-12-30, **sem atributo de unidade**.
- [F] Trecho MERIT mais próximo do ponto NO3 (Lat/Lon IWAND): validado contra o COMID que o próprio MHPI atribui às estações — 98,3% de acerto (641/652); 100% quando há um só trecho a ≤ 500 m; erros só em confluências.

**Conferência de área:**
- [D] Download autorizado: 7 `.dbf` `riv_pfaf_7?_MERIT_Hydro_v07_Basins_v01_bugfix1.dbf` (~105 MB; mesma versão do produto) do Google Drive do reachhydro → `dados/00_brutos/merit_basins/` (tamanhos conferidos; o Drive não dá checksum). Licença CC BY-NC-SA 4.0.
- [F] Trecho escolhido por área (mínimo |ln(uparea / WSHDBDSqKM)| a ≤ 1 km). Validação E1a: 97,7% igual ao COMID do MHPI.
- [F] Nas 231 fora do produto: **ok (±10%) 108; aceitável (0,80–1,25) 32; não serve 91** (37 < 25 km², limiar de canal do MERIT-Basins; 26 de 25–100 km² com uparea 1,5–3×; alguns no afluente errado).
- [D] Critério: ok + aceitável → 140 bacias.

**Extração (`qm_04`):**
- [F] **Unidade de `Predictions` = m³/s, confirmada:** 129 E1a, razão mediana MERIT / (dMC postos × 0,0283168) = 1,012. A dispersão (p95 1,41) acompanha uparea/área do posto (dif. mediana 0,01) → [I] o produto de postos é a vazão do trecho reescalada pela área do posto.
- [F] Conversão mm/dia = Q × 86,4 / uparea. 2020 quase completo na MERIT (99,7%). **Lacunas de ~46 dias no próprio produto** (conferido direto no S3), 61 bacias, sobretudo zona 74.

## 6. Diagnóstico de vazão (`qm_05_diagnostico_vazao.py`)
Período principal 2008–2017 (fora do treino da LSTM vo_02 e do δHBV2.0). LSTM conferida: NSE mediano 0,731 (vo_03: 0,730).

| 2008–2017 | NSE med | KGE med | PBIAS med | NSE<0 |
|---|---|---|---|---|
| 680 postos — UH | 0,765 | 0,740 | +11,3% | 36 |
| 680 postos — dMC | 0,750 | 0,759 | +6,7% | 29 |
| 680 postos — LSTM | 0,755 | 0,754 | −12,8% | 20 |
| 140 MERIT (n=120) — MERIT | 0,543 | 0,621 | −0,7% | 25 |
| 140 MERIT (n=120) — LSTM | 0,624 | 0,662 | −14,9% | 9 |

- [F] Pareado: UH × LSTM empate (UH melhor em 52%); MERIT perde para LSTM, **exceto > 10.000 km²** (0,662 × 0,582; n=53).
- [I] A LSTM foi treinada nas mesmas bacias (vantagem espacial); o empate nas 680 favorece o MHPI.

## 7. Decisões do usuário (2026-11-28)
- [D] Pickle derivado: **UH nas 680 + MERIT só > 10.000 km² (53)** = 733 bacias com MHPI.
- [D] **178 bacias sem MHPI: LSTM pura (vo_02)**, mantendo as 911 (o `IwandLoader` não aceita subconjunto e exige Q_TOT sem NaN).
- [D] **Lacunas MHPI** (2021–2023 em todas; ~46 dias na MERIT): **LSTM pura**.
- [D] Treino no CENAPAD: **ainda não** (PBS não preparado).

## 8. Pickle derivado (`qm_06_pickle_vazao_mhpi.py`)
- [F] `modelo/saidas/n_vazao_mhpi/qm_06_pickle/iwand_nitrogen_qm.pkl`, 1.347.270.907 B, SHA256 `a0e2b830a74c309e667770a4e91a00187b482ae08a7c06d260d6eaafcf5fb843`. **Mesmo formato do vo_06**: forcings [911, 16071, 21], mesma ordem (14 originais + Q_TOT, Q_RAP_LH, Q_BAS_LH, Q_RAP_IH, Q_BAS_IH, Q_MARCA, NLOAD).
- [F] **Q_MARCA muda de significado:** 0 UH, 1 MERIT, 2 LSTM, 3 sem valor (no vo_06: 0 obs, 1 interp, 2 LSTM). É entrada da NN no config do vo_07.
- [F] Partição LH/IH com as funções do vo_05 (importadas, não copiadas); rápido+base−total ≤ 7,6e-06 mm/dia; BFI LH mediano 0,489. LSTM negativa → 0 (385.063 dias-bacia, regra da vo_03).
- [F] NO3 → NaN onde Q_TOT = 0 ou ausente (como vo_06): restam 292.137 amostras (dias UH 200.041; MERIT 16.935; LSTM 75.161).
- [F] Conferência independente: 14 forçantes originais, `q_mm_dia` do alvo e atributos **idênticos** ao pickle original; colunas novas sem NaN desde 1980-12-31.
- [F] Extra: SHA256 do pickle original no PC (`1240c2a1…6cdd968a`) = o do servidor anotado em `log_fase0b_dhbv_iwand.md` (lá "ainda não comparado").

## 9. Regras respeitadas
- [F] Pickle original e saídas `vo_` não foram alterados (só lidos). Dados brutos novos só em `dados/00_brutos/mhpi/` e `dados/00_brutos/merit_basins/`, sem edição. Todos os scripts recusam sobrescrever.
- [F] Nenhuma chave de API usada ou gravada.

---

## Pontos para o outro chat validar
1. **Área de conversão (ponto 3):** usei a área da E1 (estação USGS / pareada), não o `DrainageArea_km2` do MHPI. Diferença mediana 0,07%; 3 bacias > 10%. Confirmar que é o pretendido pela regra E1b.
2. **Unidade MERIT m³/s:** inferida pelo notebook e confirmada empiricamente (razão 1,012). Confirmar se o paper ou outra fonte diz algo diferente.
3. **Critério de área MERIT** (ok ±10%, aceitável 0,80–1,25; busca a ≤ 1 km) e conversão pela `uparea` (lâmina homogênea) — adequados para D34?
4. **Uso da LSTM pura** como preenchimento (178 bacias + lacunas): 25,7% das amostras de NO3 restantes caem em dias de vazão LSTM. Avaliar se a comparação qm × vo_07 deve ser restrita às 733 bacias (recomendado) e/ou aos dias com marca 0/1.
5. **Q_MARCA com novo significado** como entrada da NN: aceitável ou deveria ser removida das forçantes da NN neste experimento?
6. **Viés de volume:** UH +11% e LSTM −13% em 2008–2017. Impacto esperado na carga de NO3 do HspfQobs.
7. **Registrar no projeto do chat:** decisões da seção 7 em `claude/dhspf_decisoes.md` (D34) e o log em `claude/dhspf_log_n_vazao_mhpi.md`.

## Arquivos criados (todos no PC)
Scripts: `scripts/qm_00_download_mhpi.py`, `qm_00b_download_merit_basins.py`, `qm_01_montar_serie_mhpi.py`, `qm_02_inventario_merit.py`, `qm_03_conferir_area_merit.py`, `qm_04_extrair_serie_merit.py`, `qm_05_diagnostico_vazao.py`, `qm_06_pickle_vazao_mhpi.py`.
Dados brutos: `dados/00_brutos/mhpi/`, `dados/00_brutos/merit_basins/`.
Saídas: `modelo/saidas/n_vazao_mhpi/qm_01_serie/`, `qm_02_inventario_merit/`, `qm_03_area_merit/`, `qm_04_serie_merit/`, `qm_05_diagnostico/`, `qm_06_pickle/`.
Docs: `docs/log_n_vazao_mhpi.md`, este arquivo.
