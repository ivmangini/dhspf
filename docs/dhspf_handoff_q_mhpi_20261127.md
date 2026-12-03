# Handoff — frente "vazão MHPI como entrada" (D34, prefixo `qm_`) — 2026-11-27

Cole este texto no início do novo chat (Claude Code) do projeto dHSPF.

---

## 1. Contexto da frente

Esta frente implementa a decisão **D34** (`claude/dhspf_decisoes.md`): usar a vazão simulada pelo produto δHBV2.0 (Song et al. 2025, Zenodo 10.5281/zenodo.13774373 **v7**) como **dado de entrada** (forçante) do modelo de nitrato, rodando o mesmo `HspfQobs` (M3, D33) sem mudar código — só a série de vazão no pickle derivado. É um **experimento paralelo** ao vo_07 (vazão observada), não uma substituição.

Log: `claude/dhspf_log_n_vazao_mhpi.md`.
Handoff anterior: `claude/dhspf_handoff_q_mhpi_20261126.md`.

## 2. Pedido do usuário (5 pontos, verbatim resumido)

> 1. **Download, sem editar:** baixar para `dados/00_brutos/mhpi/` o `Readme.docx`, o notebook e a vazão diária nos postos GAGES-II (δHBV2.0UH e δMC), 1980–2020. Registrar versão, data e SHA256.
> 2. **Ler Readme e informar:** unidade da vazão; definição de cada variável; se existe a lista das 2.807 bacias de treino; motivo da exclusão de postos.
> 3. **Montar série por bacia:** array `[911, 16071]` float32 em mm/dia por versão, na ordem de `dados/02_modelo_input/mapeamento_indice.csv`, NaN fora do produto e após 2020. Se unidade ≠ mm/dia, converter com regra E1. E1b: usar área da estação pareada. Tabela por bacia: posto usado, presença no produto, se está entre as 2.807 de treino, dias válidos.
> 4. **Esclarecer e7_01:** nas E1b, checou o Gauge-ID do ponto NO3 ou a estação pareada?
> 5. **Inventário (sem baixar):** volume e estrutura da vazão δMC na rede MERIT; se dá para localizar o trecho MERIT do ponto NO3 das 911 bacias (prioridade: 231 fora do produto).

**Regra:** não alterar o pickle original nem saídas `vo_`.

## 3. Status de cada ponto

| Ponto | Status | Detalhe |
|-------|--------|---------|
| 1 | **NÃO INICIADO** | Readme.docx **não existe** no PC (verificado por bridge 2026-11-27: `dados/00_brutos/` não tem pasta `mhpi` nem `mhpi_dhbv`). Rede do Bash desligada → precisa de script para o Ivan rodar no conda `dhspf-dados`. |
| 2 | **BLOQUEADO** (depende de 1) | Readme.docx não acessível por WebFetch (retornou `[binary data]`). Informação parcial do paper: unidade interna mm/dia, conversão para m³/s por área; treino 2.807 bacias 1980-10-01–1995-09-30; lista nominal das 2.807 **não está no paper**. |
| 3 | **BLOQUEADO** (depende de 2 — confirmar unidade) | — |
| 4 | **RESPONDIDO** | O e7_01 checou a **estação pareada** (`estacao`), não o Gauge-ID do ponto NO3. Verificado no código: `e7_01_verificar_postos_gagesii_mhpi.py`, linhas 308–311: `df_lista["posto_numerico"] = df_lista["estacao"].apply(extrair_id_numerico)`. Para E1b, `estacao` = posto USGS pareado. |
| 5 | **NÃO INICIADO** | Precisa de script S3 (`s3fs`). |

## 4. Fatos verificados sobre o produto

**Fonte primária: Song et al. 2025 (PDF do projeto) + Zenodo.**

- **Zenodo record:** 18217417 (v7, modified 2026-01-12). Arquivos: `dhbv2_dataset_download.ipynb` (1.6 MB, md5:3b4065b3b0f19be73ea399ea5c4b3f51), `Readme.docx` (18.9 kB, md5:150cc978f4fcb204baf51a6f6b9c2aed).
- **Dados no S3:**
  - `s3://psu-diff-water-models/dhbv2.0_40yr_dataset/1980-2020_daily_streamflow_gages` — Zarr store, 7.368 gauges. Arrays: `GAGEID`, `Time`, `Observations`, `dHBV2.0UH_simulation`, `dHBV2.0dMC_simulation`. Atributo: `DrainageArea_km2`.
  - `s3://psu-diff-water-models/dhbv2.0_40yr_dataset/MERIT_flux_states` — ~180k unidades MERIT, variáveis: baseflow, ET, soil moisture, SWE, runoff.
  - `s3://psu-diff-water-models/dhbv2.0_40yr_dataset/dHBV2.0_MERIT_river_network_simulation` — vazão δMC na rede MERIT.
- **Acesso ao Zarr:** `zarr.open_group(S3_PATH, mode='r', storage_options={'anon': True})` com `s3fs` e `zarr<3`.
- **Unidade (do paper, seção 2.2.1):** "qʹb and qb are the simulated streamflows before and after routing, respectively, with units of **mm/day**." Conversão para m³/s via área. **Unidade no Zarr gage-level não confirmada** — pode ser mm/dia ou m³/s. Necessário ler sample + Readme.
- **Treino δHBV2.0 (paper, seção 2.3):** 2.807 GAGES-II stations com >90% de dados 1980-10-01–1995-09-30, gauges within 500 m do MERIT riverline.
- **Avaliação:** 4.997 postos (5.084 onde NWM3.0 disponível, menos 87 excluídos). NSE mediano δHBV2.0UH: 0,683 (todas), 0,519 (não medidas).
- **Verificação e7_01:** 680/911 bacias IWAND no produto (E1a 136/232, E1b 544/679). 231 ausentes enviesadas (< 100 km² e > ~50.000 km²).
- **Licença:** CC BY 4.0 no Zenodo + Penn State Non-Commercial Software License Agreement.

## 5. Script existente: e7_01

`scripts/e7_01_verificar_postos_gagesii_mhpi.py` (508 linhas, lido em sessão anterior):
- Lê `e6_02_lista_final.csv`, extrai IDs numéricos da coluna `estacao` (= posto USGS pareado para E1b).
- Cruza com GAGES-II (`gagesii_site_no_lln.txt`) e Zarr (`GAGEID`).
- Saída: `e7_01_verificacao_postos_20261123.csv` (66 kB).
- Caminhos configuráveis no topo; acessa S3 anonimamente ou lê Zarr local.

## 6. Próximos passos (proposta)

1. **Escrever `qm_00_download_mhpi.py`** — baixa Readme.docx e notebook do Zenodo (REST API ou URL direta) e copia o Zarr gage-level do S3 para `dados/00_brutos/mhpi/`. Registra versão/data/SHA256. Ivan roda no env `dhspf-dados`.
2. **Após download:** ler Readme.docx (stage pelo bridge ou Python) → responder ponto 2.
3. **Escrever `qm_01_montar_serie_mhpi.py`** — extrai do Zarr as séries para as 911 bacias, converte unidade se necessário, monta array `[911, 16071]`, gera tabela de diagnóstico. Responde ponto 3.
4. **Escrever script de inventário MERIT** (ponto 5) — lista o Zarr da rede MERIT no S3, estima volume, tenta cruzar COMID ↔ MERIT reach.
5. **Após pontos 1–3:** diagnóstico `qm_01` (vazão MHPI × observada × LSTM nas 680 bacias), seguido de montagem do pickle derivado e treino.

## 7. Regras de trabalho do usuário (Ivan)

- Respostas em português, didáticas; formato: diagnóstico curto → ação proposta → texto/código → riscos e lacunas.
- Um passo por vez; avançar só após confirmação.
- Decisões metodológicas são do usuário: apresentar opções com prós, contras e recomendação.
- NÃO mova, renomeie nem apague nada sem perguntar antes.
- Nunca sobrescrever dados brutos. Scripts com cabeçalho e caminhos configuráveis no topo.
- Consultar os arquivos reais (dMG, hydrodl2, dhspf, docs do projeto), não a memória.
- Não inventar arquivos, caminhos, resultados, fórmulas, autores ou DOIs; distinguir fato, inferência e o que precisa de verificação.
- Comandos completos para copiar e colar.
- Chave da API do USGS: NUNCA em scripts, logs ou docs; só na variável de ambiente `API_USGS_PAT` do env `dhspf-dados`.
- Prefixo desta frente: `qm_`. Saídas em `modelo/saidas/n_vazao_mhpi/` (a confirmar).
- Após gravar arquivo pelo bridge: SEMPRE conferir o tamanho pela listagem (houve gravações silenciosamente falhas).

## 8. Ambiente

- **PC:** `C:\Users\Ivan\Desktop\HSPF`, env conda `dmgb_cuda` (modelo) e `dhspf-dados` (pipeline/dados). O Claude acessa pelo bridge.
- **CENAPAD-SP lovelace:** usuário i237471, projeto proj1147, raiz `$HOME/projetos/HSPF`, env `dhspf_cenapad`. Claude NÃO acessa o servidor; Ivan transfere por WinSCP e submete com `qsub`.
- **Filas:** `miggpu24h` (MIG, 24 h; em uso pelo vo_07), `umagpu` (GPU inteira, 168 h; em uso pelo B_ham), `miggpu` (168 h, quase sempre cheia), `testegpu` (30 min).
- **Rede do Bash no Claude:** OFF nesta conta. Downloads e acessos S3 precisam de script para o Ivan rodar.
- **dMG** compartilhado com dMGB-SED (`HSPF/modelo/generic_deltamodel-master`).

## 9. Trabalho em andamento nas outras frentes (NÃO mexer)

- **vo_07** (vazão observada + nitrato): treino na `miggpu24h`. Log: `claude/dhspf_log_n_vazao_obs.md`.
- **B_ham** (nmul 16, PET Hamon): treino na `umagpu`. Log: `claude/dhspf_log_fase1_dhspf_iwand.md`.
- **PONTO 1** — PETINP possivelmente 2× alto — decisão PENDENTE (chat do modelo).
- **PONTO 2** — Vazão suspeita bacia idx 703 — NÃO INICIADO.
- **INFORMATIVO** — 43 bacias com NSE NaN — NÃO INICIADO.

## 10. Docs do projeto a consultar

Ler antes de agir:
- `claude/dhspf_decisoes.md` (D1–D34)
- `claude/dhspf_log_n_vazao_mhpi.md` (log desta frente)
- `claude/dhspf_interface_dados_modelo.md` (formato do pickle e mapeamento)
- `claude/dhspf_pipeline_dados.md` (etapas E0–E8)
- `claude/dhspf_verificacao_iwand.md`
- `claude/dhspf_servidor_cenapad.md`

Paper Song et al. 2025 e HSPF User Manual estão nos file uploads do projeto.
