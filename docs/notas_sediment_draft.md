# dHSPF — Notas sobre o `Sediment_draft.pdf` (dSED) para uso nas Fases 2, 3 e 5

Registro: 2026-11-15. Fonte: `Sediment_draft.pdf` (arquivo do projeto). Rascunho não revisado por pares; números preliminares (há marcadores "xxxx"). Autoria e permissão de citação/reuso não informadas no PDF (a confirmar pelo usuário).

## Conteúdo do draft (o que está no documento)
- dSED: modelo diferenciável inspirado no HSPF (SEDMNT para área permeável; SOLIDS para impermeável), passo diário (Δt = 24 h), 377 bacias USGS do CONUS (dados de Song et al. 2024), SSC 1980–2019.
- Duas versões: dSED-DySDR (sediment delivery ratio variável no tempo, por LSTM; 10 parâmetros de superfície estáticos por MLP a partir de 30 atributos) e dSED-StaSDR (SDR constante por bacia, na saída do MLP). Baseline: LSTM.
- Entradas: forçantes Daymet, vazão observada (lacunas preenchidas com a LSTM de Ouyang et al. 2021), 30 atributos (29 GAGES-II + índice de concentração da precipitação, PCI), fração impermeável do NLCD 2006.
- Testes: temporal (80/20 das observações de cada posto, em ordem cronológica) e PUB (10 folds estratificados pela SSC média).
- Resultados (draft): temporal NSE mediano 0,427 (DySDR), 0,413 (LSTM), 0,189 (StaSDR); KGE 0,433 / 0,438 / 0,160. PUB NSE 0,198 / 0,189 / 0,063; KGE 0,195 / 0,135 / −0,022.
- Perda do dSED: 0,5·L_raw + 0,5·L_log, erros quadráticos normalizados pelo desvio padrão do alvo de treino em cada bacia (+0,1), raw e em ln(SSC+1), só em dias observados (máscara).
- Fluxos internos comparados com produtos externos não usados no treino: RUSLE (EnviroAtlas, exportação de área permeável), SPARROW regional 2012 e cargas de monitoramento USGS 2000–2014 (rendimento no exutório). Interpretado como coerência de magnitude e padrão, não validação independente.
- Termos desligados: KGER = 0 (scour), VSIVFG = 0, SMPF = 1.
- Comentários de revisão no PDF (marcados "CS"): pedir ablação em vez de ressalvas; dar contexto com modelos tradicionais; reportar por região, não só mediana nacional; atenção a vazamento de informação na validação externa; notação de parâmetros dinâmicos de Feng 2022; δ grego no nome.

## Uso proposto no dHSPF (inferência)
1. Desenho experimental do artigo dHSPF-N: as 3 perguntas do draft (paridade temporal com LSTM; PUB; consistência dos fluxos internos com produtos externos) se aplicam ao NO3. Compatível com D16-rev (temporal) e D17 (espacial).
2. Fase 3 (Opção A, PQUAL/IQUAL lumped): prever um termo de entrega/retenção terra→exutório para N e testar a versão dinâmica (LSTM) contra a estática (MLP) como ablação. No draft, o fator estático foi muito pior e compensava processos de canal ausentes. Relacionar com a eficiência de entrega do manuscrito PNAS (dPL-SPARROW).
3. Fase 5 (perda para alvo esparso): candidata para NO3 = perda do dSED (raw + log, normalizada por bacia, com máscara). Decisão do usuário.
4. IMPLND/IWATER: fração impermeável do NLCD (o IWAND não tem; ver `claude/dhspf_interface_dados_modelo.md`).
5. Passo diário: precedente de equações do HSPF (SEDMNT/SOLIDS) em Δt = 24 h. Não cobre SNOW/PWATER/HYDR.
6. Validação de fluxos internos de N: os relatórios SPARROW regionais 2012 citados no draft cobrem também nitrogênio; candidatos para o rendimento de N no exutório. Balanço do gTREND (SURPLUS) para o lado da vertente.
7. Planejar o artigo com os pontos dos comentários "CS" desde o início (ablações, contexto com modelos tradicionais, resultados por região).

## A verificar
- Como o SURO (escoamento superficial) foi obtido no dSED; o draft não diz (no dHSPF virá do PWATER).
- Tratamento diferenciável de `min()` e dos indicadores 0/1 (seco, acumulação); o draft não descreve. Regra do projeto (seção 5): documentar cada suavização.
- Se o código do dSED é o do projeto dMGB-SED (mesmo dMG do dHSPF). Se for, o SEDMNT/SOLIDS diferenciável poderia ser reaproveitado na Fase 2 (só se N particulado entrar no escopo).
- Autoria e permissão de citação/reuso.

## Limites
- Sedimento ≠ nitrato: o NO3 é dominado por interfluxo e fluxo de base, não por lavagem superficial. As lições sobre o fator de entrega são analogia, não evidência para N.
- Não citar números do draft como resultado consolidado.
