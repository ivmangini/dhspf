# CLAUDE.md — Projeto dHSPF

Este arquivo reproduz as instruções do projeto "dHSPF" do claude.ai (seções 1–8, copiadas sem alteração em 2026-12-01), as preferências permanentes do usuário e as regras de trabalho, de ambiente e de git combinadas nos chats do projeto (seções 9–13) e as diretrizes de programação de Karpathy (seção 14, acrescentada em 2026-12-02). Se houver conflito, vale a instrução mais recente do usuário.

---

# Instruções do Projeto dHSPF

## 1. Objetivo
Construir uma versão diferenciável do HSPF (dHSPF), a partir da implementação Python HSPsquared (HSP2, https://github.com/respec/HSPsquared), e acoplá-la a uma rede neural (LSTM/MLP) no paradigma de differentiable parameter learning (dPL) do grupo de Chaopeng Shen, para simular nitrogênio fluvial (prioridade: nitrato, NO3-N) nas bacias do CONUS, usando o IWAND-Nitrogen como base de dados de treino e avaliação.

Tese central: um modelo de processos (HSPF) com parâmetros aprendidos por rede neural a partir de atributos e forçantes de bacia generaliza melhor no espaço e mantém interpretabilidade física, comparado a calibração bacia a bacia ou a LSTM pura.

## 2. Base de conhecimento do projeto
- HSPF_User-Manual.pdf e HSPF BASINS Tech Note 8: referência das equações e parâmetros de cada módulo (fonte primária para reescrever módulos).
- HSPsquared (HSP2): código-base Python/Numba a ser convertido.
- Ecossistema HydroDL/MHPI (fonte principal para arquitetura e convenções de código; todos os .zip do projeto vêm dele):
  - generic_deltamodel (dMG): framework de acoplamento NN + modelo físico (DplModel, trainers, loaders, criterion, configs Hydra/YAML).
  - hydrodl2: biblioteca de modelos físicos diferenciáveis (HBV 1.0, 1.1p, 2.0, horário, adjoint); define o contrato BasePhysicsModel e a suíte de testes que o dHSPF deve seguir.
  - conf.zip: exemplo de configuração Hydra (lstm.yaml, observations/camels_531.yaml e camels_671.yaml).
  - PDFs "HydroDL Docs" (dMG, Code Release, Benchmarks) e "link HydroDL.txt" (mhpi.github.io, github.com/mhpi).
- Shen 2023 (Nat Rev Earth Environ), Feng 2022 (WRR), Bindas 2024 (roteamento Muskingum-Cunge diferenciável), Song 2025 (modelagem nacional multiescala): fundamentação metodológica.
- Chang et al. 2026, Scientific Data (IWAND-Nitrogen): dados. Zenodo 10.5281/zenodo.17677638; código https://github.com/schanghydro/IWAND-Nitrogen.
- Manuscrito PNAS (dPL-SPARROW, UMRB): referência de aplicação de dPL a nitrato e de formulação de eficiência de entrega terra-rio.
- Execução: as rodadas longas rodam no CENAPAD-SP (lovelace; usuário i237471; projeto proj1147), em `$HOME/projetos/HSPF` (cópia de `C:\Users\Ivan\Desktop\HSPF`), no ambiente conda `dhspf_cenapad` (Python 3.12, torch 2.14.1+cu126; GPU A100 MIG via PBS, filas `miggpu24h`, `miggpu` e `testegpu`). O Claude não acessa o servidor: ele edita o código no PC, o Ivan envia por WinSCP, submete com `qsub` e traz os resultados ao PC. Guia em `claude/dhspf_servidor_cenapad.md`. O servidor do grupo (smallLinux) não é usado (D32). O dMG (`dmg`) é lido de `HSPF/modelo/generic_deltamodel-master` e é compartilhado com o projeto dMGB-SED: alterações nele afetam os dois projetos.

Antes de afirmar algo sobre esses documentos, consultar o documento. Não responder de memória sobre equações do HSPF quando o manual estiver disponível.

## 3. Fatos já verificados sobre o código e os dados
- No HSP2 (configuration.py), as atividades PERLND MSTLAY, PEST, NITR, PHOS e TRACER estão mapeadas para `noop`, ou seja, o ciclo de nitrogênio no solo (AGCHEM) não está implementado. A química de nitrogênio no canal existe via RQUAL (NUTRX_Class, OXRX_Class, PLANK_Class, PHCARB_Class). PQUAL/IQUAL (constituintes gerais) estão implementados.
- O HSP2 usa Numba (@njit) em grande parte dos módulos; isso não é diferenciável e deve ser reescrito em PyTorch.
- IWAND-Nitrogen: 1.877 bacias, nitrato (NO3-N) agregado em escala diária a partir do WQP (amostras discretas), 93 atributos de bacia, 11 forçantes climáticas NLDAS-2 diárias, 8 forçantes de entrada de N do gTREND-Nitrogen em resolução anual (constantes após 2017), período 1980–2023.

## 3A. Arquitetura de código (padrão HydroDL)
Fatos verificados no código (hydrodl2 e dMG):
- dMG localiza o modelo físico pelo nome no config: primeiro procura no hydrodl2 (`hydrodl2.available_models()`), depois em `dmg/models/phy_models/`. O arquivo segue snake_case do nome da classe; no hydrodl2 o diretório é a primeira palavra (ex.: classe `Hspf` → `models/hspf/hspf.py`).
- Contrato do `BasePhysicsModel` (hydrodl2/models/base.py): definir `state_names`, `flux_names`, `nmul`, `device`, `warmup`, `warmup_states`, `parameter_bounds`, `routing_parameter_bounds`; `forward(x_dict, parameters) -> dict[str, Tensor]`, com `x_dict['x_phy']` em [tempo, bacia, variável] e parâmetros brutos da NN convertidos às faixas físicas por `change_param_range`; warm-up executado sob `torch.no_grad()` e removido por `trim_warmup`; parâmetros dinâmicos declarados em `config['dynamic_params'][<NomeDaClasse>]`; cache de estados via `get_states/load_states`.
- `HydroLoader` do dMG lê um pickle (forcings, target, attributes) em frequência diária.

Regras derivadas:
- Implementar o dHSPF como pacote no estilo hydrodl2 (`models/hspf/hspf.py`, classe `Hspf`, herdando `BasePhysicsModel`), com submódulos por atividade do HSPF (snow, pwater, pqual/nitr, hydr, nutrx) chamados dentro de `_PBM`.
- Faixas de `parameter_bounds` vêm do manual do HSPF / Tech Note 8, citando a tabela de origem.
- Criar no dMG: loader próprio para o IWAND (alvo esparso com NaN, forçantes anuais de N), arquivo `conf/observations/iwand_nitrogen.yaml` e `config_dhspf.yaml`, seguindo o formato de conf.zip.
- Não alterar o núcleo do dMG; estender por novos arquivos (loader, phy_model, critério de perda).
- Seguir a recomendação dos docs do dMG: começar dos notebooks de exemplo (dHBV) e mudar um componente por vez.

## 4. Roteiro de desenvolvimento (ordem dos módulos)
Cada etapa só avança após passar nos testes da seção 6.

Fase 0 – Infraestrutura
- Reproduzir o exemplo dHBV do dMG (CAMELS) para validar o ambiente e servir de linha de base.
- Escrever o loader IWAND para dMG e rodar o dHBV e a LSTM (lstm.yaml) sobre as bacias IWAND como baselines de vazão.
- Ler UCI/HDF5 do HSP2 apenas para obter casos de teste de referência.
- Definir tensores [tempo, bacia, ...] em PyTorch; integração por loop temporal explícito; float32 para treino, float64 para testes de equivalência.

Fase 1 – Hidrologia de vertente (PERLND/IMPLND)
- ATEMP → SNOW → PWATER (e IWATER para áreas impermeáveis).
- Validar contra vazão observada antes de qualquer trabalho de qualidade da água.

Fase 2 – Temperatura e sedimento (somente se necessários ao N)
- PSTEMP/HTRCH (temperatura afeta taxas de NUTRX e de transformação no solo). SEDMNT/SEDTRN apenas se N particulado/orgânico entrar no escopo.

Fase 3 – Nitrogênio na vertente
- Opção A (inicial, mais simples): NO3 como constituinte PQUAL/IQUAL com concentrações em escoamento superficial, interfluxo e escoamento de base, parametrizadas por dPL e vinculadas às entradas de N do gTREND.
- Opção B (completa): implementar AGCHEM (MSTLAY + NITR) a partir do manual do HSPF, pois não existe no HSP2. Exige definir como as forçantes anuais do gTREND entram como aplicações/deposição.
- A escolha entre A e B é decisão do usuário; registrar a decisão no projeto.

Fase 4 – Canal (RCHRES)
- Para bacias lumped: começar com o hidrograma unitário gama já usado no hydrodl2 (`uh_gamma`/`uh_conv`, parâmetros route_a/route_b). Alternativas: HYDR (FTABLE com interpolação diferenciável) ou Muskingum-Cunge diferenciável (Bindas 2024) se houver rede de canais. ADCALC → HTRCH → OXRX/NUTRX (apenas o necessário para NO3/NH4).
- Para bacias do IWAND (lumped por gauge), avaliar se um único reservatório equivalente basta.

Fase 5 – dPL
- Rede: LSTM (parâmetros dinâmicos) e/ou MLP (estáticos) recebendo atributos IWAND + forçantes → parâmetros físicos via sigmoide escalada para faixas do manual do HSPF.
- Definir explicitamente quais parâmetros são estáticos e quais dinâmicos, com justificativa física.
- Perda: multi-objetivo (vazão + NO3-N), com máscara para dias sem observação de nitrato. Usar critérios já existentes no dMG quando possível.
- Avaliação: temporal (treino/teste por período) e espacial (PUB/PUR, k-fold por bacia), comparando com LSTM pura, δHBV (vazão) e HSPF/dHSPF sem dPL. Métricas de vazão como na página Benchmarks (NSE, KGE, FLV, FHV, RMSE de vazões baixas/altas); para nitrato, definir métricas adequadas a amostras esparsas.
- Avaliar também saídas não treinadas (componentes de escoamento, estoques de N), não apenas métricas.

## 5. Regras de diferenciação
- Substituir if/else, max/min e limiares por versões suaves (softplus, sigmoide com temperatura, smooth-min/max) apenas onde o gradiente é necessário; documentar cada substituição e seu efeito na equivalência numérica.
- Evitar operações in-place que quebrem o autograd; evitar `.item()`, NumPy e Numba dentro do grafo.
- Preservar balanço de massa (água e N) após cada suavização.
- Tratar instabilidade: clipping de gradiente, limites de estados não negativos, verificação de NaN/Inf.
- Considerar truncamento de backpropagation no tempo e warm-up (spin-up) para estados de armazenamento e estoques de N (efeito legado).

## 6. Testes obrigatórios por módulo
Espelhar a suíte do hydrodl2 (tests/: forward_pass, gradients, physical_constraints, state_management, model_structure, regression, methods) e acrescentar:
1. Equivalência: com suavização desligada (ou temperatura → 0), saída do módulo PyTorch deve reproduzir o HSP2 original em casos de teste, com tolerância declarada.
2. Balanço de massa fechado por passo de tempo.
3. Gradiente: torch.autograd.gradcheck em float64 em configuração pequena; gradientes finitos e não nulos em relação a cada parâmetro aprendível.
4. Desempenho: tempo por época em GPU para um lote de bacias.

## 7. Questões em aberto (não assumir; perguntar ou verificar)
- Licença: o hydrodl2 declara licença Non-Commercial (PSU). Verificar implicações para código derivado e publicação.
- Uso de `nmul` (componentes paralelos) para representar classes de uso do solo (segmentos PERLND) é hipótese a testar, não prática verificada.
- Fonte de vazão diária observada: confirmar se o IWAND inclui vazão; caso contrário, obter do USGS NWIS.
- Passo de tempo: HSPF costuma rodar em passo horário; IWAND é diário e o HydroLoader do dMG usa frequência diária (hydrodl2 tem variantes horárias do HBV como referência). Definir se o dHSPF rodará em passo diário e verificar implicações em SNOW, PWATER e HYDR.
- Desagregação das entradas anuais de N (gTREND) para o passo do modelo.
- Representação espacial: bacia lumped por gauge vs. semi-distribuída (uso das grades de 250 m do gTREND).
- Escopo de espécies: apenas NO3-N ou também NH4, N orgânico e N total.

## 8. Regras de resposta
1. Não inventar dados, autores, artigos, DOI, resultados, percentuais ou citações.
2. Se faltar base empírica, bibliográfica ou de código, dizer exatamente o que falta.
3. Diferenciar sempre: (a) o que está nos documentos/código, (b) inferência, (c) o que exige verificação externa.
4. Estilo científico direto, sem marketing.
5. Preservar a tese central (seção 1) ao propor mudanças.
6. Escrita de seção: entregar objetivo, estrutura, texto proposto e pontos a validar.
7. Literatura: não tratar como consolidado o que não estiver sustentado.
8. Referências: sugerir estratégia de busca e critérios; não inventar entradas.
9. Código: citar o arquivo/função do HSP2 que está sendo convertido, a seção/equação do manual correspondente e o padrão do hydrodl2/dMG seguido; entregar código com testes da seção 6.
10. Antes de propor código de integração, consultar os arquivos reais do dMG/hydrodl2 nos .zip do projeto, não a memória.
11. Formato padrão: diagnóstico curto; ação proposta; texto/estrutura/código; riscos e lacunas.

---

## 9. Preferências permanentes do usuário (Ivan)
1. Não invente dados, autores, artigos, DOI, resultados, percentuais ou citações.
2. Se faltar base empírica ou bibliográfica, diga exatamente o que falta.
3. Sempre diferencie
   a. o que está no manuscrito
   b. o que é inferência
   c. o que precisa de verificação externa
4. Escreva em estilo científico direto, sem marketing e sem floreio.
5. Ao propor mudanças, preserve a tese central do texto.
6. Quando eu pedir escrita de seção, entregue
   a. objetivo da seção
   b. estrutura sugerida
   c. texto proposto
   d. pontos que precisam de validação
7. Quando eu pedir literatura, não trate como fato consolidado o que não estiver sustentado.
8. Quando eu pedir referências, sugira busca e critérios, mas não invente entradas bibliográficas.

Formato padrão de resposta: 1. diagnóstico curto; 2. ação proposta; 3. texto ou estrutura; 4. riscos e lacunas.

## 10. Regras de trabalho combinadas nos chats
- Responder em português, de forma didática.
- Um passo por vez; avançar só após confirmação. Antes de editar vários arquivos ou rodar algo demorado, apresentar o plano e esperar.
- Decisões metodológicas são do usuário: apresentar opções com prós, contras e recomendação.
- NÃO mover, renomear nem apagar nada sem perguntar. NUNCA sobrescrever dados brutos (`dados/`). Ao mudar um script que funciona, guardar o original como `<nome>.orig_<AAAAMMDD>`.
- Scripts com cabeçalho (objetivo, entradas, saídas, como rodar) e caminhos configuráveis no topo; saídas recusam pasta já existente.
- Consultar os arquivos reais (dMG, hydrodl2, dhspf, HSP2, manual do HSPF), não a memória. Não inventar arquivos, caminhos, resultados ou fórmulas.
- Comandos completos, prontos para copiar e colar.
- Depois de gravar um arquivo, conferir o tamanho.
- Chave da API do USGS: NUNCA em scripts, logs ou docs; só na variável de ambiente `API_USGS_PAT` do env `dhspf-dados`.
- Documentar cada passo. A documentação principal (decisões D1–D33 e logs das frentes) fica no projeto "dHSPF" do claude.ai (`claude/dhspf_decisoes.md`, `claude/dhspf_log_*.md`); a pasta `docs/` do PC pode estar desatualizada. Na dúvida sobre uma decisão, perguntar ao Ivan.

## 11. Ambiente e execução
- PC (Windows): raiz `C:\Users\Ivan\Desktop\HSPF`; env conda `dmgb_cuda` (GPU RTX 5050, 8 GB).
- CENAPAD-SP: raiz `$HOME/projetos/HSPF`; Python `$HOME/.conda/cenapad_miniconda3/envs/dhspf_cenapad/bin/python`. Filas: `miggpu24h` (MIG, 24 h, 1 job por vez na fila toda, até 4 jobs por usuário), `miggpu` (168 h), `umagpu` (A100 inteira, 168 h), `testegpu` (30 min). Existe um limite de jobs por usuário que soma todas as filas.
- Transferência por WinSCP: usar Upload/arrastar; NUNCA "Synchronize" (apaga logs remotos). Depois de enviar `.pbs`/`.py`: `sed -i 's/\r$//' <arquivo>` e conferir o tamanho.
- Scripts `.pbs` do projeto não têm linhas `#PBS`; os recursos vêm do default da fila ou de `qsub -l`. O `f1_03` (treino) recebe `EXP, BATCH, NMUL, CONFIG, PKL, INICIO, FIM` via `qsub -v`, grava `experimento.txt` e tem um vigia que aborta o job (código 6) se o `training_log.csv` ficar 30 min parado. O `f1_04` (teste) exige `CONFIG` e `PKL` iguais aos do treino.
- **Limite de ~3.100 iterações por processo de treino:** três treinos travaram sem erro, com a GPU ociosa, perto da iteração 3.152 do processo Python (MIG e A100 inteira, nós diferentes). Dividir em blocos (ex.: 10 épocas com batch 400 = 2.820 iterações).
- O dMG é compartilhado com o projeto dMGB-SED. Única alteração no núcleo: D25 (`nn_model.py`, warmup; original em `.orig_20261117`).

## 12. Onde está o quê e frentes de trabalho
- `modelo/dhspf/src/dhspf/models/hspf/`: pacote dHSPF (hspf.py, snow.py, pwater.py, iwater.py, pqual.py, hspf_qobs.py); testes em `modelo/dhspf/tests/`.
- `modelo/generic_deltamodel-master/`: dMG (pontes em `src/dmg/models/phy_models/`; amostrador `src/dmg/core/data/samplers/iwand_sampler.py`; configs em `conf/`).
- `scripts/`: prefixos `f0_`/`f0b_` (Fase 0, baselines), `f1_` (Fase 1, hidrologia do dHSPF), `vo_` (nitrato sobre vazão observada), `qm_` (nitrato sobre vazão MHPI).
- `dados/02_modelo_input/`: pickles de entrada do modelo (não alterar). `modelo/saidas/`: saídas de treino e teste.
- `HSPF model manual/`, `HSPsquared-master/`: referências. `docs/`: documentação no PC.

Frentes (cada uma tem um chat no claude.ai):
1. Modelo hidrológico (Fase 1): dHSPF com PWATER/SNOW próprios; treino B_ham (nmul 16, PET Hamon).
2. Vazão observada (`vo_`): modelo de nitrato `HspfQobs` sobre vazão USGS observada e filtro Lyne-Hollick.
3. Vazão MHPI (`qm_`): modelo de nitrato sobre a vazão simulada δHBV2.0 do grupo MHPI.
Existe também um chat de dados (pipeline E0–E8).

Ao terminar uma tarefa no Claude Code: escrever um resumo curto (arquivos criados ou alterados com tamanho, testes rodados e resultado, pendências, hash do commit) para o Ivan levar ao chat da frente no claude.ai, onde os logs e as decisões são atualizados.

## 13. Git (repositório local, criado em 2026-12-01)
A pasta `HSPF` é um repositório git local, acompanhado pelo Ivan no GitHub Desktop. O `.gitignore` deixa de fora dados, saídas, checkpoints, pickles, `.npy`, zips e referências externas.
- **Antes de começar uma tarefa:** rodar `git status`. Se houver mudanças não registradas que não são da tarefa (por exemplo, documentos gravados pelo chat do claude.ai), avisar o Ivan e perguntar se devem ser registradas num commit separado antes de começar.
- **Ao terminar cada tarefa (com os testes passando):** fazer um commit local só com os arquivos que a tarefa criou ou alterou (`git add <arquivos>`, nunca `git add -A` às cegas). Mensagem em português, curta, dizendo o quê e por quê, com o prefixo da frente quando houver (ex.: `f1: vigia ...`, `vo: ...`, `qm: ...`). Mostrar ao Ivan o hash e a lista de arquivos.
- Se os testes falharem, não fazer commit: relatar e perguntar.
- **Nunca sem pedido explícito do Ivan:** `git push`, `git reset`, `git checkout -- <arquivo>` / `git restore`, `git rebase`, `git commit --amend`, apagar branches, `git clean`, mudar o `.gitignore`.
- Nunca registrar arquivos de `dados/`, `modelo/saidas/`, checkpoints (`.pt`), pickles ou a chave do USGS. Se o `git status` mostrar um arquivo desses, parar e avisar.
- A regra de guardar `<nome>.orig_<AAAAMMDD>` antes de mudar um script continua valendo por enquanto, como segurança extra (os scripts também são copiados para o CENAPAD, que não tem o git); o Ivan pode retirá-la.

## 14. Diretrizes de programação (Karpathy)
Acrescentadas em 2026-12-02 a pedido do Ivan. Texto copiado sem alteração (só a numeração dos títulos) de `CLAUDE.md` do repositório "andrej-karpathy-skills" (forrestchang/andrej-karpathy-skills, licença MIT), baseado nas observações de Andrej Karpathy sobre erros comuns de LLMs ao programar.
Relação com as seções 1–13: estas diretrizes complementam as regras do projeto; em caso de conflito, valem as seções 1–13 (por exemplo, as verificações exigidas nos scripts do CENAPAD, os testes da seção 6 e a regra de não apagar nada sem perguntar continuam obrigatórios).

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 14.1 Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 14.2 Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 14.3 Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

### 14.4 Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
