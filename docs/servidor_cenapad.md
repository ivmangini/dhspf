# dHSPF — servidor CENAPAD-SP (lovelace): guia e base para decisões de execução

Criado em 2026-11-14. Fontes: `reconhecimento_lovelace_20261114_1357.txt` (saída de comandos executados pelo usuário no lovelace em 14/11/2026 13:57 −03:00; cópia na Área de Trabalho do PC e no HOME do servidor) e `claude/dhspf_resumo_cenapad_20261114.md`. As filas e nós são **fotografias** daquele instante; limites administrativos (walltime, CPUs, max_run) mudam raramente, ocupação muda o tempo todo.

Substitui, para o HSPF, o `servidor_grupo_HSPF.md` (smallLinux): o acesso ao smallLinux foi perdido em 14/11/2026.

## 1. Acesso e ambiente

| Item | Valor |
|---|---|
| Entrada | `ssh -p 31459 i237471@cenapad.unicamp.br` (frontend, só conexão; senha + código de verificação) → `ssh lovelace` |
| Login node | `lovelace.ada.cenapad.unicamp.br`; AlmaLinux 8.10; AMD EPYC 7282 (16 núcleos), 62 GiB; **sem GPU**; `nproc` = 1 para o usuário. Não rodar treino aqui. |
| Usuário / grupo | `i237471` / `proj1147` |
| HOME | `/home/lovelace/proj/proj1147/i237471` (sistema de arquivos compartilhado de 908 T; `projetos/` ocupava 42 G em 14/11). Sem cota de usuário reportada (`quota -s` sem saída). |
| `/work` | Lustre visto pelos nós de cálculo; `/work/i237471` não existia no login node em 14/11 (cota 0, sem uso). |
| Projeto | `$HOME/projetos/HSPF` (mesma estrutura do PC). No WinSCP aparece como `/lovelace/proj/proj1147/i237471/projetos/`. |
| Ambiente conda | `module load miniconda3` (25.7.0-2) + `conda activate "$HOME/.conda/cenapad_miniconda3/envs/dhspf_cenapad"`. Python 3.12.16, torch 2.14.1+cu126, numpy 2.5.4; dmg 1.3.1.dev0, hydrodl2 1.4.0 e dhspf 0.0.1 editáveis a partir de `projetos/HSPF/modelo/`. Licença do hydrodl2 aceita (`~/.config/hydrodl2/.license_status`). |
| Outro ambiente | `dmgb_cenapad` é do projeto dMGB-SED (não tem `dmg`); não usar no HSPF. |
| Transferência | WinSCP (PC ↔ `projetos/`). |
| Variável de ambiente no login | `OMP_NUM_THREADS=1` e `torch.get_num_threads()` = 1. Nos jobs, definir `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` (e, em CPU, `torch.set_num_threads`) explicitamente. |

## 2. Filas relevantes (limites em 14/11/2026)

| Fila | Recurso por job | Walltime máx. | Rodando por usuário | Observado em 14/11 13:57 | Uso no dHSPF |
|---|---|---|---|---|---|
| `testes` | 2–4 CPUs | 1 h | 2 | vazia | suíte de testes, pre-flight em CPU |
| `testegpu` | 8 CPUs, 30 GB, 1 GPU (MIG) | 0,5 h | 1 (1 no total) | vazia | pre-flight e avaliação (`mode=test`) |
| `miggpu24h` | 8 CPUs, 30 GB, 1 GPU MIG | 24:10 h | 1 (1 no total) | 1 rodando, 0 na fila | treino ≤ 24 h (usada no baseline CAMELS) |
| `miggpu` | 8 CPUs, 30 GB, 1 GPU MIG | 168:10 h | 2 (4 no total) | 2 rodando, 1 na fila, 1 em hold | treino longo em GPU sem dividir em jobs |
| `umagpu` | 16 CPUs, 60 GB, 1 GPU | 168:10 h | 2 (6 no total) | 4 rodando, **24 na fila** | GPU inteira; espera longa |
| `duasgpus` | 32 CPUs, 120 GB, 2 GPUs | 72:10 h | 1 | 1 rodando, 2 na fila | não necessária (treino usa 1 GPU) |
| `par16` | 16 CPUs, 60 GB | 240 h | 4 (68 no total) | 34 rodando, 53 na fila | treino em **CPU** (ver §3) |
| `serial` | 1 CPU, ≤ 10 GB | 240:10 h | 10 | 13 rodando | lento para treino; útil para pós-processamento |
| `feqgpu`, `parfem`, `parfeq` | — | — | — | — | restritas a outros projetos (`proj1147` sem permissão); não usar |

Nós GPU: `adagp01`–`adagp06`. As filas `miggpu*`/`testegpu` usam fatias MIG de A100-PCIE-40GB (vistas: 3g.20gb e 4g.20gb, 19,6 GiB). Nós CPU `adano*`: 128 núcleos, ~490 GB.

## 3. Implicações para decisões futuras (inferências, a confirmar com medição)

1. **Treino do dHBV no IWAND (~1.131 iterações/época, estimativa ~30 min/época, ~50 h para 100 épocas):**
   - `miggpu24h` exige 3 jobs encadeados por checkpoint (como na retomada CAMELS);
   - `miggpu` (168 h) permite um único job, mas a fila tem só 4 fatias no total e já teve espera por "Insufficient amount of resource: Qlist";
   - `umagpu` (168 h, GPU inteira) tinha 24 jobs na fila.
2. **CPU pode ser a melhor opção para o dHSPF.** Medição do chat do modelo (`dhspf_entrega_modelo.md`, §3, no PC): forward+backward de 365 dias foi 3–4× mais rápido em CPU que em GPU, inclusive para o dHBV do hydrodl2. `par16` dá 16 CPUs por 240 h e até 4 jobs simultâneos por usuário (útil para os 5 folds), mas tinha 53 jobs na fila. Para o dHBV, rodar em CPU exige trocar `CudnnLstmModel` por `LstmModel` no config (desvio em relação ao baseline CAMELS, a registrar).
3. **Antes de escolher fila para o IWAND:** medir em `testes` (CPU, 4 núcleos, 1 h) e `testegpu` o tempo por iteração do pre-flight (`scripts/f0b_01_preflight_dhbv_iwand.py`), e comparar.
4. Toda submissão: `qsub` com `-q`, `-l walltime`, `-j oe -o <log>`; script com `trap` de `CODIGO_FINAL`, verificação de saídas e SHA256 das entradas (padrão do job 1039485 e do `f0_03_teste_ep100_cenapad.pbs`).
5. Não executar `module`/`conda` no frontend; não rodar treino no login node.

## 4. Histórico de jobs do HSPF no CENAPAD

| Job | Fila | Finalidade | Resultado |
|---|---|---|---|
| 1039462 | testes | suíte dHSPF (167 testes) | aprovada, 7,4 min |
| 1039463 | testegpu | avaliação dHBV CAMELS época 50 | NSE 0,7344 |
| 1039467 | umagpu | retomada 55→100 | não iniciou (fila); excluído |
| 1039475 | miggpu | retomada 55→100 | não iniciou (Qlist); excluído |
| 1039485 | miggpu24h | retomada 55→100 | concluída, 8h41 |
| 1039557 | testegpu | avaliação época 100 | NSE 0,7414 (baseline oficial, D22) |
