#!/bin/bash
# =============================================================================
# vo_16_avaliacao_folds_testegpu.sh — Projeto dHSPF, frente vazão observada (2026-12-01)
# Avalia automaticamente, na fila testegpu, os folds do PUB de um experimento já
# treinado (vo_08_teste_hspf_qobs_cenapad.pbs com FOLD=k), um fold por vez.
# Roda no nó de login do lovelace, em segundo plano (nohup). NÃO treina nada: só
# chama qstat/qsub a cada ESPERA segundos.
#
# Para cada fold da lista FOLDS:
#   1. pula o fold se o log da avaliação já tiver AVALIACAO_CONCLUIDA;
#   2. espera o checkpoint ${CKPT}_ep${EPOCA}.pt existir (assim o fold 4, ainda em
#      treino pela cadeia vo_11, é avaliado sozinho quando o treino terminar);
#   3. submete a avaliação; se a fila recusar (limite de 2 jobs por usuário),
#      tenta de novo a cada ESPERA segundos;
#   4. espera o job sair da fila e confere AVALIACAO_CONCLUIDA no log;
#   5. copia a linha "FOLD k (...)" do log para o resumo (RESUMO).
# Se uma avaliação falhar, registra e passa para o próximo fold (não para tudo).
# Não cancela nada e não apaga nada.
#
# Variáveis (passar no ambiente): PREFIXO (ex.: A2_nse_f), CONFIG, FOLDS (ex.: "2 3 4"),
#   EPOCA (padrão 100), CKPT (padrão hspfqobs), ESPERA (s; padrão 300).
# Uso (no lovelace):
#   cd ~/projetos/HSPF
#   nohup env PREFIXO=A2_nse_f CONFIG=config_dhspf_qobs_iwand_a2_nse FOLDS="2 3 4" \
#         bash scripts/vo_16_avaliacao_folds_testegpu.sh > docs/logs/vo_16_aval_A2_nse.log 2>&1 &
#   tail -n 20 docs/logs/vo_16_aval_A2_nse.log
# Parar: kill <PID mostrado na 1ª linha do log>  (o job já na fila segue)
# =============================================================================
set -u
RAIZ="${RAIZ:-$HOME/projetos/HSPF}"
PREFIXO="${PREFIXO:?defina PREFIXO (ex.: A2_nse_f)}"
CONFIG="${CONFIG:?defina CONFIG}"
FOLDS="${FOLDS:?defina FOLDS (ex.: \"2 3 4\")}"
EPOCA="${EPOCA:-100}"
CKPT="${CKPT:-hspfqobs}"
ESPERA="${ESPERA:-300}"
S="$RAIZ/scripts/vo_08_teste_hspf_qobs_cenapad.pbs"
L="$RAIZ/docs/logs"
RESUMO="$L/vo_16_resumo_${PREFIXO}.txt"

echo "PID=$$ PREFIXO=$PREFIXO CONFIG=$CONFIG FOLDS=$FOLDS EPOCA=$EPOCA $(date -Iseconds)"
[ -f "$S" ] || { echo "ERRO: $S não existe"; exit 2; }

for k in $FOLDS; do
    EXP="${PREFIXO}${k}"
    LOGA="$L/vo_08_teste_${EXP}_ep${EPOCA}.log"
    CK="$RAIZ/modelo/saidas/n_vazao_obs/vo_07_${EXP}/model/${CKPT}_ep${EPOCA}.pt"
    if grep -q AVALIACAO_CONCLUIDA "$LOGA" 2>/dev/null; then
        echo "fold $k já avaliado; pulando"; continue
    fi
    until [ -f "$CK" ]; do
        echo "fold $k: aguardando $CK; $(date -Iseconds)"; sleep "$ESPERA"
    done
    until J=$(qsub -q testegpu -N "t_${EXP:0:8}" -l walltime=00:30:00 -j oe \
               -v "EXP=$EXP,EPOCA=$EPOCA,CONFIG=$CONFIG,CKPT=$CKPT,FOLD=$k" -o "$LOGA" "$S" 2>&1); do
        echo "fold $k: qsub recusado ($J); nova tentativa em ${ESPERA}s; $(date -Iseconds)"; sleep "$ESPERA"
    done
    echo "fold $k: avaliação $J submetida; $(date -Iseconds)"
    while qstat "$J" >/dev/null 2>&1; do sleep "$ESPERA"; done
    sleep 30   # o PBS grava o log -o só no fim do job
    if grep -q AVALIACAO_CONCLUIDA "$LOGA" 2>/dev/null; then
        LINHA=$(grep -h "^FOLD" "$LOGA" | tail -1)
        echo "fold $k concluído: $LINHA"
        echo "$EXP | $LINHA" >> "$RESUMO"
    else
        echo "fold $k: FALHOU (sem AVALIACAO_CONCLUIDA em $LOGA); seguindo para o próximo; $(date -Iseconds)"
    fi
done
echo "AVALIACOES_CONCLUIDAS; resumo em $RESUMO; $(date -Iseconds)"
