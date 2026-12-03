#!/bin/bash
# =============================================================================
# vo_13_pub_lstm_cenapad.sh — Projeto dHSPF, frente vazão observada (2026-11-28)
# Teste espacial (PUB; folds da D17) por máscara do alvo: treina a LSTM pura de NO3
# 5 vezes (EXP=LSTM_f0..LSTM_f4), cada uma sem o NO3 das bacias de um fold no
# treino, e avalia cada uma em 2008–2017 (vo_08 com FOLD=k).
# Roda no nó de login com nohup; usa a fila testegpu, um fold de cada vez:
#   treino: vo_11_cadeia_testegpu.sh (2 blocos de 50 épocas, ~17 min cada);
#   avaliação: 1 job vo_08 (~1 min), submetido depois que o treino do fold termina.
# Para se qualquer etapa falhar. Não apaga nada.
# Uso:
#   cd ~/projetos/HSPF
#   nohup bash scripts/vo_13_pub_lstm_cenapad.sh > docs/logs/vo_13_pub_lstm.log 2>&1 &
# Variáveis opcionais: FOLDS (padrão "0 1 2 3 4"), EPOCAS (100), PASSO (50),
#   PREFIXO (LSTM_f), CONFIG (config_lstm_no3_iwand), CKPT (cudnnlstmmodel), NMUL (none),
#   SEED (semente; vazio = a do config; 2026-12-01). Serve também para o A2:
#   CONFIG=config_dhspf_qobs_iwand_a2_nse_vec CKPT=hspfqobs NMUL=4.
# =============================================================================
set -u
RAIZ="${RAIZ:-$HOME/projetos/HSPF}"
FOLDS="${FOLDS:-0 1 2 3 4}"; EPOCAS="${EPOCAS:-100}"; PASSO="${PASSO:-50}"
PREFIXO="${PREFIXO:-LSTM_f}"; CONFIG="${CONFIG:-config_lstm_no3_iwand}"
CKPT="${CKPT:-cudnnlstmmodel}"; NMUL="${NMUL:-none}"; SEED="${SEED:-}"
L="$RAIZ/docs/logs"; cd "$RAIZ" || exit 2
echo "PID=$$ FOLDS=$FOLDS EPOCAS=$EPOCAS PASSO=$PASSO PREFIXO=$PREFIXO CONFIG=$CONFIG SEED=${SEED:-config} $(date -Iseconds)"
for k in $FOLDS; do
    EXP="${PREFIXO}${k}"
    echo "=== fold $k: treino $EXP; $(date -Iseconds)"
    env EXP="$EXP" CONFIG="$CONFIG" CKPT="$CKPT" NMUL="$NMUL" FOLD="$k" SEED="$SEED" INICIO=0 FIM="$EPOCAS" PASSO="$PASSO" \
        bash scripts/vo_11_cadeia_testegpu.sh > "$L/vo_11_cadeia_${EXP}.log" 2>&1
    if ! grep -q "CADEIA_CONCLUIDA" "$L/vo_11_cadeia_${EXP}.log"; then
        echo "PARADO: treino do fold $k falhou (ver $L/vo_11_cadeia_${EXP}.log)"; exit 3
    fi
    until J=$(qsub -q testegpu -N "t_${EXP}" -l walltime=00:30:00 -j oe \
            -v "EXP=$EXP,EPOCA=$EPOCAS,CONFIG=$CONFIG,CKPT=$CKPT,FOLD=$k" \
            -o "$L/vo_08_teste_${EXP}_ep${EPOCAS}.log" scripts/vo_08_teste_hspf_qobs_cenapad.pbs); do
        echo "qsub da avaliação recusado; nova tentativa em 300 s"; sleep 300
    done
    echo "avaliação $J submetida; $(date -Iseconds)"
    while qstat "$J" >/dev/null 2>&1; do sleep 120; done
    if ! grep -q "AVALIACAO_CONCLUIDA" "$L/vo_08_teste_${EXP}_ep${EPOCAS}.log"; then
        echo "PARADO: avaliação do fold $k falhou"; exit 3
    fi
    grep "^FOLD" "$L/vo_08_teste_${EXP}_ep${EPOCAS}.log"
done
echo "PUB_CONCLUIDO; $(date -Iseconds)"
