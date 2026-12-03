#!/bin/bash
# =============================================================================
# vo_11_cadeia_testegpu.sh — Projeto dHSPF, frente vazão observada (2026-11-28)
# Submete em sequência os blocos de treino de um experimento na fila testegpu,
# respeitando o limite da fila (max_queued por usuário = 2; walltime 30 min).
# Roda no nó de login do lovelace, em segundo plano (nohup). NÃO treina nada: só
# chama qstat/qsub a cada ESPERA segundos. Cada bloco é um job normal do
# scripts/vo_07_treino_hspf_qobs_cenapad.pbs (retomada por checkpoint).
#
# Regras:
#   - mantém no máximo 2 jobs desta cadeia na fila; o próximo bloco depende do
#     anterior (afterok);
#   - antes de submeter um bloco, exige que o log do bloco anterior já concluído
#     tenha "CODIGO_FINAL=0"; se algum bloco falhar, PARA e registra o motivo;
#   - não cancela nada e não apaga nada.
#
# Variáveis (editar abaixo ou passar no ambiente):
#   EXP, CONFIG, INICIO (última época já salva), FIM, PASSO (épocas por bloco),
#   CKPT, NMUL, FOLD (como no vo_07; FOLD vazio = sem máscara; 2026-11-28),
#   ESPERA (s entre verificações), SEED (semente; vazio = a do config; 2026-12-01).
# Uso (no lovelace):
#   cd ~/projetos/HSPF
#   nohup env EXP=A2c CONFIG=config_dhspf_qobs_iwand_a2 INICIO=20 FIM=100 \
#         bash scripts/vo_11_cadeia_testegpu.sh > docs/logs/vo_11_cadeia_A2c.log 2>&1 &
#   tail -f docs/logs/vo_11_cadeia_A2c.log      (Ctrl+C só sai do tail)
# Parar a cadeia: kill <PID mostrado na 1ª linha do log>  (os jobs já na fila seguem)
# =============================================================================
set -u
RAIZ="${RAIZ:-$HOME/projetos/HSPF}"
EXP="${EXP:?defina EXP}"
CONFIG="${CONFIG:?defina CONFIG}"
INICIO="${INICIO:?defina INICIO (última época salva)}"
FIM="${FIM:?defina FIM}"
PASSO="${PASSO:-5}"
CKPT="${CKPT:-hspfqobs}"
NMUL="${NMUL:-4}"
ESPERA="${ESPERA:-300}"
FOLD="${FOLD:-}"
SEED="${SEED:-}"
S="$RAIZ/scripts/vo_07_treino_hspf_qobs_cenapad.pbs"
L="$RAIZ/docs/logs"
MAXQ=2

echo "PID=$$ EXP=$EXP FOLD=${FOLD:-nenhum} SEED=${SEED:-config} CONFIG=$CONFIG INICIO=$INICIO FIM=$FIM PASSO=$PASSO $(date -Iseconds)"
[ -f "$S" ] || { echo "ERRO: $S não existe"; exit 2; }
[ -f "$RAIZ/modelo/saidas/n_vazao_obs/vo_07_${EXP}/model/${CKPT}_ep${INICIO}.pt" ] || [ "$INICIO" -eq 0 ] || {
    echo "ERRO: checkpoint ${CKPT}_ep${INICIO}.pt não encontrado"; exit 2; }
[ $(( (FIM - INICIO) % PASSO )) -eq 0 ] || { echo "ERRO: (FIM-INICIO) não é múltiplo de PASSO"; exit 2; }

log_bloco() { printf "%s/vo_07_%s_ep%03d_%03d.log" "$L" "$EXP" "$(( $1 + 1 ))" "$2"; }
na_fila() { qstat -u "${USER:-$(whoami)}" 2>/dev/null | awk -v e="${EXP}_" 'index($4, substr(e,1,10))==1' | wc -l; }

I=$INICIO; ULT=""; ULT_LOG=""
while [ "$I" -lt "$FIM" ]; do
    F=$(( I + PASSO ))
    # bloco anterior já saiu da fila? então tem que ter terminado bem
    if [ -n "$ULT" ] && ! qstat "$ULT" >/dev/null 2>&1; then
        if ! grep -q "CODIGO_FINAL=0" "$ULT_LOG" 2>/dev/null; then
            echo "PARADO: o bloco $ULT ($ULT_LOG) não terminou com CODIGO_FINAL=0; $(date -Iseconds)"; exit 3
        fi
        ULT=""
    fi
    if [ "$(na_fila)" -ge "$MAXQ" ]; then sleep "$ESPERA"; continue; fi
    NOME=$(printf "%.10s" "${EXP}_$(printf %03d $F)")
    LOGB=$(log_bloco "$I" "$F")
    DEP=(); [ -n "$ULT" ] && DEP=(-W "depend=afterok:$ULT")
    J=$(qsub -q testegpu -N "$NOME" -l walltime=00:30:00 -j oe -o "$LOGB" \
            -v "EXP=$EXP,CONFIG=$CONFIG,CKPT=$CKPT,NMUL=$NMUL,FOLD=$FOLD,SEED=$SEED,INICIO=$I,FIM=$F" "${DEP[@]}" "$S") || {
        echo "qsub recusado (épocas $((I+1))–$F); nova tentativa em ${ESPERA}s; $(date -Iseconds)"; sleep "$ESPERA"; continue; }
    echo "submetido $J: épocas $((I+1))–$F ${DEP[*]}; $(date -Iseconds)"
    ULT=$J; ULT_LOG=$LOGB; I=$F
done
# espera o último bloco e confere
while qstat "$ULT" >/dev/null 2>&1; do sleep "$ESPERA"; done
if grep -q "CODIGO_FINAL=0" "$ULT_LOG"; then
    echo "CADEIA_CONCLUIDA: épocas $((INICIO+1))–$FIM; $(date -Iseconds)"
else
    echo "PARADO: o último bloco ($ULT_LOG) não terminou com CODIGO_FINAL=0; $(date -Iseconds)"; exit 3
fi
