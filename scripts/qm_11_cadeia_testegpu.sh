#!/bin/bash
# =============================================================================
# qm_11_cadeia_testegpu.sh — Projeto dHSPF, frente vazão MHPI (D34), 2026-11-29
# Treino + teste do qm inteiramente na fila testegpu (walltime 30 min; max_queued
# por usuário = 2), em blocos de PASSO épocas encadeados (retomada por checkpoint),
# e, ao fim, o teste (qm_08) também na testegpu.
#
# Cópia de scripts/vo_11_cadeia_testegpu.sh (frente vo), com mudanças:
#   - blocos usam scripts/qm_07_treino_hspf_qobs_mhpi_cenapad.pbs (pickle qm; saída
#     modelo/saidas/n_vazao_mhpi/qm_07_<EXP>); sem FOLD (o qm usa o teste temporal);
#   - nomes de job começam com "q" (não se confundem com os blocos da frente vo na
#     contagem da fila) e logs qm_07_<EXP>_epAAA_BBB.log;
#   - depois do último bloco, submete o teste qm_08 na testegpu (TESTE=1, padrão)
#     e confere "AVALIACAO_CONCLUIDA" e "CODIGO_FINAL=0" no log do teste.
# Roda no nó de login do lovelace, em segundo plano (nohup). NÃO treina nada: só
# chama qstat/qsub a cada ESPERA segundos. Não cancela nem apaga nada.
#
# Regras (como no vo_11):
#   - no máximo MAXQ jobs desta cadeia na fila; cada bloco depende do anterior (afterok);
#   - se um bloco que saiu da fila não tem "CODIGO_FINAL=0" no log, PARA;
#   - qsub recusado (fila cheia, inclusive por jobs de outra frente) → tenta de novo
#     após ESPERA s.
# Duração de referência: A2 ~18,5 min por bloco de 5 épocas (vo_07_A2c) → 20 blocos.
#
# Uso (no lovelace):
#   cd ~/projetos/HSPF
#   nohup env EXP=A2_nse CONFIG=config_dhspf_qobs_iwand_a2_nse INICIO=0 FIM=100 \
#         bash scripts/qm_11_cadeia_testegpu.sh > docs/logs/qm_11_cadeia_A2_nse.log 2>&1 &
#   tail -f docs/logs/qm_11_cadeia_A2_nse.log      (Ctrl+C só sai do tail)
# Parar a cadeia: kill <PID da 1ª linha do log>  (jobs já na fila seguem)
# Retomar depois de parar: mesmo comando com INICIO = última época salva.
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
TESTE="${TESTE:-1}"
S="$RAIZ/scripts/qm_07_treino_hspf_qobs_mhpi_cenapad.pbs"
ST="$RAIZ/scripts/qm_08_teste_hspf_qobs_mhpi_cenapad.pbs"
TREINO="$RAIZ/modelo/saidas/n_vazao_mhpi/qm_07_${EXP}"
L="$RAIZ/docs/logs"
MAXQ=2
PREF="q${EXP}_"

echo "PID=$$ EXP=$EXP CONFIG=$CONFIG INICIO=$INICIO FIM=$FIM PASSO=$PASSO TESTE=$TESTE $(date -Iseconds)"
for f in "$S" "$ST" "$RAIZ/modelo/generic_deltamodel-master/conf/${CONFIG}.yaml"; do
    [ -f "$f" ] || { echo "ERRO: $f não existe"; exit 2; }
done
[ "$INICIO" -eq 0 ] || [ -f "$TREINO/model/${CKPT}_ep${INICIO}.pt" ] || {
    echo "ERRO: checkpoint $TREINO/model/${CKPT}_ep${INICIO}.pt não encontrado"; exit 2; }
[ $(( (FIM - INICIO) % PASSO )) -eq 0 ] || { echo "ERRO: (FIM-INICIO) não é múltiplo de PASSO"; exit 2; }

log_bloco() { printf "%s/qm_07_%s_ep%03d_%03d.log" "$L" "$EXP" "$(( $1 + 1 ))" "$2"; }
na_fila() { qstat -u "${USER:-$(whoami)}" 2>/dev/null | awk -v e="$PREF" 'index($4, substr(e,1,10))==1' | wc -l; }

I=$INICIO; ULT=""; ULT_LOG=""
while [ "$I" -lt "$FIM" ]; do
    F=$(( I + PASSO ))
    if [ -n "$ULT" ] && ! qstat "$ULT" >/dev/null 2>&1; then
        if ! grep -q "CODIGO_FINAL=0" "$ULT_LOG" 2>/dev/null; then
            echo "PARADO: o bloco $ULT ($ULT_LOG) não terminou com CODIGO_FINAL=0; $(date -Iseconds)"; exit 3
        fi
        ULT=""
    fi
    if [ "$(na_fila)" -ge "$MAXQ" ]; then sleep "$ESPERA"; continue; fi
    NOME=$(printf "%.15s" "${PREF}$(printf %03d $F)")
    LOGB=$(log_bloco "$I" "$F")
    DEP=(); [ -n "$ULT" ] && DEP=(-W "depend=afterok:$ULT")
    J=$(qsub -q testegpu -N "$NOME" -l walltime=00:30:00 -j oe -o "$LOGB" \
            -v "EXP=$EXP,CONFIG=$CONFIG,CKPT=$CKPT,NMUL=$NMUL,INICIO=$I,FIM=$F" "${DEP[@]}" "$S") || {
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

# ---- teste (qm_08) na testegpu -------------------------------------------------
[ "$TESTE" = "1" ] || { echo "TESTE=0: teste não submetido"; exit 0; }
LOGT="$L/qm_08_teste_${EXP}_ep${FIM}.log"
while true; do
    if [ "$(na_fila)" -ge "$MAXQ" ]; then sleep "$ESPERA"; continue; fi
    JT=$(qsub -q testegpu -N "$(printf "%.15s" "${PREF}teste")" -l walltime=00:30:00 -j oe -o "$LOGT" \
             -v "EXP=$EXP,CONFIG=$CONFIG,CKPT=$CKPT,EPOCA=$FIM" "$ST") && break
    echo "qsub do teste recusado; nova tentativa em ${ESPERA}s; $(date -Iseconds)"; sleep "$ESPERA"
done
echo "teste submetido $JT; $(date -Iseconds)"
while qstat "$JT" >/dev/null 2>&1; do sleep "$ESPERA"; done
if grep -q "AVALIACAO_CONCLUIDA" "$LOGT" && grep -q "CODIGO_FINAL=0" "$LOGT"; then
    echo "TESTE_CONCLUIDO: $LOGT; $(date -Iseconds)"
else
    echo "PARADO: o teste ($LOGT) não terminou com AVALIACAO_CONCLUIDA e CODIGO_FINAL=0; $(date -Iseconds)"; exit 4
fi
