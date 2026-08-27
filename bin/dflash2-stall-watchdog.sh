#!/bin/bash
# Detect the DFlash-family STALL: generation_tokens_total frozen while requests
# are running. NOT INSTALLED IN CRON BY DEFAULT -- enable with:
#   (crontab -l; echo '*/2 * * * * /home/max/llm-stack/bin/dflash2-stall-watchdog.sh') | crontab -
#
# WHY THIS EXISTS: DFlash n=15 + max-num-seqs 8 deadlocked the laguna lane twice.
# The signature is what makes it dangerous -- the engine's token counter freezes
# while /health and /v1/models keep returning 200, so llama-swap never restarts
# it and qwen38-keepalive.sh (which only checks /v1/models) cannot see it either.
# A customer sees requests hang forever; every dashboard says green.
#
# The DFlash2 lane runs SEQS=4 specifically to stay under that, and a clean c=4
# bench passed -- but the laguna deadlock only ever reproduced under REAL traffic,
# never under a synthetic probe, so "the bench was clean" is not evidence here.
#
# Logic: if num_requests_running > 0 on two consecutive checks AND
# generation_tokens_total has not moved between them, the engine is wedged ->
# restart the container and log loudly. Two-sample so a genuinely idle lane or a
# single long prefill is never mistaken for a stall.
LOG=/home/max/llm-stack/logs/dflash2-stall-watchdog.log
STATE=/home/max/llm-stack/etc/dflash2-stall.state
PORT=9030
NAME=vllm-qwen38-27b

m=$(curl -sf -m 5 "http://127.0.0.1:$PORT/metrics" 2>/dev/null) || exit 0
gen=$(echo "$m"  | awk '/^vllm:generation_tokens_total/{print $2; exit}')
run=$(echo "$m"  | awk '/^vllm:num_requests_running/{print $2; exit}')
[ -z "$gen" ] && exit 0
[ -z "$run" ] && run=0

prev_gen=""; prev_run=0
[ -f "$STATE" ] && { prev_gen=$(awk 'NR==1{print $1}' "$STATE"); prev_run=$(awk 'NR==1{print $2}' "$STATE"); }
printf '%s %s\n' "$gen" "$run" > "$STATE"

# Only a lane that was busy AND stayed busy AND produced nothing is wedged.
awk -v a="${prev_run:-0}" -v b="$run" 'BEGIN{exit !(a>0 && b>0)}' || exit 0
[ "$prev_gen" = "$gen" ] || exit 0

echo "$(date -Is) STALL: generation_tokens_total frozen at $gen with $run running — restarting $NAME" >> "$LOG"
docker restart "$NAME" >> "$LOG" 2>&1
echo "$(date -Is) restart issued (health: $(curl -sf -m 5 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1 && echo ok || echo down))" >> "$LOG"
