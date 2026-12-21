#!/bin/bash
# Sweep spark.cu profiles through the A/B test set, one engine at a time.
O=/home/max/llm-stack/logs/sparkcu-ab
stop_engine(){ pkill -TERM -f 'build/spark-cu' ; for i in $(seq 1 40); do pgrep -f 'build/spark-cu' >/dev/null || break; sleep 3; done; pkill -9 -f 'build/spark-cu'
  for i in $(seq 1 60); do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 100 ] && break; sleep 5; done; }
stop_engine
for P in "$@"; do
  echo "######## $P  $(date +%T)"
  nohup /home/max/llm-stack/bin/trial-sparkcu.sh $P > $O/engine-$P.log 2>&1 < /dev/null &
  ok=0; for i in $(seq 1 180); do sleep 5; curl -s -m 2 127.0.0.1:8001/health >/dev/null 2>&1 && { ok=1; echo "ready after $((i*5))s"; break; }; pgrep -f 'build/spark-cu' >/dev/null || break; done
  if [ $ok = 1 ]; then grep -E 'Loaded in|Weights' $O/engine-$P.log; /home/max/llm-stack/bin/trial-sparkcu-tests.sh sparkcu-$P; else echo "ENGINE FAILED"; tail -15 $O/engine-$P.log; fi
  stop_engine
done
echo "######## SWEEP DONE $(date +%T)"; free -g | sed -n 2p
