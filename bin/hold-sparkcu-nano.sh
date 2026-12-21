#!/bin/bash
# Hold slot for the spark.cu Mistral 5 Nano lane (see bin/sparkcu-nano-supervisor.sh).
# Same pattern as hold-nemochonk-nano.sh: idempotent, llama-swap only proxies to
# 127.0.0.1:8001. Starts the detached supervisor if it is not running, then parks.
# SIGTERM from llama-swap does NOT stop the engine (stop commands: supervisor header).
if ! pgrep -f 'sparkcu-nano-supervisor[.]sh' >/dev/null; then
  setsid nohup /home/max/llm-stack/bin/sparkcu-nano-supervisor.sh >/dev/null 2>&1 < /dev/null &
  disown
fi
exec sleep infinity
