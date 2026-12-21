#!/bin/bash
# Run the 2026-12-20 A/B test set against a lane. Usage: trial-sparkcu-tests.sh <label> [base-url]
L=${1:?label}; B=${2:-http://127.0.0.1:8001}; O=/home/max/llm-stack/logs/sparkcu-ab
cd /home/max/llm-stack
AB_BASE=$B AB_MODEL=nemochonk AB_LABEL=$L AB_EFFORT=high AB_EFFORT_OFF=low python3 bin/ab-flash-quality.py 2>&1 | tee $O/$L-ab.log | tail -12
cd "${SPARKCU_DIR:-/home/max/spark.cu}"
python3 benchmarks/eval_suite.py --url $B --model nemochonk --suite gsm8k --gsm8k-file $O/gsm8k_200.json --gsm8k-limit 200 --gsm8k-concurrency 4 --out $O/$L-gsm8k.json 2>&1 | grep -E 'GSM8K-200:|MTP accept|Wrong'
python3 benchmarks/eval_suite.py --url $B --model nemochonk --suite tech2wild --levels 1,4 --out $O/$L-tech2wild.json 2>&1 | grep -E 'MEDIAN|C4 AGG|coding'
python3 benchmarks/eval_suite.py --url $B --model nemochonk --suite sparkdash --levels 1 --prefill-tokens 8192 --out $O/$L-sparkdash.json 2>&1 | grep -E '^\s+\[(Prose|Code|Cold|Warm)'
python3 benchmarks/test_parity.py --base-url $B 2>&1 | tail -12
free -g | sed -n 2p; echo "NVRM errors last 30 min: $(journalctl -k --since '-30 min' 2>/dev/null | grep -c NV_ERR_NO_MEMORY)"
