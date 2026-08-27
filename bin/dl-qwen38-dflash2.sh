#!/bin/bash
# Resumable download of z-lab/Qwen3.8-27B-DFlash2 (the DFlash2 drafter for our
# prod target) into a plain directory. Same curl -C - pattern as
# dl-qwen38-nvfp4.sh -- `hf download` stalls and does NOT resume on this box.
#
# Repo is only config.json + model.safetensors (3.58 GiB, BF16, 5 layers).
# No tokenizer files: the drafter rides the target's tokenizer.
set -u
REPO="z-lab/Qwen3.8-27B-DFlash2"
DEST=/home/max/models/qwen3.8-27b-dflash2
TOK=$(cat /home/max/.cache/huggingface/token)
mkdir -p "$DEST"
log(){ echo "[$(date +%H:%M:%S)] $*"; }

curl -s -H "Authorization: Bearer $TOK" \
  "https://huggingface.co/api/models/$REPO?blobs=true" \
 | python3 -c "
import json,sys
for s in json.load(sys.stdin)['siblings']:
    n=s['rfilename']
    if n.startswith('assets/') or n in ('.gitattributes','README.md'): continue
    print(f\"{n}\t{s.get('size') or 0}\")
" > "$DEST/.manifest"

fail=0
while IFS=$'\t' read -r f want; do
  out="$DEST/$f"
  mkdir -p "$(dirname "$out")"
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$want" -gt 0 ] && [ "$have" -eq "$want" ]; then
    log "OK      $f ($((want/1048576)) MB)"; continue
  fi
  log "GET     $f (have $((have/1048576)) MB / want $((want/1048576)) MB)"
  for attempt in 1 2 3 4 5; do
    curl -L -C - --retry 5 --retry-delay 5 --retry-all-errors \
      -H "Authorization: Bearer $TOK" \
      -o "$out" "https://huggingface.co/$REPO/resolve/main/$f" && break
    log "  attempt $attempt failed, resuming"
    sleep 5
  done
  have=$(stat -c %s "$out" 2>/dev/null || echo 0)
  if [ "$want" -gt 0 ] && [ "$have" -ne "$want" ]; then
    log "FAIL    $f ($have != $want)"; fail=1
  fi
done < "$DEST/.manifest"
log "done (fail=$fail)"; exit $fail
