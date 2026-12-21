#!/bin/bash
# Parallel variant of dl-hf-repo.sh: N files at a time, each via curl -C -
# (real HTTP range resume, no hf-xet). Measured 2026-09-05 on this box: one
# HF connection = ~5 MB/s, four = ~30 MB/s aggregate — the limit is per
# connection, not the link.
#
# USAGE: dl-hf-repo-parallel.sh REPO DEST [PARALLEL=8]
# Idempotent: completed files (exact size) are skipped, partials resume.
# Re-run until it prints ALL FILES COMPLETE.
set -u
REPO="${1:?usage: dl-hf-repo-parallel.sh REPO DEST [PARALLEL]}"
DEST="${2:?usage: dl-hf-repo-parallel.sh REPO DEST [PARALLEL]}"
PAR="${3:-8}"
TOK=$(cat /home/max/.cache/huggingface/token)
mkdir -p "$DEST"
log(){ echo "[$(date +%H:%M:%S)] $*"; }
export REPO DEST TOK
export DL_RATE="${DL_RATE:-}"   # optional per-connection cap, e.g. DL_RATE=1300k
LIST=$(mktemp)
curl -s -H "Authorization: Bearer $TOK" "https://huggingface.co/api/models/$REPO?blobs=true" \
 | python3 -c "
import json,sys
d=json.load(sys.stdin)
for s in d['siblings']:
    print(s['rfilename'], s.get('size') or 0)
" > "$LIST"
[ -s "$LIST" ] || { log "FAIL cannot list $REPO"; exit 1; }
log "files: $(wc -l < "$LIST"), parallel=$PAR"

one(){  # <name> <size>
  local f="$1" want="$2" out have tries=0
  out="$DEST/$f"; mkdir -p "$(dirname "$out")"
  while :; do
    have=0; [ -f "$out" ] && have=$(stat -c %s "$out")
    if [ "$have" -eq "$want" ]; then echo "[$(date +%H:%M:%S)] OK    $f ($((want/1048576)) MB)"; return 0; fi
    if [ "$have" -gt "$want" ]; then echo "[$(date +%H:%M:%S)] TRUNC $f have>$want, restarting"; rm -f "$out"; fi
    tries=$((tries+1)); [ $tries -gt 30 ] && { echo "[$(date +%H:%M:%S)] FAIL  $f after 30 tries"; return 1; }
    echo "[$(date +%H:%M:%S)] FETCH $f have=$((have/1048576))MB want=$((want/1048576))MB"
    curl -L --fail --silent --show-error -C - ${DL_RATE:+--limit-rate $DL_RATE} --speed-time 60 --speed-limit 1024 \
      -H "Authorization: Bearer $TOK" -o "$out" \
      "https://huggingface.co/$REPO/resolve/main/$f" || sleep 5
  done
}
export -f one
# big files first so the tail of the run is not one lonely 10 GB shard
sort -k2,2nr "$LIST" | xargs -P "$PAR" -L 1 bash -c 'one "$0" "$1"'
rm -f "$LIST"
# final verify
bad=0
curl -s -H "Authorization: Bearer $TOK" "https://huggingface.co/api/models/$REPO?blobs=true" \
 | python3 -c "
import json,sys,os
d=json.load(sys.stdin); dest=sys.argv[1]; bad=0
for s in d['siblings']:
    p=os.path.join(dest,s['rfilename']); want=s.get('size') or 0
    have=os.path.getsize(p) if os.path.exists(p) else -1
    if have!=want: bad+=1; print('MISMATCH',s['rfilename'],have,want)
sys.exit(1 if bad else 0)
" "$DEST" && log "ALL FILES COMPLETE" || log "INCOMPLETE — re-run"
