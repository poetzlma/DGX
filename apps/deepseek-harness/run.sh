#!/usr/bin/env bash
# Launch DeepSeek Harness (dsh, github.com/deepseek-ai/deepseek-harness) with
# its web UI pointed at the DGX gateway. Runs on ANY machine that can reach
# 192.168.1.12:8079 — prefer a workstation over the DGX itself (README.md).
#
# Uses an isolated home ($HOME/.dsh-dgx by default) so an existing ~/.dsh
# setup is never touched. Seeds settings.yaml (the gateway provider route) and
# cordis.patch.yml (the concurrency-1 guards) only when missing; your later
# edits — including ones the dsh Settings UI writes — are never overwritten.
#
# Usage:
#   apps/deepseek-harness/run.sh                # web UI on http://127.0.0.1:3080
#   apps/deepseek-harness/run.sh --port 8090
#   apps/deepseek-harness/run.sh --no-open      # don't launch a browser (ssh)
#
# dsh is a developer preview ("THERE WILL BE COMPATIBILITY-BREAKING CHANGES");
# this script deliberately does not pin a version. If an update breaks the
# seeded config, delete $DSH_HOME and re-run to re-seed, and check the header
# comments in settings.yaml against the current provider docs.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

if ! command -v node >/dev/null 2>&1; then
  echo "error: node not found — dsh needs Node ^22.19 or >=24" >&2
  exit 1
fi
NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
NODE_MINOR="$(node -p 'process.versions.node.split(".")[1]')"
if [ "$NODE_MAJOR" -lt 22 ] || { [ "$NODE_MAJOR" -eq 22 ] && [ "$NODE_MINOR" -lt 19 ]; }; then
  echo "error: node $(node -v) too old — dsh needs ^22.19 or >=24" >&2
  exit 1
fi

export DSH_HOME="${DSH_HOME:-$HOME/.dsh-dgx}"
mkdir -p "$DSH_HOME"

for f in settings.yaml cordis.patch.yml; do
  if [ ! -e "$DSH_HOME/$f" ]; then
    cp "$HERE/$f" "$DSH_HOME/$f"
    echo "seeded $DSH_HOME/$f"
  elif ! cmp -s "$HERE/$f" "$DSH_HOME/$f"; then
    echo "note: $DSH_HOME/$f differs from the template (left untouched)" >&2
  fi
done

# LAN gateway wants no key, but the route's apiKeyEnv must resolve to
# something or requests fail with MISSING_CREDENTIAL. Matches deployed.yaml
# (`api_key: not-needed`). Set a real key here for the public edge.
export DGX_GATEWAY_API_KEY="${DGX_GATEWAY_API_KEY:-not-needed}"

echo "DSH_HOME=$DSH_HOME"
exec npx -y @deepseek-ai/dsh web "$@"
