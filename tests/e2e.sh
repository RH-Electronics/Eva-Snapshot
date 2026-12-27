#!/usr/bin/env bash
# Run from a clean checkout, without a real model. Use an existing venv.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LLAMA_CPP:?set LLAMA_CPP to a llama.cpp checkout with build/bin}"
PY="${PY:-python3}"
tmp=$(mktemp -d)
echo "Private fixture and logs: $tmp"
"$PY" tests/fixture.py "$tmp/demo" "$LLAMA_CPP"
cfg="$tmp/demo/test.json"
run_eva_stage(){ "$PY" eva.py -c "$cfg" "$@"; }
for stage in doctor audit prepare probe; do run_eva_stage "$stage"; done
"$PY" tests/negative.py "$cfg"
for stage in build verify smoke; do run_eva_stage "$stage" --scale 0.85; done
if run_eva_stage build --scale 0.85; then echo "Unexpected overwrite"; exit 1; fi
if run_eva_stage build --scale 1.25; then echo "Out-of-range scale accepted"; exit 1; fi
run_eva_stage build --scale 0
cmp "$tmp/demo/out/Eva-Demo/preview/stock-BF16.gguf" "$tmp/demo/out/Eva-Demo/Eva-Demo-000/merged-BF16.gguf"
echo "E2E PASS. Optional UI test: $PY eva.py -c $cfg chat"
