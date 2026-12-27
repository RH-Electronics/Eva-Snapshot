#!/usr/bin/env bash
# Optional. Network access for dependencies only. No sudo or system installs.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
venv="${EVA_VENV:-$PWD/.venv}"
if [[ -e "$venv" ]]; then
  echo "Already exists: $venv. Reuse its interpreter or set a fresh EVA_VENV." >&2
  exit 1
fi
"${PYTHON:-python3.12}" -m venv "$venv"
"$venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
"$venv/bin/python" -m pip install -r requirements-tested.txt
"$venv/bin/python" -m pip check
"$venv/bin/python" eva.py --help
