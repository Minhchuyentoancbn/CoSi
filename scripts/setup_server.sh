#!/usr/bin/env bash
# Run as a child: bash scripts/setup_server.sh. Never source.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    printf 'Run with bash, not source.\n' >&2
    return 0
fi
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/env_cl4dlm.sh
PYTHON="${CL4DLM_PYTHON:-python3}"
if [[ ! -x "$CL4DLM_VENV/bin/python" ]]; then
    "$PYTHON" -m venv "$CL4DLM_VENV"
fi
"$CL4DLM_VENV/bin/python" -m pip install 'torch==2.6.0+cu124' --index-url https://download.pytorch.org/whl/cu124
"$CL4DLM_VENV/bin/python" -m pip install --editable .
"$CL4DLM_VENV/bin/python" -m pip check
"$CL4DLM_VENV/bin/python" -m pip freeze > "$CL4DLM_ROOT/environment/pip-freeze.txt"
