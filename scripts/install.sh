#!/usr/bin/env bash
# Idempotent environment bootstrap for the Gold Trend Breakout EA project.
# Creates a local virtualenv, installs pinned dependencies, and installs the
# package in editable mode. Safe to run repeatedly.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
VENV_DIR=".venv"

# The default image ships Python but not the stdlib venv/ensurepip module.
# Install it once (idempotent; a no-op once present) so we can build a venv.
if ! "${PYTHON}" -c "import ensurepip" >/dev/null 2>&1; then
  echo "Installing python3-venv (missing ensurepip module)"
  PYVER="$("${PYTHON}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  sudo apt-get update -y
  sudo apt-get install -y --no-install-recommends "python${PYVER}-venv"
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "Creating virtualenv in ${VENV_DIR}"
  "${PYTHON}" -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

echo "Environment ready. Activate with: source ${VENV_DIR}/bin/activate"
