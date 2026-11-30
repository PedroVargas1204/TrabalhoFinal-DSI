#!/usr/bin/env bash
# Roda lint e testes (unitários + integração). Argumentos extras vão para o pytest.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || { echo "Rode ./scripts/setup.sh primeiro"; exit 1; }
source .venv/bin/activate
ruff check .
pytest "$@"
