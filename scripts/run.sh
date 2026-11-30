#!/usr/bin/env bash
# Sobe a API localmente em http://localhost:8000 (Swagger em /docs).
# Uso: ./scripts/run.sh [--reload]   (--reload reinicia ao salvar arquivos)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || { echo "Rode ./scripts/setup.sh primeiro"; exit 1; }
source .venv/bin/activate
exec uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" "$@"
