#!/usr/bin/env bash
# Instala o projeto localmente (sem Docker): cria o virtualenv e instala as dependências.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 12), "Python 3.12+ é necessário"'

if [ ! -d .venv ]; then
  echo ">> Criando virtualenv em .venv"
  "$PYTHON" -m venv .venv
fi
source .venv/bin/activate

echo ">> Instalando dependências"
python -m pip install --upgrade pip --quiet
pip install -r requirements-dev.txt --quiet

echo ">> Conferindo o dataset"
python scripts/download_data.py

echo
echo "Pronto! Para subir a API:  ./scripts/run.sh"
echo "Para rodar os testes:      ./scripts/test.sh"
