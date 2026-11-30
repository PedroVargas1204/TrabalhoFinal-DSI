# Atalhos para as tarefas mais comuns. Rode `make help` para ver a lista.
.PHONY: help setup run test lint format evaluate tune docker-build docker-up docker-down docker-test clean

help:  ## Lista os comandos disponíveis
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup:  ## Cria o virtualenv e instala as dependências
	./scripts/setup.sh

run:  ## Sobe a API localmente (http://localhost:8000/docs)
	./scripts/run.sh --reload

test:  ## Lint + testes unitários e de integração
	./scripts/test.sh

lint:  ## Verifica estilo com ruff
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

format:  ## Formata o código com ruff
	.venv/bin/ruff format . && .venv/bin/ruff check --fix .

evaluate:  ## Avaliação offline e atualização de docs/avaliacao.md
	.venv/bin/python -m scripts.evaluate --output docs/avaliacao.md

tune:  ## Busca de hiperparâmetros (alguns minutos)
	.venv/bin/python -m scripts.evaluate --tune

docker-build:  ## Constrói a imagem Docker
	docker compose build api

docker-up:  ## Sobe a API no Docker em segundo plano
	docker compose up -d --build api

docker-down:  ## Derruba os containers (mantém o volume com o banco)
	docker compose down

docker-test:  ## Roda os testes dentro do Docker
	docker compose --profile test run --rm --build tests

clean:  ## Apaga o banco local e caches
	rm -rf storage .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
