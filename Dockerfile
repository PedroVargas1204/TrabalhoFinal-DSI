# Build em múltiplos estágios:
#   builder  -> cria um virtualenv com as dependências de execução
#   test     -> builder + dependências de teste + código; roda o pytest
#   runtime  -> imagem final enxuta, sem compiladores nem dependências de teste
#
#   docker build -t recomendador-filmes .            # imagem da API
#   docker build --target test -t recomendador-test . && docker run --rm recomendador-test

ARG PYTHON_IMAGE=python:3.12-slim

# ---------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ------------------------------------------------------------------- test
FROM builder AS test
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY pyproject.toml .
COPY app ./app
COPY scripts ./scripts
COPY tests ./tests
CMD ["pytest", "-q"]

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RECSYS_DATABASE_URL=sqlite:////app/storage/recomendador.db \
    RECSYS_DATA_DIR=/app/data/ml-latest-small

# A aplicação não roda como root.
RUN groupadd --system app && useradd --system --gid app --home-dir /app app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY scripts ./scripts
COPY data ./data
RUN mkdir -p /app/storage && chown app:app /app/storage

USER app
EXPOSE 8000
# O banco SQLite fica num volume para sobreviver à recriação do container.
VOLUME ["/app/storage"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request, sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
