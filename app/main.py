"""Ponto de entrada da API: ``uvicorn app.main:app``."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse, RedirectResponse
from sqlalchemy.orm import Session

from app import crud
from app.config import Settings, get_settings
from app.database import Base, make_engine, make_session_factory
from app.recommender import RecommenderService
from app.routers import items, model, recommendations, users
from app.routers.model import retrain
from app.schemas import HealthOut
from app.seed import database_is_empty, seed_from_movielens

logger = logging.getLogger("recomendador")

DESCRIPTION = """
API de um sistema de recomendação de filmes treinado com o **MovieLens** (ml-latest-small).

O modelo é **híbrido**:

* **Filtragem colaborativa** — SVD truncado sobre a matriz usuário × filme, com
  *fold-in*: usuários e notas novos são considerados na hora, sem re-treinar.
* **Filtragem por conteúdo** — TF-IDF de gêneros, tags e década; o perfil do usuário
  vem das notas dele e dos gêneros favoritos declarados.
* **Popularidade ponderada** — para quem ainda não tem histórico e como desempate.

O peso entre colaborativa e conteúdo se adapta ao número de notas do usuário.
Cada recomendação vem com uma explicação legível.

**Fluxo sugerido:** `GET /genres` → `POST /users` (com gêneros favoritos) →
`GET /users/{id}/recommendations` → `PUT /users/{id}/ratings/{item_id}` → recomende de novo.
"""

TAGS = [
    {"name": "Usuários", "description": "Cadastro, preferências e avaliações."},
    {"name": "Itens", "description": "Catálogo de filmes."},
    {"name": "Recomendações", "description": "Recomendações personalizadas."},
    {"name": "Modelo", "description": "Estado e re-treino do modelo."},
    {"name": "Sistema", "description": "Saúde da aplicação."},
]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.database_url)
        Base.metadata.create_all(engine)
        app.state.session_factory = make_session_factory(engine)
        app.state.recommender = RecommenderService(settings.engine_config())

        with Session(engine) as session:
            if settings.seed_on_startup and database_is_empty(session):
                if (Path(settings.data_dir) / "movies.csv").exists():
                    seed_from_movielens(engine, settings.data_dir, settings.max_tags_per_item)
                else:
                    logger.warning(
                        "Dataset não encontrado em %s; iniciando com banco vazio", settings.data_dir
                    )
            info = retrain(session, app.state.recommender)
        logger.info(
            "Modelo treinado em %.2fs: %d itens, %d usuários, %d notas",
            info.training_seconds,
            info.n_items,
            info.n_users,
            info.n_ratings,
        )
        yield
        engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=DESCRIPTION,
        openapi_tags=TAGS,
        lifespan=lifespan,
    )
    _register_error_handlers(app)
    app.include_router(users.router)
    app.include_router(items.router)
    app.include_router(recommendations.router)
    app.include_router(model.router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=HealthOut, tags=["Sistema"], summary="Verificação de saúde")
    def health(request: Request) -> HealthOut:
        info = request.app.state.recommender.info()
        return HealthOut(status="ok", model_trained=info.trained_at is not None, n_items=info.n_items)

    return app


def _register_error_handlers(app: FastAPI) -> None:
    """Converte exceções de domínio em respostas HTTP padronizadas."""

    @app.exception_handler(crud.NotFoundError)
    async def not_found(_: Request, exc: crud.NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    @app.exception_handler(crud.ConflictError)
    async def conflict(_: Request, exc: crud.ConflictError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})

    @app.exception_handler(crud.InvalidGenreError)
    async def invalid_genre(_: Request, exc: crud.InvalidGenreError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": str(exc), "valid_genres": exc.valid},
        )


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
