"""Fixtures compartilhadas.

Os testes usam um mini-MovieLens em ``tests/fixtures/movielens`` (13 filmes,
8 usuários) com três "turmas" de gosto bem definidas, para que o comportamento
esperado do recomendador seja previsível:

* usuários 1-3 adoram animação (filmes 1-4);
* usuários 4-6 adoram ficção científica (filmes 5-8);
* usuários 7-8 adoram romance (filmes 9-12; Titanic, o 9, é o mais popular).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.dataset import MovieLensData, load_movielens
from app.main import create_app
from app.recommender import EngineConfig, RecommenderEngine

FIXTURES = Path(__file__).parent / "fixtures" / "movielens"

KIDS = [1, 2, 3, 4]
SCIFI = [5, 6, 7, 8]
ROMANCE = [9, 10, 11, 12]

# Poucos fatores latentes porque o dataset de teste é minúsculo.
TEST_ENGINE_CONFIG = EngineConfig(cf_components=3, hybrid_k=3.0, popularity_weight=0.2)


@pytest.fixture(scope="session")
def movielens() -> MovieLensData:
    return load_movielens(FIXTURES)


@pytest.fixture
def engine(movielens: MovieLensData) -> RecommenderEngine:
    return RecommenderEngine(TEST_ENGINE_CONFIG).fit(movielens.item_records(), movielens.ratings)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        data_dir=str(FIXTURES),
        seed_on_startup=True,
        cf_components=TEST_ENGINE_CONFIG.cf_components,
        hybrid_k=TEST_ENGINE_CONFIG.hybrid_k,
        popularity_weight=TEST_ENGINE_CONFIG.popularity_weight,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client
