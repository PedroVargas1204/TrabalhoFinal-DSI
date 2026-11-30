"""Estruturas de dados compartilhadas pelos componentes do recomendador.

O pacote ``app.recommender`` não conhece banco de dados nem FastAPI: recebe
dados já carregados (itens e avaliações) e devolve pontuações. Isso permite
testá-lo isoladamente e reutilizá-lo no script de avaliação offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

NO_GENRE = "(no genres listed)"


class Strategy(StrEnum):
    """Estratégias de recomendação expostas pela API."""

    HYBRID = "hybrid"
    COLLABORATIVE = "collaborative"
    CONTENT = "content"
    POPULAR = "popular"


@dataclass(frozen=True)
class ItemRecord:
    """Um item do catálogo (no nosso caso, um filme)."""

    item_id: int
    title: str
    genres: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    year: int | None = None


@dataclass(frozen=True)
class UserProfile:
    """Tudo o que o modelo precisa saber sobre um usuário no momento da consulta.

    As avaliações são lidas do banco a cada requisição, então uma avaliação nova
    já influencia a próxima recomendação sem precisar re-treinar o modelo.
    """

    ratings: dict[int, float] = field(default_factory=dict)
    favorite_genres: tuple[str, ...] = ()
    disliked_genres: tuple[str, ...] = ()


@dataclass(frozen=True)
class Recommendation:
    """Um item recomendado, com a pontuação final e o detalhamento por componente."""

    item_id: int
    score: float
    components: dict[str, float]
    reason: str
    predicted_rating: float | None = None


@dataclass(frozen=True)
class SimilarItem:
    item_id: int
    score: float
