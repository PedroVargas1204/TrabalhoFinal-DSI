"""Camada thread-safe em volta do motor, usada pela API.

O FastAPI executa rotas síncronas em um pool de threads. Um re-treino troca o
motor inteiro de uma vez (o novo é construído fora do lock), então as
consultas nunca enxergam um modelo pela metade.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from app.recommender.engine import EngineConfig, RecommenderEngine
from app.recommender.types import ItemRecord, Recommendation, SimilarItem, Strategy, UserProfile


@dataclass(frozen=True)
class ModelInfo:
    trained_at: datetime | None
    training_seconds: float
    n_items: int
    n_users: int
    n_ratings: int
    latent_factors: int
    config: EngineConfig


class RecommenderService:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self._engine = RecommenderEngine(self.config)
        self._lock = threading.RLock()
        self._trained_at: datetime | None = None
        self._training_seconds = 0.0

    def fit(self, items: Sequence[ItemRecord], ratings: pd.DataFrame) -> ModelInfo:
        start = time.perf_counter()
        engine = RecommenderEngine(self.config).fit(items, ratings)
        elapsed = time.perf_counter() - start
        with self._lock:
            self._engine = engine
            self._trained_at = datetime.now(UTC)
            self._training_seconds = elapsed
        return self.info()

    def add_item(self, item: ItemRecord) -> None:
        with self._lock:
            self._engine.add_item(item)

    def recommend(
        self,
        user: UserProfile,
        n: int = 10,
        strategy: Strategy = Strategy.HYBRID,
        genre: str | None = None,
    ) -> list[Recommendation]:
        with self._lock:
            return self._engine.recommend(user, n=n, strategy=strategy, genre=genre)

    def similar_items(self, item_id: int, n: int = 10) -> list[SimilarItem]:
        with self._lock:
            return self._engine.similar_items(item_id, n=n)

    def knows_item(self, item_id: int) -> bool:
        with self._lock:
            return item_id in self._engine.index

    def info(self) -> ModelInfo:
        with self._lock:
            engine = self._engine
            components = engine.collaborative.components
            return ModelInfo(
                trained_at=self._trained_at,
                training_seconds=round(self._training_seconds, 3),
                n_items=len(engine.index),
                n_users=engine.n_users,
                n_ratings=engine.n_ratings,
                latent_factors=0 if components is None else int(components.shape[0]),
                config=self.config,
            )
