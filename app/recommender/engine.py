"""Motor híbrido: combina filtragem colaborativa, conteúdo e popularidade.

A ideia central é um **peso adaptativo**: quanto mais notas o usuário já deu,
mais confiamos na filtragem colaborativa; com poucas notas, o conteúdo (gêneros,
tags, década e gêneros favoritos declarados) assume o protagonismo.

    α = n / (n + K)       (n = nº de notas do usuário, K = ``hybrid_k``)

    score = (1 - p)·[α·colaborativo + (1 - α)·conteúdo] + p·popularidade

``p`` é o peso da popularidade. Ele evita recomendar itens obscuros que só
"casam" no papel (um filme com 1 nota e exatamente os gêneros favoritos). O
valor padrão (0,5) foi escolhido com ``scripts/evaluate.py --tune``: valores
maiores aumentam um pouco o NDCG offline, mas derrubam a cobertura do catálogo
e transformam o sistema em um ranking de populares (ver docs/modelo.md).

Cada componente é levado para [0, 1] entre os candidatos antes da combinação,
porque as escalas são diferentes (desvio de nota vs. cosseno vs. popularidade).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.recommender.collaborative import CollaborativeModel
from app.recommender.content import ContentModel
from app.recommender.item_index import ItemIndex
from app.recommender.popularity import PopularityModel, minmax
from app.recommender.types import (
    ItemRecord,
    Recommendation,
    SimilarItem,
    Strategy,
    UserProfile,
)

MIN_RATING, MAX_RATING = 0.5, 5.0
LIKED_RATING = 4.0


@dataclass(frozen=True)
class EngineConfig:
    cf_components: int = 20
    hybrid_k: float = 10.0
    popularity_weight: float = 0.5
    preference_weight: float = 0.5
    mean_shrinkage: float = 3.0
    reason_threshold: float = 0.25


class RecommenderEngine:
    """Modelo treinado + lógica de recomendação. Não é thread-safe (ver ``service``)."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.index = ItemIndex()
        self.items: list[ItemRecord] = []
        self._genre_sets: list[frozenset[str]] = []
        self.content = ContentModel()
        self.collaborative = CollaborativeModel(
            n_components=self.config.cf_components, mean_shrinkage=self.config.mean_shrinkage
        )
        self.popularity = PopularityModel()
        self.n_ratings = 0
        self.n_users = 0

    # ================================================================== treino
    def fit(self, items: Sequence[ItemRecord], ratings: pd.DataFrame) -> RecommenderEngine:
        self.items = list(items)
        self.index = ItemIndex(i.item_id for i in self.items)
        self._genre_sets = [self._genre_set(i.genres) for i in self.items]
        ratings = ratings[["user_id", "item_id", "rating"]] if len(ratings) else ratings
        self.content.fit(self.items)
        self.collaborative.fit(ratings, self.index)
        self.popularity.fit(ratings, self.index)
        self.n_ratings = len(ratings)
        self.n_users = int(ratings["user_id"].nunique()) if len(ratings) else 0
        return self

    def add_item(self, item: ItemRecord) -> None:
        """Torna um item recém-criado recomendável imediatamente (por conteúdo)."""
        self.index.append(item.item_id)
        self.items.append(item)
        self._genre_sets.append(self._genre_set(item.genres))
        self.content.add_item(item)
        self.collaborative.add_item()
        self.popularity.add_item()

    @staticmethod
    def _genre_set(genres: Sequence[str]) -> frozenset[str]:
        return frozenset(g.lower() for g in genres)

    # ========================================================== recomendação
    def recommend(
        self,
        user: UserProfile,
        n: int = 10,
        strategy: Strategy = Strategy.HYBRID,
        genre: str | None = None,
    ) -> list[Recommendation]:
        if len(self.index) == 0:
            return []

        positions, values = self._known_ratings(user)
        candidates = self._candidate_mask(positions, user.disliked_genres, genre)
        if not candidates.any():
            return []

        cf_dev, cf_mean = self._collaborative_component(positions, values, strategy)
        content = self._content_component(positions, values, user, strategy)
        popularity = self.popularity.scores

        weights = self._weights(len(positions), cf_dev is not None, content is not None, strategy)
        cand_idx = np.flatnonzero(candidates)
        parts = {
            "collaborative": minmax(cf_dev[cand_idx]) if cf_dev is not None else None,
            "content": minmax(content[cand_idx]) if content is not None else None,
            "popularity": minmax(popularity[cand_idx]),
        }
        total = np.zeros(len(cand_idx))
        for name, weight in weights.items():
            if weight > 0 and parts[name] is not None:
                total += weight * parts[name]

        top = self._top_k(total, n)
        liked = self._liked_positions(positions, values, cf_mean)
        results = []
        for k in top:
            pos = int(cand_idx[k])
            components = {name: round(float(part[k]), 4) for name, part in parts.items() if part is not None}
            predicted = None
            if cf_dev is not None:
                predicted = round(float(np.clip(cf_mean + cf_dev[pos], MIN_RATING, MAX_RATING)), 2)
            results.append(
                Recommendation(
                    item_id=self.index.item_id(pos),
                    score=round(float(total[k]), 4),
                    components=components,
                    reason=self._reason(pos, liked, user.favorite_genres, weights),
                    predicted_rating=predicted,
                )
            )
        return results

    def similar_items(self, item_id: int, n: int = 10) -> list[SimilarItem]:
        """Itens parecidos: média de similaridade por conteúdo e por fatores latentes."""
        position = self.index.position(item_id)
        content = self.content.similarities(position)
        if self.collaborative.is_fitted and self.collaborative.item_counts[position] > 0:
            scores = 0.5 * content + 0.5 * self.collaborative.similarities(position)
        else:
            scores = content
        scores = scores.copy()
        scores[position] = -np.inf
        top = self._top_k(scores, n)
        return [
            SimilarItem(item_id=self.index.item_id(int(p)), score=round(float(scores[p]), 4))
            for p in top
            if np.isfinite(scores[p])
        ]

    # ================================================================ helpers
    def _known_ratings(self, user: UserProfile) -> tuple[np.ndarray, np.ndarray]:
        pairs = [(self.index.position(i), r) for i, r in user.ratings.items() if i in self.index]
        if not pairs:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        positions, values = zip(*pairs, strict=True)
        return np.asarray(positions, dtype=np.int64), np.asarray(values, dtype=float)

    def _candidate_mask(self, rated: np.ndarray, disliked: Sequence[str], genre: str | None) -> np.ndarray:
        mask = np.ones(len(self.index), dtype=bool)
        mask[rated] = False
        banned = self._genre_set(disliked)
        wanted = genre.lower() if genre else None
        if banned or wanted:
            for pos, genres in enumerate(self._genre_sets):
                if (banned and genres & banned) or (wanted and wanted not in genres):
                    mask[pos] = False
        return mask

    def _collaborative_component(
        self, positions: np.ndarray, values: np.ndarray, strategy: Strategy
    ) -> tuple[np.ndarray | None, float]:
        mean = self.collaborative.user_mean(values)
        if strategy not in (Strategy.HYBRID, Strategy.COLLABORATIVE):
            return None, mean
        prediction = self.collaborative.predict(positions, values)
        if prediction is None:
            return None, mean
        deviation, mean = prediction
        if not np.any(np.abs(deviation) > 1e-12):
            return None, mean
        return deviation, mean

    def _content_component(
        self,
        positions: np.ndarray,
        values: np.ndarray,
        user: UserProfile,
        strategy: Strategy,
    ) -> np.ndarray | None:
        if strategy not in (Strategy.HYBRID, Strategy.CONTENT):
            return None
        weights = values - self.collaborative.user_mean(values) if len(values) else values
        profile = self.content.user_profile(
            positions,
            weights,
            favorite_genres=user.favorite_genres,
            disliked_genres=user.disliked_genres,
            preference_weight=self.config.preference_weight,
        )
        return None if profile is None else self.content.scores(profile)

    def _weights(
        self, n_ratings: int, has_cf: bool, has_content: bool, strategy: Strategy
    ) -> dict[str, float]:
        """Pesos de cada componente. Sem sinal pessoal, cai para popularidade."""
        if strategy is Strategy.COLLABORATIVE and has_cf:
            return {"collaborative": 1.0}
        if strategy is Strategy.CONTENT and has_content:
            return {"content": 1.0}
        if strategy is not Strategy.HYBRID or not (has_cf or has_content):
            return {"popularity": 1.0}

        p = self.config.popularity_weight
        alpha = n_ratings / (n_ratings + self.config.hybrid_k) if has_cf else 0.0
        if not has_content:
            alpha = 1.0
        return {
            "collaborative": (1 - p) * alpha,
            "content": (1 - p) * (1 - alpha),
            "popularity": p,
        }

    @staticmethod
    def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
        k = min(k, len(scores))
        if k <= 0:
            return np.zeros(0, dtype=np.int64)
        part = np.argpartition(-scores, k - 1)[:k]
        return part[np.argsort(-scores[part], kind="stable")]

    @staticmethod
    def _liked_positions(positions: np.ndarray, values: np.ndarray, mean: float) -> np.ndarray:
        liked = positions[values >= LIKED_RATING]
        return liked if len(liked) else positions[values > mean]

    def _reason(
        self,
        position: int,
        liked: np.ndarray,
        favorite_genres: Sequence[str],
        weights: dict[str, float],
    ) -> str:
        """Explicação curta e legível de por que o item foi recomendado."""
        if len(liked) and weights.get("popularity", 0) < 1.0:
            sims = self.content.pairwise(liked, position)
            if self.collaborative.is_fitted:
                sims = 0.5 * sims + 0.5 * self.collaborative.pairwise(liked, position)
            best = int(np.argmax(sims))
            if sims[best] >= self.config.reason_threshold:
                title = self.items[int(liked[best])].title
                return f"Porque você gostou de '{title}'"
        matching = [g for g in favorite_genres if g.lower() in self._genre_sets[position]]
        if matching and weights.get("content", 0) > 0:
            return f"Combina com seus gêneros favoritos: {', '.join(matching)}"
        if weights.get("popularity", 0) >= 1.0:
            return "Popular e bem avaliado entre os usuários"
        if weights.get("collaborative", 0) >= weights.get("content", 0):
            return "Usuários com gosto parecido com o seu avaliaram bem"
        return "Parecido com o perfil dos filmes que você avaliou"
