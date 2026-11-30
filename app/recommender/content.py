"""Filtragem baseada em conteúdo.

Cada item vira um vetor esparso formado por três blocos de atributos:

* **gêneros** (TF-IDF): gêneros raros, como *Film-Noir*, pesam mais que *Drama*;
* **tags** dadas pelos usuários do MovieLens (TF-IDF sublinear);
* **década** de lançamento (one-hot).

Cada bloco tem um peso configurável e o vetor final é normalizado (norma L2),
de modo que o produto interno entre dois itens é a similaridade do cosseno.

O perfil do usuário é a média dos vetores dos itens que ele avaliou, ponderada
por quanto ele gostou de cada um (nota menos a média do usuário), somada aos
gêneros que ele declarou como favoritos e subtraída dos gêneros que rejeitou.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from app.recommender.types import NO_GENRE, ItemRecord


def _identity(tokens: list[str]) -> list[str]:
    """Analisador do TF-IDF: os tokens já chegam prontos (função nomeada para ser serializável)."""
    return tokens


def _genre_tokens(genres: Sequence[str]) -> list[str]:
    return [g.strip().lower() for g in genres if g and g != NO_GENRE]


def _tag_tokens(tags: Sequence[str]) -> list[str]:
    return [t.strip().lower() for t in tags if t and t.strip()]


def _decade_tokens(year: int | None) -> list[str]:
    return [f"{(year // 10) * 10}s"] if year else []


class ContentModel:
    """Representação vetorial dos itens e perfis de usuário por conteúdo."""

    def __init__(
        self,
        genre_weight: float = 1.0,
        tag_weight: float = 0.6,
        decade_weight: float = 0.3,
    ) -> None:
        self.genre_weight = genre_weight
        self.tag_weight = tag_weight
        self.decade_weight = decade_weight
        self._genres = TfidfVectorizer(analyzer=_identity)
        self._tags = TfidfVectorizer(analyzer=_identity, sublinear_tf=True)
        self._decades = TfidfVectorizer(analyzer=_identity, use_idf=False)
        self._has_tags = False
        self._has_decades = False
        self.matrix: sparse.csr_matrix = sparse.csr_matrix((0, 0))

    # ------------------------------------------------------------------ ajuste
    def fit(self, items: Sequence[ItemRecord]) -> ContentModel:
        if not items:
            self.matrix = sparse.csr_matrix((0, 0))
            return self
        genre_docs = [_genre_tokens(i.genres) for i in items]
        tag_docs = [_tag_tokens(i.tags) for i in items]
        decade_docs = [_decade_tokens(i.year) for i in items]

        # O TF-IDF falha com vocabulário vazio, então cada bloco é opcional.
        self._genres.fit(genre_docs + [["__unknown__"]])
        self._has_tags = any(tag_docs)
        if self._has_tags:
            self._tags.fit(tag_docs)
        self._has_decades = any(decade_docs)
        if self._has_decades:
            self._decades.fit(decade_docs)

        self.matrix = self.transform(items)
        return self

    def transform(self, items: Sequence[ItemRecord]) -> sparse.csr_matrix:
        """Vetoriza itens com o vocabulário já ajustado (termos novos são ignorados)."""
        blocks = [self.genre_weight * self._genres.transform([_genre_tokens(i.genres) for i in items])]
        if self._has_tags:
            blocks.append(self.tag_weight * self._tags.transform([_tag_tokens(i.tags) for i in items]))
        if self._has_decades:
            blocks.append(
                self.decade_weight * self._decades.transform([_decade_tokens(i.year) for i in items])
            )
        return normalize(sparse.hstack(blocks, format="csr"))

    def add_item(self, item: ItemRecord) -> None:
        """Inclui um item novo sem re-treinar: ele já pode ser recomendado por conteúdo."""
        row = self.transform([item])
        self.matrix = sparse.vstack([self.matrix, row], format="csr")

    # ----------------------------------------------------------------- perfil
    def genre_vector(self, genres: Sequence[str]) -> np.ndarray:
        """Vetor (no espaço dos itens) que representa apenas uma lista de gêneros."""
        return self.transform([ItemRecord(item_id=-1, title="", genres=tuple(genres))]).toarray()[0]

    def user_profile(
        self,
        positions: np.ndarray,
        weights: np.ndarray,
        favorite_genres: Sequence[str] = (),
        disliked_genres: Sequence[str] = (),
        preference_weight: float = 0.5,
    ) -> np.ndarray | None:
        """Constrói o vetor de gosto do usuário. Retorna ``None`` se não houver sinal."""
        if self.matrix.shape[0] == 0:
            return None
        profile = np.zeros(self.matrix.shape[1])
        if len(positions) and np.any(weights):
            profile = np.asarray(weights @ self.matrix[positions]).ravel()
            norm = np.linalg.norm(profile)
            if norm > 0:
                profile /= norm
        if favorite_genres:
            profile += preference_weight * self.genre_vector(favorite_genres)
        if disliked_genres:
            profile -= preference_weight * self.genre_vector(disliked_genres)
        norm = np.linalg.norm(profile)
        return profile / norm if norm > 0 else None

    # ------------------------------------------------------------- pontuação
    def scores(self, profile: np.ndarray) -> np.ndarray:
        """Similaridade do cosseno entre o perfil e todos os itens, em [-1, 1]."""
        return np.asarray(self.matrix @ profile).ravel()

    def similarities(self, position: int) -> np.ndarray:
        """Similaridade de um item com todos os outros."""
        return np.asarray((self.matrix @ self.matrix[position].T).todense()).ravel()

    def pairwise(self, positions_a: np.ndarray, position_b: int) -> np.ndarray:
        """Similaridade entre vários itens e um item específico."""
        return np.asarray((self.matrix[positions_a] @ self.matrix[position_b].T).todense()).ravel()
