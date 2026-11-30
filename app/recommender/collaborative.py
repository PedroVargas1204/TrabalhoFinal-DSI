"""Filtragem colaborativa por fatoração de matrizes (SVD truncado) com *fold-in*.

Treino
------
1. Montamos a matriz esparsa usuário x item com as notas **centralizadas** pela
   média de cada usuário (assim "4 de quem dá 5 pra tudo" vale menos que
   "4 de quem é exigente").
2. A média do usuário é *encolhida* em direção à média global
   (``(soma + λ·média_global) / (n + λ)``). Isso evita que um usuário com uma
   única nota tenha desvio zero e não gere sinal nenhum.
3. ``TruncatedSVD`` aprende ``k`` fatores latentes; ``components_`` (k x itens)
   são os vetores latentes dos itens, com linhas ortonormais.

Consulta (fold-in)
------------------
Para recomendar a um usuário, projetamos o vetor de notas centralizadas dele no
espaço latente (``z = r·Vᵀ``) e reconstruímos (``r̂ = z·V``). Como ``V`` tem
linhas ortonormais, isso é a projeção ortogonal das preferências dele no
subespaço aprendido. A vantagem: **usuários novos e notas novas funcionam sem
re-treinar o modelo**, porque só os fatores dos itens vêm do treino.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from app.recommender.item_index import ItemIndex


class CollaborativeModel:
    def __init__(
        self,
        n_components: int = 20,
        mean_shrinkage: float = 3.0,
        similarity_shrinkage: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.mean_shrinkage = mean_shrinkage
        self.similarity_shrinkage = similarity_shrinkage
        self.random_state = random_state
        self.components: np.ndarray | None = None  # (k, n_itens)
        self.item_counts: np.ndarray = np.zeros(0)
        self.global_mean: float = 3.5
        self._unit_embeddings: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.components is not None

    # ------------------------------------------------------------------ ajuste
    def fit(self, ratings: pd.DataFrame, item_index: ItemIndex) -> CollaborativeModel:
        """``ratings`` precisa das colunas ``user_id``, ``item_id`` e ``rating``."""
        n_items = len(item_index)
        known = ratings[ratings["item_id"].isin(item_index.ids)] if len(ratings) else ratings
        self.item_counts = np.zeros(n_items)
        self.components = None
        self._unit_embeddings = None
        if known.empty:
            return self

        self.global_mean = float(known["rating"].mean())
        cols = item_index.positions(known["item_id"].to_numpy())
        np.add.at(self.item_counts, cols, 1)

        user_codes, _ = pd.factorize(known["user_id"])
        values = known["rating"].to_numpy(dtype=float)
        sums = np.bincount(user_codes, weights=values)
        counts = np.bincount(user_codes)
        means = (sums + self.mean_shrinkage * self.global_mean) / (counts + self.mean_shrinkage)
        centered = values - means[user_codes]

        n_users = len(counts)
        k = min(self.n_components, n_users - 1, n_items - 1)
        if k < 1:
            return self
        matrix = sparse.csr_matrix((centered, (user_codes, cols)), shape=(n_users, n_items))
        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        svd.fit(matrix)
        self.components = svd.components_
        self._refresh_embeddings()
        return self

    def add_item(self) -> None:
        """Item novo entra com vetor latente zero (item frio) até o próximo re-treino."""
        self.item_counts = np.append(self.item_counts, 0.0)
        if self.components is not None:
            self.components = np.hstack([self.components, np.zeros((self.components.shape[0], 1))])
            self._refresh_embeddings()

    def _refresh_embeddings(self) -> None:
        assert self.components is not None
        emb = self.components.T
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self._unit_embeddings = np.divide(emb, norms, out=np.zeros_like(emb), where=norms > 0)

    # -------------------------------------------------------------- previsão
    def user_mean(self, ratings: np.ndarray) -> float:
        return float(
            (ratings.sum() + self.mean_shrinkage * self.global_mean) / (len(ratings) + self.mean_shrinkage)
        )

    def predict(self, positions: np.ndarray, ratings: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Devolve ``(desvio_previsto_por_item, média_do_usuário)`` ou ``None`` sem dados."""
        if self.components is None or len(positions) == 0:
            return None
        mean = self.user_mean(ratings)
        latent = (ratings - mean) @ self.components[:, positions].T
        return latent @ self.components, mean

    # ----------------------------------------------------------- similaridade
    def similarities(self, position: int) -> np.ndarray:
        """Cosseno entre fatores latentes, atenuado para itens com poucas notas."""
        if self._unit_embeddings is None:
            return np.zeros(len(self.item_counts))
        cos = self._unit_embeddings @ self._unit_embeddings[position]
        return cos * self._support()

    def pairwise(self, positions_a: np.ndarray, position_b: int) -> np.ndarray:
        if self._unit_embeddings is None:
            return np.zeros(len(positions_a))
        cos = self._unit_embeddings[positions_a] @ self._unit_embeddings[position_b]
        return cos * self._support()[positions_a] * self._support()[position_b]

    def _support(self) -> np.ndarray:
        return self.item_counts / (self.item_counts + self.similarity_shrinkage)
